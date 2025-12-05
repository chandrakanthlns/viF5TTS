"""
Data Preparation Script for Indian Languages

Prepares datasets for training the duration predictor and TTS model
with support for Indian languages (Hindi, Tamil, Telugu, Kannada, Bengali,
Marathi, Gujarati, Malayalam, Punjabi, Odia).

Usage:
    python prepare_indian_dataset.py /input/dataset/path /output/dataset/path --language hi
    python prepare_indian_dataset.py /input/dataset/path /output/dataset/path --language ta --pretrain
"""

import os
import sys
import signal
import subprocess
import shutil
import concurrent.futures
import multiprocessing
from contextlib import contextmanager

sys.path.append(os.getcwd())

import argparse
import csv
import json
from importlib.resources import files
from pathlib import Path

import torchaudio
from tqdm import tqdm
from datasets.arrow_writer import ArrowWriter

from f5_tts.model.indian_phoneme_processor import (
    IndianPhonemeProcessor,
    INDIAN_LANGUAGES,
    get_supported_languages,
)
from f5_tts.model.indian_text_normalizer import (
    IndianTextNormalizer,
    normalize_indian_text,
)


# Configuration constants
BATCH_SIZE = 100
MAX_WORKERS = max(1, multiprocessing.cpu_count() - 1)
THREAD_NAME_PREFIX = "IndianAudioProcessor"
CHUNK_SIZE = 100

# Duration limits (in seconds)
MIN_DURATION = 0.3
MAX_DURATION = 30.0

executor = None


def get_pretrained_vocab_path(language):
    """Get pretrained vocab path for a language (if available)."""
    try:
        base_path = files("f5_tts").joinpath("../../data")
        vocab_path = base_path / f"indian_{language}_phoneme" / "vocab.txt"
        if vocab_path.exists():
            return vocab_path
    except Exception:
        pass
    return None


@contextmanager
def graceful_exit():
    """Context manager for graceful shutdown on signals."""
    def signal_handler(signum, frame):
        print("\nReceived signal to terminate. Cleaning up...")
        if executor is not None:
            print("Shutting down executor...")
            executor.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        yield
    finally:
        if executor is not None:
            executor.shutdown(wait=False)


def is_csv_wavs_format(input_dataset_dir):
    """Check if directory follows CSV+wavs format."""
    fpath = Path(input_dataset_dir)
    metadata = fpath / "metadata.csv"
    wavs = fpath / "wavs"
    return metadata.exists() and metadata.is_file() and wavs.exists() and wavs.is_dir()


def get_audio_duration(audio_path, timeout=5):
    """
    Get the duration of an audio file in seconds.
    Uses ffprobe first, falls back to torchaudio.
    """
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ]
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, check=True, timeout=timeout
        )
        duration_str = result.stdout.strip()
        if duration_str:
            return float(duration_str)
        raise ValueError("Empty duration string from ffprobe.")
    except (subprocess.TimeoutExpired, subprocess.SubprocessError, ValueError) as e:
        print(f"Warning: ffprobe failed for {audio_path}: {e}. Using torchaudio.")
        try:
            audio, sample_rate = torchaudio.load(audio_path)
            return audio.shape[1] / sample_rate
        except Exception as e2:
            raise RuntimeError(f"Both ffprobe and torchaudio failed: {e2}")


def process_audio_file(audio_path, text, language):
    """Process a single audio file."""
    if not Path(audio_path).exists():
        print(f"Audio {audio_path} not found, skipping")
        return None
    try:
        audio_duration = get_audio_duration(audio_path)
        if audio_duration <= MIN_DURATION or audio_duration > MAX_DURATION:
            print(f"Duration {audio_duration:.2f}s out of range [{MIN_DURATION}, {MAX_DURATION}]")
            return None
        return (audio_path, text, audio_duration)
    except Exception as e:
        print(f"Warning: Failed to process {audio_path}: {e}. Skipping.")
        return None


def read_audio_text_pairs(csv_file_path):
    """Read audio-text pairs from metadata CSV."""
    audio_text_pairs = []
    parent = Path(csv_file_path).parent

    with open(csv_file_path, mode="r", newline="", encoding="utf-8-sig") as csvfile:
        reader = csv.reader(csvfile, delimiter="|")
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                audio_file = row[0].strip()
                text = row[1].strip()
                audio_file_path = parent / audio_file
                audio_text_pairs.append((audio_file_path.as_posix(), text))

    return audio_text_pairs


def batch_convert_to_phonemes(texts, language, batch_size=BATCH_SIZE):
    """Convert texts to phonemes in batches."""
    processor = IndianPhonemeProcessor(language=language)
    normalizer = IndianTextNormalizer(language=language)

    all_phonemes = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # Normalize texts
        normalized = [normalizer.normalize(t) for t in batch]
        # Convert to phonemes
        phonemes = processor.text_to_phonemes(normalized)
        all_phonemes.extend(phonemes)

    return all_phonemes


def prepare_indian_dataset(input_dir, language='hi', num_workers=None):
    """
    Prepare Indian language dataset.

    Args:
        input_dir: Input directory with metadata.csv and wavs/
        language: Language code
        num_workers: Number of worker threads

    Returns:
        Tuple of (results, durations, vocab_set)
    """
    global executor

    assert is_csv_wavs_format(input_dir), f"Invalid format: {input_dir}"
    input_dir = Path(input_dir)
    metadata_path = input_dir / "metadata.csv"
    audio_text_pairs = read_audio_text_pairs(metadata_path.as_posix())

    total_files = len(audio_text_pairs)
    worker_count = num_workers if num_workers is not None else min(MAX_WORKERS, total_files)

    print(f"\n{'='*60}")
    print(f"Preparing Indian language dataset")
    print(f"Language: {language} ({INDIAN_LANGUAGES.get(language, 'unknown')})")
    print(f"Total files: {total_files}")
    print(f"Workers: {worker_count}")
    print(f"{'='*60}\n")

    with graceful_exit():
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=worker_count, thread_name_prefix=THREAD_NAME_PREFIX
        ) as exec:
            executor = exec
            results = []

            # Process audio files
            for i in range(0, len(audio_text_pairs), CHUNK_SIZE):
                chunk = audio_text_pairs[i:i + CHUNK_SIZE]
                chunk_futures = [
                    executor.submit(process_audio_file, pair[0], pair[1], language)
                    for pair in chunk
                ]

                for future in tqdm(
                    chunk_futures,
                    total=len(chunk),
                    desc=f"Processing chunk {i // CHUNK_SIZE + 1}/{(total_files + CHUNK_SIZE - 1) // CHUNK_SIZE}",
                ):
                    try:
                        result = future.result()
                        if result is not None:
                            results.append(result)
                    except Exception as e:
                        print(f"Error processing file: {e}")

            executor = None

    # Filter out None results
    processed = [res for res in results if res is not None]
    if not processed:
        raise RuntimeError("No valid audio files were processed!")

    print(f"\nSuccessfully processed {len(processed)} / {total_files} files")

    # Convert texts to phonemes
    print(f"\nConverting texts to phonemes for {language}...")
    raw_texts = [item[1] for item in processed]
    phoneme_sequences = batch_convert_to_phonemes(raw_texts, language, batch_size=BATCH_SIZE)

    # Prepare final results
    sub_result = []
    durations = []
    vocab_set = set()

    for (audio_path, _, duration), phonemes in zip(processed, phoneme_sequences):
        # Store phonemes as space-separated string
        phoneme_str = ' '.join(phonemes) if phonemes else ''
        sub_result.append({
            "audio_path": audio_path,
            "text": phoneme_str,
            "duration": duration
        })
        durations.append(duration)
        vocab_set.update(phonemes)

    return sub_result, durations, vocab_set


def save_indian_dataset(out_dir, result, duration_list, vocab_set, language, is_finetune=True):
    """Save prepared dataset to disk."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    print(f"\nSaving to {out_dir} ...")

    # Save dataset as Arrow format
    raw_arrow_path = out_dir / "raw.arrow"
    with ArrowWriter(path=raw_arrow_path.as_posix(), writer_batch_size=100) as writer:
        for line in tqdm(result, desc="Writing to raw.arrow ..."):
            writer.write(line)

    # Save durations
    dur_json_path = out_dir / "duration.json"
    with open(dur_json_path.as_posix(), "w", encoding="utf-8") as f:
        json.dump({"duration": duration_list}, f, ensure_ascii=False)

    # Save vocabulary
    vocab_out_path = out_dir / "vocab.txt"
    pretrained_vocab = get_pretrained_vocab_path(language)

    if is_finetune and pretrained_vocab and pretrained_vocab.exists():
        print(f"Using pretrained vocab from {pretrained_vocab}")
        shutil.copy2(pretrained_vocab, vocab_out_path)
    else:
        # Create new vocabulary
        with open(vocab_out_path.as_posix(), "w", encoding="utf-8") as f:
            # Add space as first token
            f.write(" \n")
            for vocab in sorted(vocab_set):
                if vocab.strip():  # Skip empty strings
                    f.write(vocab + "\n")

    # Save language info
    lang_info_path = out_dir / "language_info.json"
    with open(lang_info_path.as_posix(), "w", encoding="utf-8") as f:
        json.dump({
            "language_code": language,
            "language_name": INDIAN_LANGUAGES.get(language, 'unknown'),
            "vocab_size": len(vocab_set),
            "total_samples": len(result),
            "total_duration_hours": sum(duration_list) / 3600,
            "is_phoneme_based": True,
        }, f, indent=2, ensure_ascii=False)

    # Print summary
    dataset_name = out_dir.stem
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Language: {language}")
    print(f"Sample count: {len(result)}")
    print(f"Vocab size: {len(vocab_set)}")
    print(f"Total duration: {sum(duration_list) / 3600:.2f} hours")
    print(f"{'='*60}")


def prepare_and_save_indian_dataset(
    inp_dir,
    out_dir,
    language='hi',
    is_finetune=True,
    num_workers=None
):
    """Main function to prepare and save Indian language dataset."""
    # Validate language
    if language.lower() not in INDIAN_LANGUAGES:
        supported = get_supported_languages()
        raise ValueError(
            f"Unsupported language: {language}. "
            f"Supported: {list(supported.keys())}"
        )

    sub_result, durations, vocab_set = prepare_indian_dataset(
        inp_dir, language=language, num_workers=num_workers
    )

    save_indian_dataset(
        out_dir, sub_result, durations, vocab_set,
        language=language, is_finetune=is_finetune
    )


def cli():
    """Command-line interface."""
    try:
        if shutil.which("ffprobe") is None:
            print("Warning: ffprobe not available. Using torchaudio (slower).")

        parser = argparse.ArgumentParser(
            description="Prepare Indian language dataset for TTS training.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
    # Prepare Hindi dataset for fine-tuning:
    python prepare_indian_dataset.py /data/hindi_tts /output/hindi --language hi

    # Prepare Tamil dataset for pre-training:
    python prepare_indian_dataset.py /data/tamil_tts /output/tamil --language ta --pretrain

    # With custom worker count:
    python prepare_indian_dataset.py /data/telugu_tts /output/telugu --language te --workers 8

Supported languages:
    hi  - Hindi
    ta  - Tamil
    te  - Telugu
    kn  - Kannada
    bn  - Bengali
    mr  - Marathi
    gu  - Gujarati
    ml  - Malayalam
    pa  - Punjabi
    or  - Odia

Dataset format:
    input_dir/
    ├── metadata.csv    # Format: audio_file|text
    └── wavs/
        ├── audio1.wav
        └── ...
            """,
        )

        parser.add_argument(
            "inp_dir",
            type=str,
            help="Input directory containing metadata.csv and wavs/"
        )
        parser.add_argument(
            "out_dir",
            type=str,
            help="Output directory for prepared dataset"
        )
        parser.add_argument(
            "--language", "-l",
            type=str,
            default="hi",
            help="Language code (default: hi for Hindi)"
        )
        parser.add_argument(
            "--pretrain",
            action="store_true",
            help="Prepare for pre-training (creates new vocab)"
        )
        parser.add_argument(
            "--workers", "-w",
            type=int,
            default=None,
            help=f"Number of worker threads (default: {MAX_WORKERS})"
        )

        args = parser.parse_args()

        prepare_and_save_indian_dataset(
            args.inp_dir,
            args.out_dir,
            language=args.language,
            is_finetune=not args.pretrain,
            num_workers=args.workers
        )

    except KeyboardInterrupt:
        print("\nOperation cancelled by user. Cleaning up...")
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
