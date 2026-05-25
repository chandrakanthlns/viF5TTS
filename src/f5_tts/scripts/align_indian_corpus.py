#!/usr/bin/env python3
"""
Indian Language Forced Alignment CLI

MFA-style forced alignment for Indian languages with duration extraction
for training duration predictors.

Usage:
    # Align a single file
    python align_indian_corpus.py align audio.wav "text transcript" --language hi

    # Align a corpus
    python align_indian_corpus.py align-corpus /path/to/corpus --language ta --output /path/to/output

    # Extract durations for duration predictor
    python align_indian_corpus.py extract-durations /path/to/corpus --language hi --output durations.json

    # Build accent profile
    python align_indian_corpus.py build-profile /path/to/corpus --language te --output profile.json

Supported languages:
    hi - Hindi       ta - Tamil       te - Telugu
    kn - Kannada     bn - Bengali     mr - Marathi
    gu - Gujarati    ml - Malayalam   pa - Punjabi
    or - Odia
"""

import argparse
import csv
import sys
import os
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from f5_tts.model.indian_aligner import (
    IndianAligner,
    create_aligner,
    UtteranceAlignment,
)
from f5_tts.model.indian_accent_analyzer import (
    IndianAccentAnalyzer,
    DurationNormalizer,
    extract_duration_targets,
)
from f5_tts.model.indian_phoneme_processor import INDIAN_LANGUAGES


def read_corpus(corpus_dir: str) -> List[Tuple[str, str]]:
    """Read audio-text pairs from a corpus directory."""
    corpus_path = Path(corpus_dir)
    pairs = []

    # Check for metadata.csv
    metadata_file = corpus_path / "metadata.csv"
    if metadata_file.exists():
        with open(metadata_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.reader(f, delimiter='|')
            next(reader, None)  # Skip header
            for row in reader:
                if len(row) >= 2:
                    audio_path = corpus_path / row[0].strip()
                    text = row[1].strip()
                    if audio_path.exists():
                        pairs.append((str(audio_path), text))
        return pairs

    # Try matching .wav with .txt files
    for wav_file in corpus_path.glob("**/*.wav"):
        txt_file = wav_file.with_suffix(".txt")
        if txt_file.exists():
            with open(txt_file, 'r', encoding='utf-8') as f:
                text = f.read().strip()
            pairs.append((str(wav_file), text))

    return pairs


def cmd_align_single(args):
    """Align a single audio file."""
    print(f"Aligning: {args.audio}")
    print(f"Text: {args.text}")
    print(f"Language: {args.language}")
    print(f"Method: {args.method}")
    print()

    aligner = create_aligner(args.language, method=args.method)
    alignment = aligner.align(args.audio, args.text)

    print(f"Audio duration: {alignment.audio_duration:.3f}s")
    print(f"Confidence: {alignment.confidence:.3f}")
    print()

    print("Phoneme alignments:")
    print("-" * 50)
    for p in alignment.phonemes:
        print(f"  {p.phoneme:10s}  {p.start_time:6.3f} - {p.end_time:6.3f}  ({p.duration*1000:5.1f}ms)")

    print()
    print("Word alignments:")
    print("-" * 50)
    for w in alignment.words:
        print(f"  {w.word:20s}  {w.start_time:6.3f} - {w.end_time:6.3f}")

    # Save if output specified
    if args.output:
        if args.output.endswith('.json'):
            alignment.to_json(args.output)
        else:
            alignment.to_textgrid(args.output)
        print(f"\nSaved to: {args.output}")


def cmd_align_corpus(args):
    """Align a corpus of audio files."""
    print(f"Corpus: {args.corpus}")
    print(f"Language: {args.language}")
    print(f"Method: {args.method}")
    print(f"Output: {args.output}")
    print()

    # Read corpus
    pairs = read_corpus(args.corpus)
    print(f"Found {len(pairs)} audio-text pairs")

    if not pairs:
        print("No audio-text pairs found!")
        return

    # Create aligner
    aligner = create_aligner(args.language, method=args.method)

    # Align
    output_format = 'textgrid' if args.textgrid else 'json'
    alignments = aligner.align_batch(
        pairs,
        output_dir=args.output,
        output_format=output_format
    )

    print(f"\nSuccessfully aligned {len(alignments)} utterances")
    print(f"Outputs saved to: {args.output}")


def cmd_extract_durations(args):
    """Extract durations for duration predictor training."""
    print(f"Corpus: {args.corpus}")
    print(f"Language: {args.language}")
    print(f"Output: {args.output}")
    print(f"Normalize: {args.normalize}")
    print()

    # Read corpus
    pairs = read_corpus(args.corpus)
    print(f"Found {len(pairs)} audio-text pairs")

    if not pairs:
        print("No audio-text pairs found!")
        return

    # Extract durations
    result = extract_duration_targets(
        pairs,
        language=args.language,
        output_path=args.output,
        normalize=args.normalize
    )

    print(f"\nExtracted durations for {result['num_utterances']} utterances")
    print(f"Unique phonemes: {len(result.get('phoneme_stats', {}))}")


def cmd_build_profile(args):
    """Build an accent profile for a corpus."""
    print(f"Corpus: {args.corpus}")
    print(f"Language: {args.language}")
    print(f"Output: {args.output}")
    print()

    # Read corpus
    pairs = read_corpus(args.corpus)
    print(f"Found {len(pairs)} audio-text pairs")

    if not pairs:
        print("No audio-text pairs found!")
        return

    # Build profile
    analyzer = IndianAccentAnalyzer(language=args.language)
    profile = analyzer.build_accent_profile(pairs, output_path=args.output)

    print(f"\nAccent Profile:")
    print(f"  Language: {profile.language}")
    print(f"  Utterances: {profile.num_utterances}")
    print(f"  Speaking rate: {profile.mean_features.speaking_rate:.2f} phonemes/sec")
    print(f"  Mean F0: {profile.mean_features.mean_f0:.1f} Hz")
    print(f"  Vowel/consonant ratio: {profile.mean_features.vowel_consonant_ratio:.2f}")
    print(f"  Unique phonemes: {len(profile.phoneme_durations)}")


def main():
    parser = argparse.ArgumentParser(
        description="Indian Language Forced Alignment CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Align single file
    align_parser = subparsers.add_parser('align', help='Align a single audio file')
    align_parser.add_argument('audio', type=str, help='Path to audio file')
    align_parser.add_argument('text', type=str, help='Text transcript')
    align_parser.add_argument('--language', '-l', type=str, default='hi',
                              choices=list(INDIAN_LANGUAGES.keys()),
                              help='Language code (default: hi)')
    align_parser.add_argument('--method', '-m', type=str, default='ctc',
                              choices=['ctc', 'dtw', 'mfa', 'auto'],
                              help='Alignment method (default: ctc)')
    align_parser.add_argument('--output', '-o', type=str,
                              help='Output file (.json or .TextGrid)')
    align_parser.set_defaults(func=cmd_align_single)

    # Align corpus
    corpus_parser = subparsers.add_parser('align-corpus', help='Align a corpus')
    corpus_parser.add_argument('corpus', type=str, help='Path to corpus directory')
    corpus_parser.add_argument('--language', '-l', type=str, default='hi',
                               choices=list(INDIAN_LANGUAGES.keys()),
                               help='Language code (default: hi)')
    corpus_parser.add_argument('--method', '-m', type=str, default='ctc',
                               choices=['ctc', 'dtw', 'mfa', 'auto'],
                               help='Alignment method (default: ctc)')
    corpus_parser.add_argument('--output', '-o', type=str, required=True,
                               help='Output directory')
    corpus_parser.add_argument('--textgrid', action='store_true',
                               help='Output TextGrid format instead of JSON')
    corpus_parser.set_defaults(func=cmd_align_corpus)

    # Extract durations
    dur_parser = subparsers.add_parser('extract-durations',
                                        help='Extract durations for training')
    dur_parser.add_argument('corpus', type=str, help='Path to corpus directory')
    dur_parser.add_argument('--language', '-l', type=str, default='hi',
                            choices=list(INDIAN_LANGUAGES.keys()),
                            help='Language code (default: hi)')
    dur_parser.add_argument('--output', '-o', type=str, required=True,
                            help='Output JSON file')
    dur_parser.add_argument('--normalize', action='store_true',
                            help='Normalize durations for accent normalization')
    dur_parser.set_defaults(func=cmd_extract_durations)

    # Build accent profile
    profile_parser = subparsers.add_parser('build-profile',
                                           help='Build accent profile')
    profile_parser.add_argument('corpus', type=str, help='Path to corpus directory')
    profile_parser.add_argument('--language', '-l', type=str, default='hi',
                                choices=list(INDIAN_LANGUAGES.keys()),
                                help='Language code (default: hi)')
    profile_parser.add_argument('--output', '-o', type=str, required=True,
                                help='Output JSON file')
    profile_parser.set_defaults(func=cmd_build_profile)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == '__main__':
    main()
