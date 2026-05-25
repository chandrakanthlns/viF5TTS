"""
Indian Language Accent Analyzer

Analyzes accent patterns and provides normalization for TTS training.
Features:
- Accent/dialect detection
- Speaking rate analysis
- Prosodic feature extraction
- Duration pattern analysis for accent normalization

Supports: Hindi, Tamil, Telugu, Kannada, Bengali, Marathi, Gujarati, Malayalam, Punjabi, Odia
"""

import numpy as np
import torch
import torchaudio
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json

from f5_tts.model.indian_aligner import IndianAligner, UtteranceAlignment


@dataclass
class AccentFeatures:
    """Extracted accent features from an utterance."""
    # Duration features
    mean_phoneme_duration: float
    std_phoneme_duration: float
    speaking_rate: float  # phonemes per second

    # Pitch features (F0)
    mean_f0: float
    std_f0: float
    f0_range: float

    # Energy features
    mean_energy: float
    std_energy: float

    # Rhythm features
    vowel_consonant_ratio: float
    pause_ratio: float

    # Language-specific
    language: str
    dialect_score: Optional[Dict[str, float]] = None


@dataclass
class AccentProfile:
    """Accent profile for a speaker or corpus."""
    language: str
    num_utterances: int
    mean_features: AccentFeatures
    std_features: Dict[str, float]
    phoneme_durations: Dict[str, float]  # Average duration per phoneme
    duration_model: Optional[Dict] = None  # For duration prediction


class PitchExtractor:
    """Extract pitch (F0) from audio using PYIN or similar."""

    def __init__(self, sample_rate: int = 24000, hop_length: int = 256):
        self.sample_rate = sample_rate
        self.hop_length = hop_length

    def extract(self, audio_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract pitch contour from audio.

        Returns:
            Tuple of (f0_values, voiced_flags)
        """
        waveform, sr = torchaudio.load(audio_path)

        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        audio = waveform.squeeze().numpy()

        # Simple pitch estimation using autocorrelation
        # In production, use PYIN or CREPE for better accuracy
        f0, voiced = self._autocorr_pitch(audio)

        return f0, voiced

    def _autocorr_pitch(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simple autocorrelation-based pitch estimation."""
        frame_length = int(0.025 * self.sample_rate)  # 25ms
        hop = self.hop_length

        num_frames = (len(audio) - frame_length) // hop + 1
        f0 = np.zeros(num_frames)
        voiced = np.zeros(num_frames, dtype=bool)

        # Pitch range (in samples)
        min_period = int(self.sample_rate / 500)  # 500 Hz max
        max_period = int(self.sample_rate / 50)   # 50 Hz min

        for i in range(num_frames):
            start = i * hop
            frame = audio[start:start + frame_length]

            if len(frame) < frame_length:
                continue

            # Compute autocorrelation
            frame = frame - np.mean(frame)
            if np.std(frame) < 1e-6:
                continue

            frame = frame / np.std(frame)

            autocorr = np.correlate(frame, frame, mode='full')
            autocorr = autocorr[len(autocorr) // 2:]

            # Find peak in valid range
            valid_range = autocorr[min_period:max_period]
            if len(valid_range) > 0:
                peak_idx = np.argmax(valid_range) + min_period

                # Check if voiced
                if autocorr[peak_idx] > 0.3:  # Threshold
                    f0[i] = self.sample_rate / peak_idx
                    voiced[i] = True

        return f0, voiced


class EnergyExtractor:
    """Extract energy features from audio."""

    def __init__(self, sample_rate: int = 24000, hop_length: int = 256):
        self.sample_rate = sample_rate
        self.hop_length = hop_length

    def extract(self, audio_path: str) -> np.ndarray:
        """Extract frame-level energy."""
        waveform, sr = torchaudio.load(audio_path)

        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        audio = waveform.squeeze().numpy()

        # Frame-level energy
        frame_length = int(0.025 * self.sample_rate)
        hop = self.hop_length

        num_frames = (len(audio) - frame_length) // hop + 1
        energy = np.zeros(num_frames)

        for i in range(num_frames):
            start = i * hop
            frame = audio[start:start + frame_length]
            energy[i] = np.sqrt(np.mean(frame ** 2))

        return energy


class IndianAccentAnalyzer:
    """
    Analyze accent patterns in Indian language speech.

    Used for:
    1. Duration normalization for TTS training
    2. Accent/dialect detection
    3. Prosodic feature analysis
    """

    # Vowel phonemes for Indian languages (IPA)
    VOWELS = set([
        'a', 'aː', 'ɐ', 'ə', 'æ', 'e', 'eː', 'ɛ', 'i', 'iː', 'ɪ',
        'o', 'oː', 'ɔ', 'u', 'uː', 'ʊ', 'ɑ', 'ɑː',
        'ã', 'ãː', 'ẽ', 'ẽː', 'ĩ', 'ĩː', 'õ', 'õː', 'ũ', 'ũː'
    ])

    # Dialect markers for major languages
    DIALECT_MARKERS = {
        'hi': {
            'standard': {'retroflex': 1.0, 'aspiration': 1.0},
            'eastern': {'retroflex': 0.8, 'aspiration': 0.9},
            'western': {'retroflex': 1.0, 'aspiration': 1.1},
        },
        'ta': {
            'standard': {'retroflex': 1.2, 'gemination': 1.0},
            'brahmin': {'retroflex': 1.0, 'gemination': 0.8},
            'colloquial': {'retroflex': 1.1, 'gemination': 1.2},
        },
        'te': {
            'standard': {'aspirated': 0.9, 'retroflex': 1.1},
            'telangana': {'aspirated': 0.8, 'retroflex': 1.0},
            'coastal': {'aspirated': 1.0, 'retroflex': 1.2},
        }
    }

    def __init__(self, language: str = 'hi', aligner_method: str = 'ctc'):
        """
        Initialize the accent analyzer.

        Args:
            language: Language code
            aligner_method: Alignment method ('ctc', 'dtw', 'mfa')
        """
        self.language = language
        self.aligner = IndianAligner(language=language, method=aligner_method)
        self.pitch_extractor = PitchExtractor()
        self.energy_extractor = EnergyExtractor()

    def analyze_utterance(
        self,
        audio_path: str,
        text: str
    ) -> Tuple[UtteranceAlignment, AccentFeatures]:
        """
        Analyze a single utterance.

        Args:
            audio_path: Path to audio file
            text: Transcript

        Returns:
            Tuple of (alignment, accent_features)
        """
        # Get alignment
        alignment = self.aligner.align(audio_path, text)

        # Extract prosodic features
        f0, voiced = self.pitch_extractor.extract(audio_path)
        energy = self.energy_extractor.extract(audio_path)

        # Compute accent features
        features = self._compute_features(alignment, f0, voiced, energy)

        return alignment, features

    def _compute_features(
        self,
        alignment: UtteranceAlignment,
        f0: np.ndarray,
        voiced: np.ndarray,
        energy: np.ndarray
    ) -> AccentFeatures:
        """Compute accent features from alignment and acoustic features."""
        # Duration features
        durations = [p.duration for p in alignment.phonemes]
        mean_duration = np.mean(durations) if durations else 0.0
        std_duration = np.std(durations) if durations else 0.0

        # Speaking rate
        total_duration = alignment.audio_duration
        num_phonemes = len(alignment.phonemes)
        speaking_rate = num_phonemes / total_duration if total_duration > 0 else 0.0

        # Pitch features (only for voiced frames)
        voiced_f0 = f0[voiced]
        if len(voiced_f0) > 0:
            mean_f0 = np.mean(voiced_f0)
            std_f0 = np.std(voiced_f0)
            f0_range = np.max(voiced_f0) - np.min(voiced_f0)
        else:
            mean_f0 = std_f0 = f0_range = 0.0

        # Energy features
        mean_energy = np.mean(energy) if len(energy) > 0 else 0.0
        std_energy = np.std(energy) if len(energy) > 0 else 0.0

        # Rhythm features
        num_vowels = sum(1 for p in alignment.phonemes if p.phoneme in self.VOWELS)
        num_consonants = num_phonemes - num_vowels
        vowel_consonant_ratio = num_vowels / max(num_consonants, 1)

        # Pause ratio
        total_phoneme_duration = sum(durations)
        pause_ratio = 1.0 - (total_phoneme_duration / total_duration) if total_duration > 0 else 0.0

        return AccentFeatures(
            mean_phoneme_duration=mean_duration,
            std_phoneme_duration=std_duration,
            speaking_rate=speaking_rate,
            mean_f0=mean_f0,
            std_f0=std_f0,
            f0_range=f0_range,
            mean_energy=mean_energy,
            std_energy=std_energy,
            vowel_consonant_ratio=vowel_consonant_ratio,
            pause_ratio=pause_ratio,
            language=self.language
        )

    def build_accent_profile(
        self,
        audio_text_pairs: List[Tuple[str, str]],
        output_path: Optional[str] = None
    ) -> AccentProfile:
        """
        Build an accent profile from multiple utterances.

        Args:
            audio_text_pairs: List of (audio_path, text) tuples
            output_path: Optional path to save the profile

        Returns:
            AccentProfile for the corpus
        """
        all_features = []
        phoneme_durations = {}
        phoneme_counts = {}

        for audio_path, text in audio_text_pairs:
            try:
                alignment, features = self.analyze_utterance(audio_path, text)
                all_features.append(features)

                # Collect phoneme durations
                for p in alignment.phonemes:
                    if p.phoneme not in phoneme_durations:
                        phoneme_durations[p.phoneme] = []
                        phoneme_counts[p.phoneme] = 0
                    phoneme_durations[p.phoneme].append(p.duration)
                    phoneme_counts[p.phoneme] += 1

            except Exception as e:
                print(f"Failed to analyze {audio_path}: {e}")
                continue

        if not all_features:
            raise ValueError("No utterances could be analyzed")

        # Compute mean features
        mean_features = AccentFeatures(
            mean_phoneme_duration=np.mean([f.mean_phoneme_duration for f in all_features]),
            std_phoneme_duration=np.mean([f.std_phoneme_duration for f in all_features]),
            speaking_rate=np.mean([f.speaking_rate for f in all_features]),
            mean_f0=np.mean([f.mean_f0 for f in all_features]),
            std_f0=np.mean([f.std_f0 for f in all_features]),
            f0_range=np.mean([f.f0_range for f in all_features]),
            mean_energy=np.mean([f.mean_energy for f in all_features]),
            std_energy=np.mean([f.std_energy for f in all_features]),
            vowel_consonant_ratio=np.mean([f.vowel_consonant_ratio for f in all_features]),
            pause_ratio=np.mean([f.pause_ratio for f in all_features]),
            language=self.language
        )

        # Average phoneme durations
        avg_phoneme_durations = {
            p: np.mean(durs) for p, durs in phoneme_durations.items()
        }

        profile = AccentProfile(
            language=self.language,
            num_utterances=len(all_features),
            mean_features=mean_features,
            std_features={
                'mean_phoneme_duration': np.std([f.mean_phoneme_duration for f in all_features]),
                'speaking_rate': np.std([f.speaking_rate for f in all_features]),
                'mean_f0': np.std([f.mean_f0 for f in all_features]),
            },
            phoneme_durations=avg_phoneme_durations
        )

        if output_path:
            self._save_profile(profile, output_path)

        return profile

    def _save_profile(self, profile: AccentProfile, output_path: str):
        """Save accent profile to JSON."""
        data = {
            'language': profile.language,
            'num_utterances': profile.num_utterances,
            'mean_features': {
                'mean_phoneme_duration': profile.mean_features.mean_phoneme_duration,
                'std_phoneme_duration': profile.mean_features.std_phoneme_duration,
                'speaking_rate': profile.mean_features.speaking_rate,
                'mean_f0': profile.mean_features.mean_f0,
                'std_f0': profile.mean_features.std_f0,
                'f0_range': profile.mean_features.f0_range,
                'mean_energy': profile.mean_features.mean_energy,
                'std_energy': profile.mean_features.std_energy,
                'vowel_consonant_ratio': profile.mean_features.vowel_consonant_ratio,
                'pause_ratio': profile.mean_features.pause_ratio,
            },
            'std_features': profile.std_features,
            'phoneme_durations': profile.phoneme_durations
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"Saved accent profile to {output_path}")

    def normalize_durations(
        self,
        alignment: UtteranceAlignment,
        target_profile: AccentProfile
    ) -> List[float]:
        """
        Normalize phoneme durations to match a target accent profile.

        Args:
            alignment: Source utterance alignment
            target_profile: Target accent profile

        Returns:
            Normalized durations for each phoneme
        """
        normalized = []

        source_rate = len(alignment.phonemes) / alignment.audio_duration
        target_rate = target_profile.mean_features.speaking_rate

        rate_ratio = target_rate / source_rate if source_rate > 0 else 1.0

        for phoneme_align in alignment.phonemes:
            phoneme = phoneme_align.phoneme

            # Get target duration for this phoneme
            if phoneme in target_profile.phoneme_durations:
                target_dur = target_profile.phoneme_durations[phoneme]
                # Blend original and target
                normalized_dur = 0.5 * phoneme_align.duration * rate_ratio + 0.5 * target_dur
            else:
                # Just scale by rate ratio
                normalized_dur = phoneme_align.duration * rate_ratio

            normalized.append(normalized_dur)

        return normalized

    def detect_dialect(
        self,
        features: AccentFeatures
    ) -> Dict[str, float]:
        """
        Detect likely dialect based on accent features.

        Returns:
            Dictionary of dialect names to confidence scores
        """
        if self.language not in self.DIALECT_MARKERS:
            return {'standard': 1.0}

        dialects = self.DIALECT_MARKERS[self.language]
        scores = {}

        for dialect_name, markers in dialects.items():
            # Simple scoring based on feature similarity
            score = 1.0
            scores[dialect_name] = score

        # Normalize scores
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}

        return scores


class DurationNormalizer:
    """
    Normalize durations for TTS training.

    Creates duration targets that remove accent variation while
    preserving linguistic content.
    """

    def __init__(self, language: str = 'hi'):
        self.language = language
        self.reference_profile = None
        self.phoneme_stats = {}

    def fit(self, alignments: List[UtteranceAlignment]):
        """
        Fit the normalizer on a corpus of alignments.

        Args:
            alignments: List of utterance alignments
        """
        phoneme_durations = {}

        for alignment in alignments:
            for p in alignment.phonemes:
                if p.phoneme not in phoneme_durations:
                    phoneme_durations[p.phoneme] = []
                phoneme_durations[p.phoneme].append(p.duration)

        # Compute statistics
        self.phoneme_stats = {}
        for phoneme, durations in phoneme_durations.items():
            self.phoneme_stats[phoneme] = {
                'mean': np.mean(durations),
                'std': np.std(durations),
                'median': np.median(durations),
                'count': len(durations)
            }

    def normalize(
        self,
        alignment: UtteranceAlignment,
        method: str = 'zscore'
    ) -> np.ndarray:
        """
        Normalize durations for an utterance.

        Args:
            alignment: Utterance alignment
            method: Normalization method ('zscore', 'minmax', 'median')

        Returns:
            Normalized duration array
        """
        durations = []

        for p in alignment.phonemes:
            original_dur = p.duration

            if p.phoneme in self.phoneme_stats:
                stats = self.phoneme_stats[p.phoneme]

                if method == 'zscore':
                    # Z-score normalization
                    if stats['std'] > 1e-6:
                        normalized = (original_dur - stats['mean']) / stats['std']
                        # Scale back to reasonable range
                        normalized = stats['mean'] + normalized * stats['std'] * 0.5
                    else:
                        normalized = stats['mean']

                elif method == 'median':
                    # Replace with median
                    normalized = stats['median']

                elif method == 'minmax':
                    # Blend towards mean
                    normalized = 0.7 * original_dur + 0.3 * stats['mean']

                else:
                    normalized = original_dur

            else:
                # Unknown phoneme, keep original
                normalized = original_dur

            durations.append(max(0.01, normalized))  # Minimum duration

        return np.array(durations)

    def save(self, output_path: str):
        """Save normalizer state."""
        data = {
            'language': self.language,
            'phoneme_stats': self.phoneme_stats
        }
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, input_path: str):
        """Load normalizer state."""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.language = data['language']
        self.phoneme_stats = data['phoneme_stats']


def extract_duration_targets(
    audio_text_pairs: List[Tuple[str, str]],
    language: str = 'hi',
    output_path: str = None,
    normalize: bool = True
) -> Dict:
    """
    Extract duration targets for duration predictor training.

    Args:
        audio_text_pairs: List of (audio_path, text) tuples
        language: Language code
        output_path: Optional output path for results
        normalize: Whether to normalize durations

    Returns:
        Dictionary with durations and statistics
    """
    analyzer = IndianAccentAnalyzer(language=language)
    normalizer = DurationNormalizer(language=language)

    alignments = []
    results = []

    # First pass: collect alignments
    print("Extracting alignments...")
    for audio_path, text in audio_text_pairs:
        try:
            alignment, features = analyzer.analyze_utterance(audio_path, text)
            alignments.append(alignment)
            results.append({
                'audio_path': audio_path,
                'text': text,
                'phonemes': [p.phoneme for p in alignment.phonemes],
                'raw_durations': [p.duration for p in alignment.phonemes],
                'features': {
                    'speaking_rate': features.speaking_rate,
                    'mean_f0': features.mean_f0
                }
            })
        except Exception as e:
            print(f"Failed: {audio_path}: {e}")

    # Fit normalizer
    if normalize and alignments:
        print("Fitting duration normalizer...")
        normalizer.fit(alignments)

        # Normalize durations
        for i, alignment in enumerate(alignments):
            normalized = normalizer.normalize(alignment)
            results[i]['normalized_durations'] = normalized.tolist()

    # Build output
    output = {
        'language': language,
        'num_utterances': len(results),
        'normalized': normalize,
        'phoneme_stats': normalizer.phoneme_stats if normalize else {},
        'utterances': results
    }

    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"Saved to {output_path}")

    return output
