"""
Indian Language Phoneme Processor for Duration Predictor

Supports the following Indian languages via espeak-ng:
- Hindi (hi)
- Tamil (ta)
- Telugu (te)
- Kannada (kn)
- Bengali (bn)
- Marathi (mr)
- Gujarati (gu)
- Malayalam (ml)
- Punjabi (pa)
- Odia (or)

Uses phonemizer library with espeak-ng backend for IPA phoneme conversion.
"""

import re
from typing import List, Dict, Optional, Union, Tuple
from tqdm import tqdm

# Supported Indian languages with their espeak-ng codes
INDIAN_LANGUAGES = {
    "hindi": "hi",
    "hi": "hi",
    "tamil": "ta",
    "ta": "ta",
    "telugu": "te",
    "te": "te",
    "kannada": "kn",
    "kn": "kn",
    "bengali": "bn",
    "bn": "bn",
    "marathi": "mr",
    "mr": "mr",
    "gujarati": "gu",
    "gu": "gu",
    "malayalam": "ml",
    "ml": "ml",
    "punjabi": "pa",
    "pa": "pa",
    "odia": "or",
    "or": "or",
    "oriya": "or",
}

# Common phoneme mappings for Indian languages (IPA)
INDIAN_PHONEME_CATEGORIES = {
    # Vowels
    'vowels': ['a', 'aː', 'ɐ', 'ə', 'æ', 'e', 'eː', 'ɛ', 'i', 'iː', 'ɪ',
               'o', 'oː', 'ɔ', 'u', 'uː', 'ʊ', 'ɑ', 'ɑː'],
    # Nasalized vowels
    'nasalized_vowels': ['ã', 'ãː', 'ẽ', 'ẽː', 'ĩ', 'ĩː', 'õ', 'õː', 'ũ', 'ũː'],
    # Consonants - Stops
    'stops': ['p', 'pʰ', 'b', 'bʰ', 't', 'tʰ', 'd', 'dʰ',
              'ʈ', 'ʈʰ', 'ɖ', 'ɖʰ', 'k', 'kʰ', 'g', 'gʰ', 'ʔ'],
    # Affricates
    'affricates': ['tʃ', 'tʃʰ', 'dʒ', 'dʒʰ', 'ts', 'dz'],
    # Fricatives
    'fricatives': ['f', 'v', 's', 'z', 'ʃ', 'ʒ', 'x', 'ɣ', 'h', 'ɦ'],
    # Nasals
    'nasals': ['m', 'n', 'ɳ', 'ɲ', 'ŋ', 'ɴ'],
    # Approximants
    'approximants': ['ʋ', 'w', 'j', 'l', 'ɭ', 'r', 'ɾ', 'ɽ', 'ɻ'],
    # Special
    'special': ['ː', 'ˈ', 'ˌ', ' ', '.', ',', '?', '!'],
}


class IndianPhonemeProcessor:
    """
    Phoneme processor for Indian languages using espeak-ng backend.
    """

    def __init__(self, language: str = "hi", use_espeak: bool = True):
        """
        Initialize the Indian phoneme processor.

        Args:
            language: Language code (e.g., 'hi', 'ta', 'te', 'kn', 'bn')
            use_espeak: Whether to use espeak-ng backend (recommended)
        """
        self.language = self._validate_language(language)
        self.use_espeak = use_espeak
        self._phonemizer = None
        self._phoneme_map = None

    def _validate_language(self, language: str) -> str:
        """Validate and normalize language code."""
        lang_lower = language.lower()
        if lang_lower in INDIAN_LANGUAGES:
            return INDIAN_LANGUAGES[lang_lower]
        raise ValueError(
            f"Unsupported language: {language}. "
            f"Supported languages: {list(INDIAN_LANGUAGES.keys())}"
        )

    def _init_phonemizer(self):
        """Lazily initialize phonemizer."""
        if self._phonemizer is None:
            try:
                from phonemizer import phonemize
                from phonemizer.backend import EspeakBackend
                from phonemizer.separator import Separator

                # Check if espeak supports the language
                if EspeakBackend.is_supported_language(self.language):
                    self._phonemizer = phonemize
                    self._separator = Separator(phone=' ', word='  ', syllable='')
                else:
                    raise RuntimeError(
                        f"espeak-ng does not support language: {self.language}"
                    )
            except ImportError:
                raise ImportError(
                    "phonemizer library not found. Install with: pip install phonemizer"
                )

    def text_to_phonemes(self, text: Union[str, List[str]],
                         preserve_punctuation: bool = True,
                         with_stress: bool = False) -> Union[List[str], List[List[str]]]:
        """
        Convert text to IPA phonemes.

        Args:
            text: Input text (string or list of strings)
            preserve_punctuation: Whether to keep punctuation marks
            with_stress: Whether to include stress markers

        Returns:
            List of phoneme sequences
        """
        self._init_phonemizer()

        if isinstance(text, str):
            return self._phonemize_single(text, preserve_punctuation, with_stress)

        # Process batch
        results = []
        for t in tqdm(text, desc=f"Converting to phonemes ({self.language})"):
            if isinstance(t, list):
                t = ' '.join(str(item) for item in t if item is not None)
            results.append(self._phonemize_single(str(t), preserve_punctuation, with_stress))

        return results

    def _phonemize_single(self, text: str, preserve_punctuation: bool,
                          with_stress: bool) -> List[str]:
        """Phonemize a single text string."""
        try:
            from phonemizer import phonemize

            # Clean text
            text = self._preprocess_text(text)

            if not text.strip():
                return []

            # Convert to phonemes
            phoneme_str = phonemize(
                text,
                language=self.language,
                backend='espeak',
                separator=self._separator,
                strip=True,
                preserve_punctuation=preserve_punctuation,
                with_stress=with_stress,
            )

            # Split into phoneme units
            phonemes = self._postprocess_phonemes(phoneme_str)
            return phonemes

        except Exception as e:
            print(f"Warning: Failed to phonemize '{text[:50]}...': {e}")
            return []

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text before phonemization."""
        # Normalize whitespace
        text = ' '.join(text.split())

        # Handle common issues in Indian text
        # Replace zero-width characters
        text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)

        # Normalize quotation marks
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")

        return text

    def _postprocess_phonemes(self, phoneme_str: str) -> List[str]:
        """Postprocess phoneme string into list."""
        # Split on spaces (phoneme boundaries)
        phonemes = phoneme_str.split()

        # Filter empty tokens
        phonemes = [p for p in phonemes if p.strip()]

        return phonemes

    def build_phoneme_vocabulary(self, phoneme_sequences: List[List[str]]) -> Dict[str, int]:
        """
        Build a phoneme to index mapping from sequences.

        Args:
            phoneme_sequences: List of phoneme sequences

        Returns:
            Dictionary mapping phonemes to indices
        """
        unique_phonemes = set()
        for seq in phoneme_sequences:
            unique_phonemes.update(seq)

        # Sort for reproducibility
        sorted_phonemes = sorted(unique_phonemes)

        # Create mapping (0 reserved for padding/unknown)
        phoneme_map = {p: i + 1 for i, p in enumerate(sorted_phonemes)}

        return phoneme_map

    def phonemes_to_indices(self, phoneme_sequences: Union[List[str], List[List[str]]],
                           phoneme_map: Optional[Dict[str, int]] = None) -> Tuple[List, Dict[str, int]]:
        """
        Convert phoneme sequences to indices.

        Args:
            phoneme_sequences: Phoneme sequences to convert
            phoneme_map: Optional pre-built mapping

        Returns:
            Tuple of (indices, phoneme_map)
        """
        # Build map if not provided
        if phoneme_map is None:
            if isinstance(phoneme_sequences[0], str):
                phoneme_map = self.build_phoneme_vocabulary([phoneme_sequences])
            else:
                phoneme_map = self.build_phoneme_vocabulary(phoneme_sequences)

        # Convert to indices
        if isinstance(phoneme_sequences[0], str):
            # Single sequence
            indices = [phoneme_map.get(p, 0) for p in phoneme_sequences]
        else:
            # Multiple sequences
            indices = []
            for seq in phoneme_sequences:
                if not seq:
                    indices.append([0])  # Padding token
                else:
                    indices.append([phoneme_map.get(p, 0) for p in seq])

        return indices, phoneme_map


def text_to_phonemes_indian(text: Union[str, List[str]],
                           language: str = "hi") -> Union[List[str], List[List[str]]]:
    """
    Convenience function to convert Indian language text to phonemes.

    Args:
        text: Input text
        language: Language code

    Returns:
        Phoneme sequences
    """
    processor = IndianPhonemeProcessor(language=language)
    return processor.text_to_phonemes(text)


def get_supported_languages() -> Dict[str, str]:
    """Return dictionary of supported Indian languages."""
    return INDIAN_LANGUAGES.copy()


# Language-specific processors for convenience
class HindiPhonemeProcessor(IndianPhonemeProcessor):
    """Hindi-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="hi")


class TamilPhonemeProcessor(IndianPhonemeProcessor):
    """Tamil-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="ta")


class TeluguPhonemeProcessor(IndianPhonemeProcessor):
    """Telugu-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="te")


class KannadaPhonemeProcessor(IndianPhonemeProcessor):
    """Kannada-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="kn")


class BengaliPhonemeProcessor(IndianPhonemeProcessor):
    """Bengali-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="bn")


class MarathiPhonemeProcessor(IndianPhonemeProcessor):
    """Marathi-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="mr")


class GujaratiPhonemeProcessor(IndianPhonemeProcessor):
    """Gujarati-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="gu")


class MalayalamPhonemeProcessor(IndianPhonemeProcessor):
    """Malayalam-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="ml")


class PunjabiPhonemeProcessor(IndianPhonemeProcessor):
    """Punjabi-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="pa")


class OdiaPhonemeProcessor(IndianPhonemeProcessor):
    """Odia-specific phoneme processor."""
    def __init__(self):
        super().__init__(language="or")
