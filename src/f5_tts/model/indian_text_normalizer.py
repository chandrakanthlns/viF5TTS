"""
Indian Language Text Normalizer for TTS

Handles text normalization for Indian languages including:
- Number to word conversion
- Abbreviation expansion
- Punctuation normalization
- Script-specific normalization
- Unicode normalization

Supports: Hindi, Tamil, Telugu, Kannada, Bengali, Marathi, Gujarati, Malayalam, Punjabi, Odia
"""

import re
import unicodedata
from typing import Optional, Dict, List

# Number words for Indian languages
HINDI_NUMBERS = {
    0: 'शून्य', 1: 'एक', 2: 'दो', 3: 'तीन', 4: 'चार',
    5: 'पाँच', 6: 'छह', 7: 'सात', 8: 'आठ', 9: 'नौ',
    10: 'दस', 11: 'ग्यारह', 12: 'बारह', 13: 'तेरह', 14: 'चौदह',
    15: 'पंद्रह', 16: 'सोलह', 17: 'सत्रह', 18: 'अठारह', 19: 'उन्नीस',
    20: 'बीस', 30: 'तीस', 40: 'चालीस', 50: 'पचास',
    60: 'साठ', 70: 'सत्तर', 80: 'अस्सी', 90: 'नब्बे',
    100: 'सौ', 1000: 'हज़ार', 100000: 'लाख', 10000000: 'करोड़'
}

TAMIL_NUMBERS = {
    0: 'பூஜ்ஜியம்', 1: 'ஒன்று', 2: 'இரண்டு', 3: 'மூன்று', 4: 'நான்கு',
    5: 'ஐந்து', 6: 'ஆறு', 7: 'ஏழு', 8: 'எட்டு', 9: 'ஒன்பது',
    10: 'பத்து', 100: 'நூறு', 1000: 'ஆயிரம்', 100000: 'இலட்சம்', 10000000: 'கோடி'
}

TELUGU_NUMBERS = {
    0: 'సున్న', 1: 'ఒకటి', 2: 'రెండు', 3: 'మూడు', 4: 'నాలుగు',
    5: 'అయిదు', 6: 'ఆరు', 7: 'ఏడు', 8: 'ఎనిమిది', 9: 'తొమ్మిది',
    10: 'పది', 100: 'వంద', 1000: 'వెయ్యి', 100000: 'లక్ష', 10000000: 'కోటి'
}

KANNADA_NUMBERS = {
    0: 'ಸೊನ್ನೆ', 1: 'ಒಂದು', 2: 'ಎರಡು', 3: 'ಮೂರು', 4: 'ನಾಲ್ಕು',
    5: 'ಐದು', 6: 'ಆರು', 7: 'ಏಳು', 8: 'ಎಂಟು', 9: 'ಒಂಬತ್ತು',
    10: 'ಹತ್ತು', 100: 'ನೂರು', 1000: 'ಸಾವಿರ', 100000: 'ಲಕ್ಷ', 10000000: 'ಕೋಟಿ'
}

BENGALI_NUMBERS = {
    0: 'শূন্য', 1: 'এক', 2: 'দুই', 3: 'তিন', 4: 'চার',
    5: 'পাঁচ', 6: 'ছয়', 7: 'সাত', 8: 'আট', 9: 'নয়',
    10: 'দশ', 100: 'শত', 1000: 'হাজার', 100000: 'লক্ষ', 10000000: 'কোটি'
}

MARATHI_NUMBERS = {
    0: 'शून्य', 1: 'एक', 2: 'दोन', 3: 'तीन', 4: 'चार',
    5: 'पाच', 6: 'सहा', 7: 'सात', 8: 'आठ', 9: 'नऊ',
    10: 'दहा', 100: 'शंभर', 1000: 'हजार', 100000: 'लाख', 10000000: 'कोटी'
}

GUJARATI_NUMBERS = {
    0: 'શૂન્ય', 1: 'એક', 2: 'બે', 3: 'ત્રણ', 4: 'ચાર',
    5: 'પાંચ', 6: 'છ', 7: 'સાત', 8: 'આઠ', 9: 'નવ',
    10: 'દસ', 100: 'સો', 1000: 'હજાર', 100000: 'લાખ', 10000000: 'કરોડ'
}

MALAYALAM_NUMBERS = {
    0: 'പൂജ്യം', 1: 'ഒന്ന്', 2: 'രണ്ട്', 3: 'മൂന്ന്', 4: 'നാല്',
    5: 'അഞ്ച്', 6: 'ആറ്', 7: 'ഏഴ്', 8: 'എട്ട്', 9: 'ഒമ്പത്',
    10: 'പത്ത്', 100: 'നൂറ്', 1000: 'ആയിരം', 100000: 'ലക്ഷം', 10000000: 'കോടി'
}

PUNJABI_NUMBERS = {
    0: 'ਜ਼ੀਰੋ', 1: 'ਇੱਕ', 2: 'ਦੋ', 3: 'ਤਿੰਨ', 4: 'ਚਾਰ',
    5: 'ਪੰਜ', 6: 'ਛੇ', 7: 'ਸੱਤ', 8: 'ਅੱਠ', 9: 'ਨੌਂ',
    10: 'ਦਸ', 100: 'ਸੌ', 1000: 'ਹਜ਼ਾਰ', 100000: 'ਲੱਖ', 10000000: 'ਕਰੋੜ'
}

ODIA_NUMBERS = {
    0: 'ଶୂନ୍ୟ', 1: 'ଏକ', 2: 'ଦୁଇ', 3: 'ତିନି', 4: 'ଚାରି',
    5: 'ପାଞ୍ଚ', 6: 'ଛଅ', 7: 'ସାତ', 8: 'ଆଠ', 9: 'ନଅ',
    10: 'ଦଶ', 100: 'ଶହ', 1000: 'ହଜାର', 100000: 'ଲକ୍ଷ', 10000000: 'କୋଟି'
}

LANGUAGE_NUMBERS = {
    'hi': HINDI_NUMBERS,
    'ta': TAMIL_NUMBERS,
    'te': TELUGU_NUMBERS,
    'kn': KANNADA_NUMBERS,
    'bn': BENGALI_NUMBERS,
    'mr': MARATHI_NUMBERS,
    'gu': GUJARATI_NUMBERS,
    'ml': MALAYALAM_NUMBERS,
    'pa': PUNJABI_NUMBERS,
    'or': ODIA_NUMBERS,
}

# Common abbreviations (language-agnostic, expanded to full forms)
COMMON_ABBREVIATIONS = {
    'डॉ': 'डॉक्टर',
    'डॉ.': 'डॉक्टर',
    'श्री': 'श्री',
    'श्रीमती': 'श्रीमती',
    'कि.मी.': 'किलोमीटर',
    'कि.ग्रा.': 'किलोग्राम',
    'रु.': 'रुपये',
    '₹': 'रुपये',
}

# Unicode script ranges for Indian languages
INDIAN_SCRIPT_RANGES = {
    'devanagari': (0x0900, 0x097F),  # Hindi, Marathi, Sanskrit
    'tamil': (0x0B80, 0x0BFF),
    'telugu': (0x0C00, 0x0C7F),
    'kannada': (0x0C80, 0x0CFF),
    'bengali': (0x0980, 0x09FF),
    'gujarati': (0x0A80, 0x0AFF),
    'malayalam': (0x0D00, 0x0D7F),
    'gurmukhi': (0x0A00, 0x0A7F),  # Punjabi
    'oriya': (0x0B00, 0x0B7F),  # Odia
}

# Language to script mapping
LANGUAGE_SCRIPTS = {
    'hi': 'devanagari',
    'mr': 'devanagari',
    'ta': 'tamil',
    'te': 'telugu',
    'kn': 'kannada',
    'bn': 'bengali',
    'gu': 'gujarati',
    'ml': 'malayalam',
    'pa': 'gurmukhi',
    'or': 'oriya',
}


class IndianTextNormalizer:
    """
    Text normalizer for Indian languages.
    """

    def __init__(self, language: str = "hi"):
        """
        Initialize the text normalizer.

        Args:
            language: Language code (hi, ta, te, kn, bn, mr, gu, ml, pa, or)
        """
        self.language = language.lower()
        self.number_words = LANGUAGE_NUMBERS.get(self.language, HINDI_NUMBERS)
        self.script = LANGUAGE_SCRIPTS.get(self.language, 'devanagari')

    def normalize(self, text: str) -> str:
        """
        Normalize text for TTS.

        Args:
            text: Input text

        Returns:
            Normalized text
        """
        # Unicode normalization (NFC form)
        text = unicodedata.normalize('NFC', text)

        # Remove zero-width characters
        text = self._remove_zero_width(text)

        # Normalize punctuation
        text = self._normalize_punctuation(text)

        # Expand abbreviations
        text = self._expand_abbreviations(text)

        # Convert numbers to words
        text = self._numbers_to_words(text)

        # Normalize whitespace
        text = self._normalize_whitespace(text)

        return text

    def _remove_zero_width(self, text: str) -> str:
        """Remove zero-width characters."""
        zero_width_chars = '\u200b\u200c\u200d\u200e\u200f\ufeff'
        return ''.join(c for c in text if c not in zero_width_chars)

    def _normalize_punctuation(self, text: str) -> str:
        """Normalize punctuation marks."""
        # Replace smart quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")

        # Replace em-dash and en-dash with hyphen
        text = text.replace('—', '-').replace('–', '-')

        # Normalize ellipsis
        text = text.replace('…', '...')

        # Indian script-specific punctuation (danda)
        # Keep the danda (।) as sentence terminator

        return text

    def _expand_abbreviations(self, text: str) -> str:
        """Expand common abbreviations."""
        for abbr, expansion in COMMON_ABBREVIATIONS.items():
            text = text.replace(abbr, expansion)
        return text

    def _numbers_to_words(self, text: str) -> str:
        """Convert numbers to words in the target language."""
        # Find all numbers in the text
        def replace_number(match):
            num_str = match.group()
            try:
                num = int(num_str)
                return self._number_to_word(num)
            except ValueError:
                return num_str

        # Replace integers
        text = re.sub(r'\b\d+\b', replace_number, text)

        return text

    def _number_to_word(self, num: int) -> str:
        """
        Convert a number to its word form in the target language.
        Uses Indian numbering system (lakh, crore).
        """
        if num in self.number_words:
            return self.number_words[num]

        if num < 0:
            return self._get_negative_prefix() + ' ' + self._number_to_word(-num)

        if num < 100:
            return self._two_digit_to_word(num)
        elif num < 1000:
            return self._three_digit_to_word(num)
        elif num < 100000:  # Less than 1 lakh
            return self._to_thousand(num)
        elif num < 10000000:  # Less than 1 crore
            return self._to_lakh(num)
        else:
            return self._to_crore(num)

    def _two_digit_to_word(self, num: int) -> str:
        """Convert two-digit number to words."""
        if num in self.number_words:
            return self.number_words[num]

        tens = (num // 10) * 10
        ones = num % 10

        if tens in self.number_words and ones in self.number_words:
            return f"{self.number_words[tens]} {self.number_words[ones]}"

        return str(num)  # Fallback

    def _three_digit_to_word(self, num: int) -> str:
        """Convert three-digit number to words."""
        hundreds = num // 100
        remainder = num % 100

        hundred_word = self.number_words.get(100, 'सौ')

        if hundreds == 1:
            result = hundred_word
        else:
            result = f"{self.number_words.get(hundreds, str(hundreds))} {hundred_word}"

        if remainder > 0:
            result += ' ' + self._number_to_word(remainder)

        return result

    def _to_thousand(self, num: int) -> str:
        """Convert number to thousands."""
        thousands = num // 1000
        remainder = num % 1000

        thousand_word = self.number_words.get(1000, 'हज़ार')

        if thousands == 1:
            result = thousand_word
        else:
            result = f"{self._number_to_word(thousands)} {thousand_word}"

        if remainder > 0:
            result += ' ' + self._number_to_word(remainder)

        return result

    def _to_lakh(self, num: int) -> str:
        """Convert number to lakhs (Indian system)."""
        lakhs = num // 100000
        remainder = num % 100000

        lakh_word = self.number_words.get(100000, 'लाख')

        if lakhs == 1:
            result = lakh_word
        else:
            result = f"{self._number_to_word(lakhs)} {lakh_word}"

        if remainder > 0:
            result += ' ' + self._number_to_word(remainder)

        return result

    def _to_crore(self, num: int) -> str:
        """Convert number to crores (Indian system)."""
        crores = num // 10000000
        remainder = num % 10000000

        crore_word = self.number_words.get(10000000, 'करोड़')

        if crores == 1:
            result = crore_word
        else:
            result = f"{self._number_to_word(crores)} {crore_word}"

        if remainder > 0:
            result += ' ' + self._number_to_word(remainder)

        return result

    def _get_negative_prefix(self) -> str:
        """Get negative prefix for the language."""
        negative_words = {
            'hi': 'ऋण',
            'ta': 'கழி',
            'te': 'రుణాత్మక',
            'kn': 'ಋಣಾತ್ಮಕ',
            'bn': 'ঋণাত্মক',
            'mr': 'वजा',
            'gu': 'ઋણ',
            'ml': 'മൈനസ്',
            'pa': 'ਮਾਈਨਸ',
            'or': 'ଋଣାତ୍ମକ',
        }
        return negative_words.get(self.language, 'ऋण')

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace."""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        # Strip leading/trailing whitespace
        text = text.strip()
        return text

    def is_valid_script(self, text: str) -> bool:
        """
        Check if text contains valid characters for the language script.
        """
        script_range = INDIAN_SCRIPT_RANGES.get(self.script)
        if not script_range:
            return True

        start, end = script_range
        for char in text:
            code = ord(char)
            # Allow ASCII and the specific script
            if code < 128 or (start <= code <= end):
                continue
            # Check if it's another recognized Indic script (might be mixed)
            is_indic = any(r[0] <= code <= r[1] for r in INDIAN_SCRIPT_RANGES.values())
            if not is_indic and not char.isspace() and char not in '।॥,.!?;:"\'-':
                return False
        return True


def normalize_indian_text(text: str, language: str = "hi") -> str:
    """
    Convenience function to normalize Indian language text.

    Args:
        text: Input text
        language: Language code

    Returns:
        Normalized text
    """
    normalizer = IndianTextNormalizer(language=language)
    return normalizer.normalize(text)


def convert_indian_text_batch(texts: List[str], language: str = "hi") -> List[str]:
    """
    Normalize a batch of texts.

    Args:
        texts: List of input texts
        language: Language code

    Returns:
        List of normalized texts
    """
    normalizer = IndianTextNormalizer(language=language)
    return [normalizer.normalize(text) for text in texts]


# Specialized normalizers for each language
class HindiTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="hi")


class TamilTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="ta")


class TeluguTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="te")


class KannadaTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="kn")


class BengaliTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="bn")


class MarathiTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="mr")


class GujaratiTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="gu")


class MalayalamTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="ml")


class PunjabiTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="pa")


class OdiaTextNormalizer(IndianTextNormalizer):
    def __init__(self):
        super().__init__(language="or")
