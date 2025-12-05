import torch.nn as nn
import torch
from typing import Optional, Dict, List

# Supported languages for duration prediction
SUPPORTED_LANGUAGES = {
    # Vietnamese
    'vi': 0,
    # Indian languages
    'hi': 1, 'ta': 2, 'te': 3, 'kn': 4, 'bn': 5,
    'mr': 6, 'gu': 7, 'ml': 8, 'pa': 9, 'or': 10,
}

NUM_LANGUAGES = len(SUPPORTED_LANGUAGES)


class DurationPredictor(nn.Module):
  """
  Duration Predictor for TTS models.

  Predicts phoneme/character durations (in log-space) for flow-matching based TTS.
  Supports multiple languages including Vietnamese and Indian languages.

  Architecture:
      Text Embedding -> Conv1d -> GroupNorm -> ReLU -> Dropout ->
      Conv1d -> GroupNorm -> ReLU -> Dropout -> Linear Projection

  Args:
      text_num_embeds: Size of the text/phoneme vocabulary
      in_channels: Embedding dimension
      filter_channels: Hidden dimension for conv layers
      kernel_size: Kernel size for conv layers
      p_dropout: Dropout probability
      gin_channels: Speaker conditioning dimension (0 = disabled)
      language_conditioning: Enable language embedding for multilingual models
      num_languages: Number of languages (default: auto from SUPPORTED_LANGUAGES)
  """

  def __init__(
      self,
      text_num_embeds: int,
      in_channels: int,
      filter_channels: int,
      kernel_size: int,
      p_dropout: float,
      gin_channels: int = 0,
      language_conditioning: bool = False,
      num_languages: int = NUM_LANGUAGES
  ):
    super().__init__()

    text_dim = in_channels
    self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim)  # use 0 as filler token

    self.in_channels = in_channels
    self.filter_channels = filter_channels
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout
    self.gin_channels = gin_channels
    self.language_conditioning = language_conditioning
    self.num_languages = num_languages

    # Language embedding for multilingual models
    if language_conditioning:
      self.lang_embed = nn.Embedding(num_languages, in_channels)

    self.drop = nn.Dropout(p_dropout)
    self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size//2)
    # Use PyTorch's built-in LayerNorm instead of modules.LayerNorm
    self.norm_1 = nn.GroupNorm(1, filter_channels)  # GroupNorm with num_groups=1 is equivalent to LayerNorm
    self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size//2)
    self.norm_2 = nn.GroupNorm(1, filter_channels)  # GroupNorm with num_groups=1 is equivalent to LayerNorm
    self.proj = nn.Conv1d(filter_channels, 1, 1)

    if gin_channels != 0:
      self.cond = nn.Conv1d(gin_channels, in_channels, 1)

  def forward(self, x, x_mask, g=None, lang_ids=None):
    """
    Forward pass for duration prediction.

    Args:
        x: Text/phoneme token indices [batch, seq_len]
        x_mask: Mask for valid tokens [batch, seq_len]
        g: Optional speaker conditioning [batch, gin_channels, 1]
        lang_ids: Optional language IDs for multilingual models [batch]

    Returns:
        Log-duration predictions [batch, 1, seq_len]
    """
    x = x + 1  # use 0 as filler token. preprocess of batch pad -1, see list_str_to_idx()
    x = self.text_embed(x).transpose(1,2) # [b dim nt]
    x_mask = x_mask.unsqueeze(2).transpose(1,2) # [b 1 nt]

    # Add language conditioning if enabled
    if self.language_conditioning and lang_ids is not None:
      lang_emb = self.lang_embed(lang_ids)  # [b, dim]
      lang_emb = lang_emb.unsqueeze(2)  # [b, dim, 1]
      x = x + lang_emb  # Broadcast across sequence

    if g is not None:
      g = torch.detach(g)
      x = x + self.cond(g)
    x = self.conv_1(x * x_mask)
    x = torch.relu(x)
    x = self.norm_1(x)
    x = self.drop(x)
    x = self.conv_2(x * x_mask)
    x = torch.relu(x)
    x = self.norm_2(x)
    x = self.drop(x)
    x = self.proj(x * x_mask)
    return x * x_mask

  def phoneme_forward(self, phoneme_indices, phoneme_mask, g=None, lang_ids=None):
    """
    Forward pass with phoneme indices instead of text tokens.

    Args:
        phoneme_indices: Phoneme token indices [batch, seq_len]
        phoneme_mask: Mask for valid phonemes [batch, seq_len]
        g: Optional speaker conditioning [batch, gin_channels, 1]
        lang_ids: Optional language IDs for multilingual models [batch]

    Returns:
        Log-duration predictions [batch, 1, seq_len]
    """
    # Similar to forward but adapted for phonemes
    x = phoneme_indices
    x = self.text_embed(x).transpose(1,2)  # [b dim nt]

    x_mask = phoneme_mask.unsqueeze(2).transpose(1,2)  # [b 1 nt]

    # Add language conditioning if enabled
    if self.language_conditioning and lang_ids is not None:
      lang_emb = self.lang_embed(lang_ids)  # [b, dim]
      lang_emb = lang_emb.unsqueeze(2)  # [b, dim, 1]
      x = x + lang_emb  # Broadcast across sequence

    if g is not None:
        g = torch.detach(g)
        x = x + self.cond(g)

    x = self.conv_1(x * x_mask)
    x = torch.relu(x)
    x = self.norm_1(x)
    x = self.drop(x)
    x = self.conv_2(x * x_mask)
    x = torch.relu(x)
    x = self.norm_2(x)
    x = self.drop(x)
    x = self.proj(x * x_mask)

    return x * x_mask

  def get_language_id(self, language: str) -> int:
    """Get language ID for conditioning."""
    return SUPPORTED_LANGUAGES.get(language.lower(), 0)


def create_duration_predictor(
    vocab_size: int,
    in_channels: int = 192,
    filter_channels: int = 256,
    kernel_size: int = 3,
    p_dropout: float = 0.5,
    gin_channels: int = 0,
    language: Optional[str] = None,
    multilingual: bool = False
) -> DurationPredictor:
  """
  Factory function to create a DurationPredictor.

  Args:
      vocab_size: Size of the vocabulary
      in_channels: Embedding dimension
      filter_channels: Hidden dimension
      kernel_size: Conv kernel size
      p_dropout: Dropout probability
      gin_channels: Speaker conditioning dimension
      language: Target language (for logging/info)
      multilingual: Enable multilingual support

  Returns:
      Configured DurationPredictor instance
  """
  predictor = DurationPredictor(
      text_num_embeds=vocab_size,
      in_channels=in_channels,
      filter_channels=filter_channels,
      kernel_size=kernel_size,
      p_dropout=p_dropout,
      gin_channels=gin_channels,
      language_conditioning=multilingual,
      num_languages=NUM_LANGUAGES
  )

  if language:
    print(f"Created DurationPredictor for language: {language}")
    if multilingual:
      print(f"  Multilingual mode enabled ({NUM_LANGUAGES} languages)")

  return predictor


class MultilingualDurationPredictor(DurationPredictor):
  """
  Duration Predictor with built-in multilingual support.

  Extends the base DurationPredictor with automatic language detection
  and conditioning for Indian languages and Vietnamese.
  """

  def __init__(
      self,
      text_num_embeds: int,
      in_channels: int = 192,
      filter_channels: int = 256,
      kernel_size: int = 3,
      p_dropout: float = 0.5,
      gin_channels: int = 0
  ):
    super().__init__(
        text_num_embeds=text_num_embeds,
        in_channels=in_channels,
        filter_channels=filter_channels,
        kernel_size=kernel_size,
        p_dropout=p_dropout,
        gin_channels=gin_channels,
        language_conditioning=True,
        num_languages=NUM_LANGUAGES
    )
    self._current_language = 'vi'  # Default language

  def set_language(self, language: str):
    """Set the current language for inference."""
    if language.lower() not in SUPPORTED_LANGUAGES:
      raise ValueError(f"Unsupported language: {language}. Supported: {list(SUPPORTED_LANGUAGES.keys())}")
    self._current_language = language.lower()

  def forward_with_language(self, x, x_mask, language: str, g=None):
    """Forward pass with explicit language specification."""
    lang_id = self.get_language_id(language)
    batch_size = x.size(0)
    lang_ids = torch.full((batch_size,), lang_id, dtype=torch.long, device=x.device)
    return self.forward(x, x_mask, g=g, lang_ids=lang_ids)