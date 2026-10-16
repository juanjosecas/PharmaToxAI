"""Padding-aware 1D CNN over frozen molecular Transformer token embeddings.Related architecture (conceptual reference; no code copied):
- Transformer-CNN: https://github.com/bigchem/transformer-cnn
- PyTorch Conv1d: https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
"""
import torch
from torch import nn


class MolecularTokenCNN(nn.Module):
    """Input tokens (B, L, D) and boolean attention mask (B, L)."""

    def __init__(self, embedding_dim, channels=128, kernel_size=3,
                 dropout=0.2, output_dim=1):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd")
        self.conv = nn.Conv1d(embedding_dim, channels, kernel_size,
                              padding=kernel_size // 2)
        self.activation = nn.ReLU()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, output_dim))

    def forward(self, tokens, attention_mask):
        if tokens.ndim != 3 or attention_mask.shape != tokens.shape[:2]:
            raise ValueError("Expected tokens (B,L,D) and mask (B,L)")
        mask = attention_mask.bool()
        if not mask.any(dim=1).all():
            raise ValueError("Every sample needs at least one valid token")
        x = self.activation(self.conv(tokens.transpose(1, 2)))
        x = x.masked_fill(~mask.unsqueeze(1), torch.finfo(x.dtype).min)
        x = x.max(dim=2).values
        return self.head(x)
