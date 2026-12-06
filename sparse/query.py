"""Lightweight class-agnostic P3 query head."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class QueryHead(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.norm = nn.BatchNorm2d(in_channels)
        self.score = nn.Conv2d(in_channels, 1, 1)
        nn.init.constant_(self.score.bias, math.log(0.03 / 0.97))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.score(F.silu(self.norm(self.depthwise(feature))))


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = logits.sigmoid()
    correct_probability = torch.where(target > 0, probability, 1 - probability)
    weight = torch.where(target > 0, 0.25, 0.75)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (weight * (1 - correct_probability).square() * bce).sum() / target.sum().clamp_min(1)


def load_query(path, device) -> QueryHead:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError(f"Unsupported query checkpoint: {path}")
    query = QueryHead(checkpoint["in_channels"])
    query.load_state_dict(checkpoint["state_dict"])
    return query.to(device).eval()
