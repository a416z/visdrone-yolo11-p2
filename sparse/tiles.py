"""Execute YOLO11 P2 heads on selected, non-overlapping output tiles."""

import torch
from torch import Tensor, nn

_HALO = 2


def _tile_shape(height: int, width: int, tile_size: int) -> tuple[int, int]:
    if tile_size < 1 or min(height, width) < 1 or height % tile_size or width % tile_size:
        raise ValueError("tile_size must divide both positive spatial dimensions")
    return height // tile_size, width // tile_size


def _channels(head: nn.Sequential) -> int:
    return next(layer.out_channels for layer in reversed(list(head.modules())) if isinstance(layer, nn.Conv2d))


def _run_tiles(head: nn.Sequential, tiles: Tensor, inside: Tensor) -> Tensor:
    halo = _HALO
    for layer in head:
        spatial = [conv for conv in layer.modules() if isinstance(conv, nn.Conv2d) and conv.kernel_size != (1, 1)]
        if not spatial:
            tiles = layer(tiles)
            continue

        conv = spatial[0]
        if (
            len(spatial) != 1
            or halo == 0
            or conv.kernel_size != (3, 3)
            or conv.stride != (1, 1)
            or conv.dilation != (1, 1)
            or conv.padding != (1, 1)
            or conv.padding_mode != "zeros"
        ):
            raise ValueError("P2 tile execution requires two separate zero-padded 3x3 stride-1 stages")

        if halo < _HALO:
            # BN/activation can produce nonzero values beyond the global image edge.
            # The next spatial convolution must see zero there, as in the dense head.
            tiles = tiles.masked_fill(~inside.unsqueeze(1), 0)
        tiles = layer(tiles)[..., 1:-1, 1:-1]
        inside = inside[:, 1:-1, 1:-1]
        halo -= 1
    if halo != 0:
        raise ValueError("P2 tile execution requires two separate 3x3 stages")
    return tiles


def selected_outputs(
    feature: Tensor,
    mask: Tensor,
    tile_size: int,
    box_head: nn.Sequential,
    cls_head: nn.Sequential,
    batch_multiple: int = 1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return selected row-major positions and their box and class logits for batch one."""
    if feature.ndim != 4 or feature.shape[0] != 1:
        raise ValueError("feature must have shape [1, channels, height, width]")
    _, _, height, width = feature.shape
    tile_rows, tile_cols = _tile_shape(height, width, tile_size)
    if mask.shape != (1, tile_rows, tile_cols) or mask.dtype != torch.bool or mask.device != feature.device:
        raise ValueError("mask must be boolean [1, tile_rows, tile_cols] on the feature's device")
    if box_head.training or cls_head.training:
        raise ValueError("P2 tile execution requires evaluation-mode detection heads")

    if batch_multiple < 1:
        raise ValueError("batch_multiple must be positive")
    locations = mask[0].nonzero()
    selected = len(locations)
    if not selected:
        boxes = feature.new_empty(1, _channels(box_head), 0)
        scores = feature.new_empty(1, _channels(cls_head), 0)
        return locations.new_empty(0), boxes, scores
    if selected == tile_rows * tile_cols:
        indices = torch.arange(height * width, device=feature.device)
        return indices, box_head(feature).flatten(2), cls_head(feature).flatten(2)

    padding = -selected % batch_multiple
    if padding:
        # Use fewer tensor shapes. Repeated tiles are discarded before decoding.
        locations = torch.cat((locations, locations[:1].expand(padding, -1)))
    device = feature.device
    offsets = torch.arange(-_HALO, tile_size + _HALO, device=device)
    rows = locations[:, 0, None, None] * tile_size + offsets[None, :, None]
    cols = locations[:, 1, None, None] * tile_size + offsets[None, None, :]
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    tiles = feature[0].permute(1, 2, 0)[rows.clamp(0, height - 1), cols.clamp(0, width - 1)]
    tiles = tiles.masked_fill(~inside.unsqueeze(-1), 0).permute(0, 3, 1, 2)

    positions = rows[:, _HALO:-_HALO] * width + cols[:, :, _HALO:-_HALO]
    indices, order = positions[:selected].flatten().sort()
    boxes = _run_tiles(box_head, tiles, inside)[:selected]
    scores = _run_tiles(cls_head, tiles, inside)[:selected]
    return indices, _ordered_logits(boxes, order), _ordered_logits(scores, order)


def _ordered_logits(tiles: Tensor, order: Tensor) -> Tensor:
    return tiles.transpose(0, 1).reshape(1, tiles.shape[1], -1).index_select(2, order)
