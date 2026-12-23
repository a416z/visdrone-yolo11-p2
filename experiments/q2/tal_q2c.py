"""Q2-C batched training assignment for the pinned 8.3.163 detector."""
from collections import Counter

import torch


def transfer(gt, valid, pre, metric, ov, idx, fg, mask):
    # Read the original owners without expanding another dense assignment tensor.
    n = gt.shape[1]
    current = metric.gather(1, idx[:, None, :]).squeeze(1)
    live = (fg > 0) & (current > 0)
    count = idx.new_zeros((len(gt), n)).scatter_add_(1, idx, live.long())
    best = metric.new_zeros(count.shape).scatter_reduce_(
        1, idx, current * live, reduce="amax"
    )
    area = (gt[..., 2:] - gt[..., :2]).prod(-1)
    orphan = (count == 0) & (area < 1024) & valid.squeeze(-1).bool()
    bi, dest, pt = torch.where(orphan.unsqueeze(-1) & pre.bool())
    if not pt.numel():
        return 0
    src = idx[bi, pt]
    quality = metric[bi, dest, pt]
    eligible = (
        (quality > 0)
        & live[bi, pt]
        & (count[bi, src] >= 2)
        & (current[bi, pt] < best[bi, src])
        & (ov[bi, dest, pt] >= 0.8 * ov[bi, src, pt])
    )
    # Only a few contested points reach this stage. Float32 stores all indices exactly.
    edges = torch.stack((bi, -quality, dest, pt, src, count[bi, src]), 1)
    taken, used, removed, changes = set(), set(), Counter(), []
    for b, _, to, p, old, size in sorted(edges[eligible].tolist()):
        if (b, to) in taken or (b, p) in used or removed[b, old] >= size - 1:
            continue
        taken.add((b, to))
        used.add((b, p))
        removed[b, old] += 1
        changes.append((b, p, old, to))
    if changes:
        b, p, old, to = idx.new_tensor(changes).T
        idx[b, p] = to
        mask[b, old, p] = 0
        mask[b, to, p] = 1
    return len(changes)


def assign(tal, pred, boxes, pts, labels, gt, valid):
    pre, metric, ov = tal.get_pos_mask(pred, boxes, labels, gt, pts, valid)
    idx, fg, mask = tal.select_highest_overlaps(pre, ov, tal.n_max_boxes)
    transfers = transfer(gt, valid, pre, metric, ov, idx, fg, mask)
    del pre
    # Same operation order as the stock loss. Rebuild all targets from final owners.
    lab, targets, raw = tal.get_targets(labels, gt, idx, fg)
    metric *= mask
    best = metric.amax(dim=-1, keepdim=True)
    max_ov = (ov * mask).amax(dim=-1, keepdim=True)
    normalized = (metric * max_ov / (best + tal.eps)).amax(-2).unsqueeze(-1)
    return (lab, targets, raw * normalized, fg.bool(), idx), transfers
