"""YOLO11 P2 variants with matched common-layer initialization (10 VisDrone classes)."""

import hashlib
from pathlib import Path

GROUPS = ("B0", "P2", "R32", "R32DW", "PPT")
CONFIGS = Path(__file__).resolve().parents[1] / "configs/models"


def config(group):
    return CONFIGS / ("yolo11n-baseline.yaml" if group == "B0" else "yolo11n-p2-head64.yaml")


def build_model(group="P2", seed=0, pretrained=None):
    import torch
    import yaml
    from torch import nn
    from ultralytics import YOLO
    from ultralytics.nn.modules import Conv, DWConv
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import initialize_weights

    if group not in GROUPS:
        raise ValueError(f"Unknown model: {group}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        baseline = DetectionModel(yaml.safe_load(config("B0").read_text(encoding="utf-8")), nc=10, verbose=False)
        model = baseline
        if group != "B0":
            model = DetectionModel(yaml.safe_load(config(group).read_text(encoding="utf-8")), nc=10, verbose=False)
            head = model.model[-1]
            if group == "R32":
                head.cv2[3] = nn.Sequential(Conv(32, 32, 3), Conv(32, 32, 3), nn.Conv2d(32, 64, 1))
            elif group == "R32DW":
                head.cv2[3] = nn.Sequential(
                    DWConv(32, 32, 3), Conv(32, 32, 1), DWConv(32, 32, 3), Conv(32, 32, 1), nn.Conv2d(32, 64, 1)
                )
            elif group == "PPT":
                head.cv2[3] = nn.Sequential(
                    Conv(32, 64, 3, g=4),
                    DWConv(64, 64, 3),
                    Conv(64, 64, 1),
                    nn.Conv2d(64, 64, 1),
                )
            initialize_weights(model)
            head.bias_init()
            for name in ("cv2", "cv3"):
                current = getattr(head, name)
                reference = getattr(baseline.model[-1], name)
                for level in range(3):
                    current[level].load_state_dict(reference[level].state_dict())

        target = model.state_dict()
        source = baseline.state_dict() if pretrained is None else YOLO(str(pretrained)).model.state_dict()
        shared = {
            name: value for name, value in source.items() if name.startswith("model.") and int(name.split(".")[1]) < 23
        }
        expected = {name for name in target if name.startswith("model.") and int(name.split(".")[1]) < 23}
        if set(shared) != expected or any(shared[name].shape != target[name].shape for name in expected):
            raise ValueError("Checkpoint does not exactly cover common layers 0–22")
        model.load_state_dict(shared, strict=False)
    return model


def shared_signature(model):
    digest = hashlib.sha256()
    layers = list(model.model[:23])
    head = model.model[-1]
    for name in ("cv2", "cv3"):
        layers.extend(list(getattr(head, name)[:3]))
    for layer in layers:
        for name, value in sorted(layer.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
