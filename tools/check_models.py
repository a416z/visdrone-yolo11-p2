"""Verify five real models, shared initialization, forward outputs and checkpoint round trips."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from ultralytics import YOLO

from models import GROUPS, build_model, config, shared_signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/model-check.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = json.loads(
        (Path(__file__).resolve().parents[1] / "results/formal/protocol.json").read_text(encoding="utf-8")
    )
    results = {}
    signatures = set()
    for group in GROUPS:
        model = build_model(group, seed=0, pretrained=args.pretrained)
        signature = shared_signature(model)
        signatures.add(signature)
        count = sum(p.numel() for p in model.parameters())
        expected = protocol["models"][group]
        assert count == expected["parameters"], (group, count)
        assert model.stride.tolist() == expected["strides"], group
        model.eval()
        with torch.inference_mode():
            prediction = model(torch.zeros(1, 3, 640, 640))[0]
        locations = 8400 if group == "B0" else 34000
        assert list(prediction.shape) == [1, 14, locations], (group, prediction.shape)
        assert torch.isfinite(prediction).all(), group
        # Save through the public wrapper, then reload the actual modified head.
        with tempfile.TemporaryDirectory() as temporary:
            wrapper = YOLO(str(config(group)))
            wrapper.model = model
            file = Path(temporary) / "roundtrip.pt"
            wrapper.save(file)
            restored = YOLO(str(file)).model
            assert sum(p.numel() for p in restored.parameters()) == count
            assert [(k, tuple(v.shape)) for k, v in restored.state_dict().items()] == [
                (k, tuple(v.shape)) for k, v in model.state_dict().items()
            ]
        results[group] = dict(
            parameters=count,
            strides=model.stride.tolist(),
            output_shape=list(prediction.shape),
            checkpoint_roundtrip=True,
            shared_init_sha256=signature,
        )
        print(f"{group}: OK ({count:,} parameters)", flush=True)
    assert len(signatures) == 1, "Common-layer initializations differ"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
