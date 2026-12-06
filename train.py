"""Train a matched YOLO11 variant with the archived 100-epoch recipe."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer

from models import GROUPS, build_model, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=GROUPS, default="P2")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--pretrained", required=True, type=Path, help="Original yolo11n.pt checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--resume", type=Path, help="Resume a matching last.pt checkpoint")
    args = parser.parse_args()
    if not args.data.is_file() or not args.pretrained.is_file():
        parser.error("--data and --pretrained must point to existing files")
    expected = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    if hashlib.sha256(args.pretrained.read_bytes()).hexdigest() != expected:
        parser.error("Use the archived original yolo11n.pt (see docs/reproduction.md for SHA-256)")

    class MatchedTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return weights.float() if weights is not None else build_model(args.model, args.seed, args.pretrained)

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved = state["train_args"]
        if state.get("optimizer") is None or state.get("epoch", -1) < 0:
            parser.error("Checkpoint has no optimizer state for resuming")
        if saved["seed"] != args.seed:
            parser.error("Resume checkpoint seed differs")
        # P2 variants share one YAML; inspect the actual regression convolutions as well.
        reference = build_model(args.model, args.seed)
        actual = state.get("ema") or state["model"]
        if [(k, tuple(v.shape)) for k, v in actual.state_dict().items()] != [
            (k, tuple(v.shape)) for k, v in reference.state_dict().items()
        ]:
            parser.error("Resume checkpoint architecture differs from --model")
        del state, reference, actual

    recipe = json.loads((Path(__file__).parent / "configs/train.json").read_text(encoding="utf-8"))
    recipe.update(
        model=str(config(args.model)),
        data=str(args.data.resolve()),
        seed=args.seed,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        project=str(Path(args.project).resolve()),
        name=f"{args.model}_seed{args.seed}",
    )
    if args.resume:
        recipe["resume"] = str(args.resume.resolve())
    MatchedTrainer(overrides=recipe).train()


if __name__ == "__main__":
    main()
