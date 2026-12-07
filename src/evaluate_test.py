"""One-time evaluation of the 30 frozen checkpoints on the official test set.

Model selection (T* = 1, then alpha* = 0.75) was frozen using validation NLL
only, before this script was run.  For every run the script

1. reloads ``best.pt``;
2. recomputes the validation logits and checks that they match the saved
   ``validation_predictions.pt`` (guards against a different split or a
   corrupted checkpoint);
3. predicts the 10,000 official test images once and stores the logits.

Run from the project root::

    python -m src.evaluate_test

Outputs: ``results/test/<run>/test_predictions.pt`` and
``results/test/test_metrics.csv``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from src.data import make_fashion_mnist_loaders
from src.metrics import compute_classification_metrics
from src.models import StudentCNN, TeacherCNN
from src.train import predict

RUNS = (
    [f"teacher_seed{s}" for s in range(3)]
    + [f"student_seed{s}" for s in range(3)]
    + [f"label_smoothing_eps0.1_seed{s}" for s in range(3)]
    + [f"kd_T{t}_alpha0.5_t2_seed{s}" for t in (1, 2, 4, 8) for s in range(3)]
    + [f"kd_T4_alpha0.5_no_t2_seed{s}" for s in range(3)]
    + [f"kd_T1_alpha{a}_t2_seed{s}" for a in ("0.25", "0.75") for s in range(3)]
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/test"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    loaders = make_fashion_mnist_loaders(
        data_dir=args.data_dir, batch_size=500, include_test=True
    )
    device = torch.device("cpu")
    rows = []
    for run in RUNS:
        run_dir = args.training_dir / run
        checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model = TeacherCNN() if checkpoint["mode"] == "teacher" else StudentCNN()
        model.load_state_dict(checkpoint["model_state_dict"])

        saved = torch.load(
            run_dir / "validation_predictions.pt", map_location="cpu", weights_only=False
        )
        val_logits, val_targets = predict(model, loaders.validation, device)
        val_gap = float((val_logits - saved["logits"]).abs().max())
        if not torch.equal(val_targets, saved["targets"]) or val_gap > 1e-3:
            raise RuntimeError(f"{run}: validation logits do not reproduce (gap {val_gap})")

        test_logits, test_targets = predict(model, loaders.test, device)
        metrics = compute_classification_metrics(test_logits, test_targets, num_bins=15)

        out = args.output_dir / run
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"logits": test_logits, "targets": test_targets, "metrics": vars(metrics)},
            out / "test_predictions.pt",
        )
        rows.append({"run": run, "validation_logit_gap": val_gap, **vars(metrics)})
        print(f"{run:<34} val gap {val_gap:.1e}  test acc {metrics.accuracy:.4f}  "
              f"nll {metrics.nll:.4f}  ece {metrics.ece:.4f}")

    with (args.output_dir / "test_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
