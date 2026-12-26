"""Run every model on the same data and write a comparison table and chart to results/.

    python run_all.py                  # real UCI HAR data (downloads it on first use)
    python run_all.py --synthetic      # offline smoke test with fake data (not a result)
    python run_all.py --epochs 10      # shorter training
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from har_sensors.data import ACTIVITIES
from har_sensors.train import ALL_MODELS, TrainConfig, load_data, resolve_out_dir, run

LABELS = {
    "rf_time": "Random forest\n(time features)",
    "rf_time_freq": "Random forest\n(time + frequency)",
    "cnn": "1D CNN",
    "lstm": "LSTM",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--data-dir", default=TrainConfig.data_dir)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    base = TrainConfig(
        epochs=args.epochs, seed=args.seed, data_dir=args.data_dir,
        synthetic=args.synthetic, out_dir=args.out_dir,
    )
    data = load_data(base)  # load once, reuse for every model
    results = {}
    for model in ALL_MODELS:
        cfg = TrainConfig(**{**base.__dict__, "model": model})
        results[model] = run(cfg, data)

    out = resolve_out_dir(base)
    banner = (
        "**SYNTHETIC DATA: smoke test only, do not report these numbers.**\n\n"
        if data.source == "synthetic" else ""
    )
    lines = [
        "# Results",
        "",
        banner + f"Data: {data.source}. Test set: {len(data.y_test)} windows from "
        f"{len(set(data.subj_test.tolist()))} volunteers not used in training. Seed: {args.seed}.",
        "",
        "| Model | Test accuracy | Macro-F1 | Parameters / features | Training time (s) |",
        "|---|---|---|---|---|",
    ]
    for model, m in results.items():
        size = m.get("n_parameters", m.get("n_features"))
        unit = "params" if "n_parameters" in m else "features"
        lines.append(
            f"| {LABELS[model].replace(chr(10), ' ')} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} "
            f"| {size:,} {unit} | {m['train_seconds']:.0f} |"
        )
    lines += ["", "## Per-class F1 (test set)", "", "| Activity | " + " | ".join(
        LABELS[m].replace(chr(10), " ") for m in results) + " |", "|---|" + "---|" * len(results)]
    for activity in ACTIVITIES:
        row = " | ".join(f"{m['per_class'][activity]['f1-score']:.3f}" for m in results.values())
        lines.append(f"| {activity} | {row} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = range(len(results))
    width = 0.38
    ax.bar([x - width / 2 for x in xs], [m["accuracy"] for m in results.values()],
           width, label="Accuracy", color="#1f4e79")
    ax.bar([x + width / 2 for x in xs], [m["macro_f1"] for m in results.values()],
           width, label="Macro-F1", color="#7fa7d1")
    ax.set_xticks(list(xs), [LABELS[m] for m in results])
    ax.set_ylim(0, 1.05)
    ax.set_title("Activity recognition: test-set performance")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
