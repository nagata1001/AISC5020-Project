"""Summary tables, paired differences, diagnostics and figures for the report.

Reads ``results/training/*/history.json`` + ``validation_predictions.pt`` and
``results/test/*/test_predictions.pt`` (written by ``src.evaluate_test``).

    python -m src.analyze_results

Outputs go to ``results/analysis/`` (JSON + CSV) and ``reports/figures/`` (PDF).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.metrics import compute_classification_metrics

TRAIN = Path("results/training")
TEST = Path("results/test")
OUT = Path("results/analysis")
FIG = Path("reports/figures")
SEEDS = (0, 1, 2)

CONFIGS = {
    "Teacher": "teacher_seed{s}",
    "Student (labels only)": "student_seed{s}",
    "Label smoothing, eps=0.1": "label_smoothing_eps0.1_seed{s}",
    "KD T=1, a=0.5": "kd_T1_alpha0.5_t2_seed{s}",
    "KD T=2, a=0.5": "kd_T2_alpha0.5_t2_seed{s}",
    "KD T=4, a=0.5": "kd_T4_alpha0.5_t2_seed{s}",
    "KD T=8, a=0.5": "kd_T8_alpha0.5_t2_seed{s}",
    "KD T=4, a=0.5, no T^2": "kd_T4_alpha0.5_no_t2_seed{s}",
    "KD T=1, a=0.25": "kd_T1_alpha0.25_t2_seed{s}",
    "KD T=1, a=0.75 (selected)": "kd_T1_alpha0.75_t2_seed{s}",
}

# Reference palette (validated categorical order) and text inks.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def load(split: str, run: str):
    path = (TEST / run / "test_predictions.pt") if split == "test" else (
        TRAIN / run / "validation_predictions.pt"
    )
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data["logits"].double(), data["targets"]


def metrics(split: str, run: str) -> dict:
    logits, targets = load(split, run)
    return vars(compute_classification_metrics(logits.float(), targets))


def summary_tables() -> dict:
    table = {}
    for name, pattern in CONFIGS.items():
        entry = {}
        for split in ("validation", "test"):
            per_seed = [metrics(split, pattern.format(s=s)) for s in SEEDS]
            for key in ("accuracy", "nll", "ece"):
                values = np.array([m[key] for m in per_seed])
                entry[f"{split}_{key}_seeds"] = values.tolist()
                entry[f"{split}_{key}_mean"] = float(values.mean())
                entry[f"{split}_{key}_sd"] = float(values.std(ddof=1))
        # Paired differences against the plain student with the same seed.
        if name not in ("Teacher", "Student (labels only)"):
            for split in ("validation", "test"):
                for key in ("accuracy", "nll", "ece"):
                    diffs = np.array(entry[f"{split}_{key}_seeds"]) - np.array(
                        table["Student (labels only)"][f"{split}_{key}_seeds"]
                    )
                    entry[f"{split}_{key}_paired_diff_seeds"] = diffs.tolist()
                    entry[f"{split}_{key}_paired_diff_mean"] = float(diffs.mean())
        table[name] = entry
    return table


def per_image_bootstrap(run_a: str, run_b: str, n_boot: int = 10_000) -> dict:
    """Test-image bootstrap of (a - b) for NLL and accuracy, seed-averaged per image."""
    nll_diff, acc_diff = [], []
    for s in SEEDS:
        la, t = load("test", run_a.format(s=s))
        lb, _ = load("test", run_b.format(s=s))
        nll_diff.append(F.cross_entropy(la, t, reduction="none") - F.cross_entropy(lb, t, reduction="none"))
        acc_diff.append((la.argmax(1) == t).double() - (lb.argmax(1) == t).double())
    nll_diff = torch.stack(nll_diff).mean(0).numpy()
    acc_diff = torch.stack(acc_diff).mean(0).numpy()
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(nll_diff), size=(n_boot, len(nll_diff)))
    out = {}
    for key, d in (("nll", nll_diff), ("accuracy", acc_diff)):
        boots = d[idx].mean(1)
        out[key] = {
            "mean": float(d.mean()),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        }
    return out


def teacher_groups() -> dict:
    """Student behaviour on test images grouped by the same-seed teacher."""
    groups = {}
    runs = {
        "student": "student_seed{s}",
        "kd_selected": "kd_T1_alpha0.75_t2_seed{s}",
        "kd_T4": "kd_T4_alpha0.5_t2_seed{s}",
        "label_smoothing": "label_smoothing_eps0.1_seed{s}",
    }
    acc = {}
    for s in SEEDS:
        tl, t = load("test", f"teacher_seed{s}")
        tp = F.softmax(tl, 1)
        conf, pred = tp.max(1)
        correct = pred == t
        confident = conf >= 0.9
        masks = {
            "teacher correct, confident": correct & confident,
            "teacher correct, unconfident": correct & ~confident,
            "teacher wrong, confident": ~correct & confident,
            "teacher wrong, unconfident": ~correct & ~confident,
        }
        for gname, m in masks.items():
            g = acc.setdefault(gname, {"share": []})
            g["share"].append(float(m.double().mean()))
            for rname, pattern in runs.items():
                sl, _ = load("test", pattern.format(s=s))
                sp = sl.argmax(1)
                r = g.setdefault(rname, {"accuracy": [], "agree_with_teacher": [], "nll": []})
                r["accuracy"].append(float((sp[m] == t[m]).double().mean()))
                r["agree_with_teacher"].append(float((sp[m] == pred[m]).double().mean()))
                r["nll"].append(float(F.cross_entropy(sl[m], t[m])))
    for gname, g in acc.items():
        groups[gname] = {"share": float(np.mean(g["share"]))}
        for rname in runs:
            groups[gname][rname] = {k: float(np.mean(v)) for k, v in g[rname].items()}
    # Overall teacher-student top-1 agreement.
    agreement = {}
    for rname, pattern in runs.items():
        vals = []
        for s in SEEDS:
            tl, _ = load("test", f"teacher_seed{s}")
            sl, _ = load("test", pattern.format(s=s))
            vals.append(float((tl.argmax(1) == sl.argmax(1)).double().mean()))
        agreement[rname] = float(np.mean(vals))
    return {"groups": groups, "overall_agreement": agreement}


def temperature_diagnostics() -> dict:
    """Soft-label entropy and soft-term gradient size as functions of T.

    Uses the test logits of teacher seed 0 (v) and plain student seed 0 (z).
    The soft-term gradient per image is T (q(T) - p(T)) with the T^2 factor and
    (q(T) - p(T)) / T without it (Proposition 3); its large-T limit is
    (z~ - v~)/K (Proposition 4).
    """
    v, _ = load("test", "teacher_seed0")
    z, _ = load("test", "student_seed0")
    K = v.shape[1]
    temps = np.geomspace(0.5, 64, 40)
    entropy, grad_t2, grad_no_t2 = [], [], []
    for T in temps:
        p = F.softmax(v / T, 1)
        q = F.softmax(z / T, 1)
        entropy.append(float(-(p * p.clamp_min(1e-300).log()).sum(1).mean()))
        g = (q - p)
        grad_t2.append(float((T * g).norm(dim=1).mean()))
        grad_no_t2.append(float((g / T).norm(dim=1).mean()))
    centred = (z - z.mean(1, keepdim=True)) - (v - v.mean(1, keepdim=True))
    limit = float((centred / K).norm(dim=1).mean())
    grid = {}
    for T in (1, 2, 4, 8):
        p = F.softmax(v / T, 1)
        q = F.softmax(z / T, 1)
        grid[T] = {
            "teacher_entropy": float(-(p * p.clamp_min(1e-300).log()).sum(1).mean()),
            "teacher_max_prob": float(p.max(1).values.mean()),
            "grad_norm_t2": float((T * (q - p)).norm(dim=1).mean()),
            "grad_norm_no_t2": float(((q - p) / T).norm(dim=1).mean()),
        }
    return {
        "temps": temps.tolist(),
        "entropy": entropy,
        "grad_t2": grad_t2,
        "grad_no_t2": grad_no_t2,
        "logit_matching_limit": limit,
        "log_K": float(np.log(K)),
        "at_grid": grid,
    }


def figure_metrics_vs_temperature(table: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.1), constrained_layout=True)
    temps = [1, 2, 4, 8]
    labels = (("accuracy", "Accuracy (%)", 100), ("nll", "NLL", 1), ("ece", "ECE (%)", 100))
    for ax, (key, ylabel, scale) in zip(axes, labels):
        means = [table[f"KD T={T}, a=0.5"][f"test_{key}_mean"] * scale for T in temps]
        lo = [min(table[f"KD T={T}, a=0.5"][f"test_{key}_seeds"]) * scale for T in temps]
        hi = [max(table[f"KD T={T}, a=0.5"][f"test_{key}_seeds"]) * scale for T in temps]
        ax.vlines(temps, lo, hi, color=BLUE, linewidth=1.2, alpha=0.5)
        ax.plot(temps, means, color=BLUE, marker="o", markersize=4, linewidth=1.6,
                label=r"KD, $\alpha=0.5$, with $T^2$")
        nt = table["KD T=4, a=0.5, no T^2"]
        ax.plot([4], [nt[f"test_{key}_mean"] * scale], linestyle="none", marker="D",
                markersize=4.5, color=ORANGE, label=r"KD, $T=4$, no $T^2$")
        st = table["Student (labels only)"][f"test_{key}_mean"] * scale
        ax.axhline(st, color=INK2, linewidth=1.0, linestyle="--", label="Student, labels only")
        ax.set_xscale("log", base=2)
        ax.set_xticks(temps, [str(t) for t in temps])
        ax.minorticks_off()
        ax.set_xlabel("Temperature $T$")
        ax.set_title(ylabel, fontsize=8, color=INK, loc="left")
    axes[0].legend(loc="lower left", fontsize=6.5)
    fig.savefig(FIG / "fmnist_metrics_vs_T.pdf")
    plt.close(fig)


def reliability(ax, logits, targets, title, color, bins=15):
    probs = F.softmax(logits, 1)
    conf, pred = probs.max(1)
    correct = (pred == targets).double()
    edges = np.linspace(0, 1, bins + 1)
    conf, correct = conf.numpy(), correct.numpy()
    centres, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            centres.append(conf[m].mean())
            accs.append(correct[m].mean())
            counts.append(m.sum())
    width = 1 / bins
    mids = [(lo + hi) / 2 for lo, hi in zip(edges[:-1], edges[1:])]
    acc_by_bin = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        # Bins with fewer than 20 images are not drawn (their accuracy is noise).
        acc_by_bin.append(correct[m].mean() if m.sum() >= 20 else np.nan)
    ax.bar(mids, acc_by_bin, width=width * 0.86, color=color, alpha=0.85, label="Accuracy")
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.9, linestyle="--")
    ece = vars(compute_classification_metrics(logits.float(), targets))["ece"]
    ax.set_title(f"{title}\nECE {ece * 100:.1f}% (3 seeds pooled)", fontsize=7.5, color=INK, loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")


def figure_reliability() -> None:
    panels = (
        ("Teacher", "teacher_seed{s}", INK2),
        ("Student, labels only", "student_seed{s}", BLUE),
        (r"Label smoothing, $\varepsilon=0.1$", "label_smoothing_eps0.1_seed{s}", ORANGE),
        (r"KD, $T=1$, $\alpha=0.75$", "kd_T1_alpha0.75_t2_seed{s}", AQUA),
    )
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 1.95), constrained_layout=True, sharey=True)
    for ax, (title, pattern, color) in zip(axes, panels):
        parts = [load("test", pattern.format(s=s)) for s in SEEDS]
        logits = torch.cat([p[0] for p in parts])
        targets = torch.cat([p[1] for p in parts])
        reliability(ax, logits, targets, title, color)
    axes[0].set_ylabel("Accuracy in bin")
    fig.savefig(FIG / "fmnist_reliability.pdf")
    plt.close(fig)


def figure_temperature_diagnostics(diag: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.15), constrained_layout=True)
    T = np.array(diag["temps"])
    ax = axes[0]
    ax.plot(T, diag["entropy"], color=BLUE, linewidth=1.6)
    ax.axhline(diag["log_K"], color=INK2, linestyle="--", linewidth=0.9)
    ax.text(0.55, diag["log_K"] - 0.17, r"$\log K$ (uniform)", fontsize=6.5, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Temperature $T$")
    ax.set_title(r"Mean entropy of teacher soft labels $H(p^{(T)})$", fontsize=8, loc="left", color=INK)
    ax = axes[1]
    ax.plot(T, diag["grad_t2"], color=BLUE, linewidth=1.6, label=r"with $T^2$: $\|T(q^{(T)}-p^{(T)})\|$")
    ax.plot(T, diag["grad_no_t2"], color=ORANGE, linewidth=1.6, label=r"no $T^2$: $\|(q^{(T)}-p^{(T)})/T\|$")
    ax.axhline(diag["logit_matching_limit"], color=INK2, linestyle="--", linewidth=0.9,
               label=r"limit $\|\tilde z-\tilde v\|/K$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Temperature $T$")
    ax.set_title("Mean norm of the soft-term gradient (per image)", fontsize=8, loc="left", color=INK)
    ax.legend(fontsize=6.5, loc="lower left")
    fig.savefig(FIG / "fmnist_temperature_diagnostics.pdf")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    table = summary_tables()
    boot = {
        "kd_selected_minus_student": per_image_bootstrap("kd_T1_alpha0.75_t2_seed{s}", "student_seed{s}"),
        "kd_T4_no_t2_minus_kd_T4_t2": per_image_bootstrap("kd_T4_alpha0.5_no_t2_seed{s}", "kd_T4_alpha0.5_t2_seed{s}"),
        "label_smoothing_minus_student": per_image_bootstrap("label_smoothing_eps0.1_seed{s}", "student_seed{s}"),
    }
    groups = teacher_groups()
    diag = temperature_diagnostics()
    json.dump(
        {"table": table, "bootstrap": boot, "teacher_groups": groups,
         "temperature_diagnostics": {k: v for k, v in diag.items() if k not in ("temps", "entropy", "grad_t2", "grad_no_t2")}},
        (OUT / "summary.json").open("w"), indent=2,
    )
    figure_metrics_vs_temperature(table)
    figure_reliability()
    figure_temperature_diagnostics(diag)

    print(f"{'config':<30}{'val acc':>9}{'val NLL':>9}{'test acc':>16}{'test NLL':>18}{'test ECE':>16}{'dNLL':>8}")
    for name, e in table.items():
        d = e.get("test_nll_paired_diff_mean", float("nan"))
        print(f"{name:<30}{e['validation_accuracy_mean']*100:9.2f}{e['validation_nll_mean']:9.4f}"
              f"{e['test_accuracy_mean']*100:9.2f}±{e['test_accuracy_sd']*100:4.2f}"
              f"{e['test_nll_mean']:10.4f}±{e['test_nll_sd']:.4f}"
              f"{e['test_ece_mean']*100:9.2f}±{e['test_ece_sd']*100:4.2f}{d:8.4f}")
    print(json.dumps(boot, indent=1))
    print(json.dumps(groups, indent=1))
    print(json.dumps(diag["at_grid"], indent=1), diag["logit_matching_limit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
