"""Synthetic example with known class probabilities (NumPy + SciPy only).

Data: K = 3 classes in 2 dimensions, Gaussian class-conditionals with a shared
identity covariance and known priors, so the true posterior is

    p*(y | x) = softmax(W* x + b*),  w*_k = mu_k,  b*_k = -|mu_k|^2 / 2 + log pi_k.

Student: softmax regression q(x) = softmax(W x + b), i.e. well specified.
Teachers: "oracle" outputs the true logits; "over-confident" outputs twice the
true logits (same arg-max everywhere, sharper probabilities).
Objective: (1 - alpha) CE(y, q) + alpha T^2 KL(p^(T) || q^(T)), averaged over
the n training points, plus a very small ridge penalty (1e-5 |W|^2) so that the
hard-label fit stays finite when a small sample is (nearly) separable.  It is minimised with L-BFGS using
the closed-form gradient of Proposition 3.

    python -m src.synthetic

Outputs ``results/synthetic/summary.json`` and ``reports/figures/synthetic_*.pdf``.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import check_grad, minimize
from scipy.special import log_softmax, softmax

K, D = 3, 2
ANGLES = np.deg2rad([90.0, 210.0, 330.0])
RADIUS = 1.4
MU = RADIUS * np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)  # (K, D)
PRIORS = np.array([0.5, 0.3, 0.2])
W_STAR = MU.copy()
B_STAR = -0.5 * (MU**2).sum(1) + np.log(PRIORS)
RIDGE = 1e-5

SAMPLE_SIZES = (30, 100, 1000)
ALPHAS = (0.0, 0.5, 1.0)
TEMPERATURES = (1.0, 4.0)
TEACHERS = {"oracle": 1.0, "over-confident": 2.0}
REPEATS = 50
TEST_SIZE = 50_000

OUT = Path("results/synthetic")
FIG = Path("reports/figures")


def sample(n: int, rng: np.random.Generator):
    y = rng.choice(K, size=n, p=PRIORS)
    x = MU[y] + rng.standard_normal((n, D))
    return x, y


def true_logits(x: np.ndarray) -> np.ndarray:
    return x @ W_STAR.T + B_STAR


def objective(theta, x, y_onehot, v, T, alpha):
    """Distillation objective and its closed-form gradient (Proposition 3)."""
    W = theta[: K * D].reshape(K, D)
    b = theta[K * D :]
    z = x @ W.T + b
    n = x.shape[0]
    loss, g = 0.0, np.zeros_like(z)
    if alpha < 1.0:
        logq1 = log_softmax(z, axis=1)
        loss += (1 - alpha) * -(y_onehot * logq1).sum() / n
        g += (1 - alpha) * (np.exp(logq1) - y_onehot)
    if alpha > 0.0:
        logp = log_softmax(v / T, axis=1)
        logq = log_softmax(z / T, axis=1)
        p = np.exp(logp)
        loss += alpha * T**2 * (p * (logp - logq)).sum() / n
        g += alpha * T * (np.exp(logq) - p)
    g /= n
    loss += RIDGE * (W**2).sum()
    grad_W = g.T @ x + 2 * RIDGE * W
    grad_b = g.sum(0)
    return loss, np.concatenate([grad_W.ravel(), grad_b])


def fit(x, y, v, T, alpha):
    y_onehot = np.eye(K)[y]
    res = minimize(
        objective, np.zeros(K * D + K), args=(x, y_onehot, v, T, alpha),
        jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-10, "ftol": 1e-14},
    )
    return res.x[: K * D].reshape(K, D), res.x[K * D :]


def ece(probs, y, bins=15):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def evaluate(W, b, x, y, pstar):
    logq = log_softmax(x @ W.T + b, axis=1)
    q = np.exp(logq)
    return {
        "accuracy": float((q.argmax(1) == y).mean()),
        "nll": float(-logq[np.arange(len(y)), y].mean()),
        "ece": float(ece(q, y)),
        "kl_to_truth": float((pstar * (np.log(pstar) - logq)).sum(1).mean()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # Fixed large test set; Bayes reference values.
    x_test, y_test = sample(TEST_SIZE, rng)
    pstar_test = softmax(true_logits(x_test), axis=1)
    bayes = {
        "accuracy": float((pstar_test.argmax(1) == y_test).mean()),
        "expected_accuracy": float(pstar_test.max(1).mean()),
        "nll": float(-np.log(pstar_test[np.arange(TEST_SIZE), y_test]).mean()),
        "ece": float(ece(pstar_test, y_test)),
    }
    over = softmax(2 * true_logits(x_test), axis=1)
    over_teacher = evaluate(2 * W_STAR, 2 * B_STAR, x_test, y_test, pstar_test)

    # Gradient check of the closed form used by the optimiser.
    xg, yg = sample(20, rng)
    grad_errors = []
    for T, alpha in product((1.0, 4.0), (0.0, 0.5, 1.0)):
        theta = rng.standard_normal(K * D + K)
        f = lambda th: objective(th, xg, np.eye(K)[yg], 2 * true_logits(xg), T, alpha)[0]
        gfun = lambda th: objective(th, xg, np.eye(K)[yg], 2 * true_logits(xg), T, alpha)[1]
        grad_errors.append(float(check_grad(f, gfun, theta, epsilon=1e-6)))

    results = []
    for teacher, scale in TEACHERS.items():
        for n, alpha, T in product(SAMPLE_SIZES, ALPHAS, TEMPERATURES):
            if alpha == 0.0 and T != 1.0:
                continue  # T has no effect without the soft term
            reps = []
            rep_rng = np.random.default_rng([2026, n, int(alpha * 100), int(T)])
            for _ in range(REPEATS):
                x, y = sample(n, rep_rng)
                W, b = fit(x, y, scale * true_logits(x), T, alpha)
                reps.append(evaluate(W, b, x_test, y_test, pstar_test))
            row = {"teacher": teacher, "n": n, "alpha": alpha, "T": T}
            for key in reps[0]:
                vals = np.array([r[key] for r in reps])
                row[f"{key}_mean"] = float(vals.mean())
                row[f"{key}_se"] = float(vals.std(ddof=1) / np.sqrt(len(vals)))
                row[f"{key}_median"] = float(np.median(vals))
            results.append(row)
            print(f"{teacher:<15} n={n:<5} a={alpha:<4} T={T:<3} "
                  f"acc {row['accuracy_mean']:.4f}  nll {row['nll_mean']:.4f}  "
                  f"ece {row['ece_mean']:.4f}  KL {row['kl_to_truth_mean']:.5f}±{row['kl_to_truth_se']:.5f}")

    summary = {
        "setup": {"mu": MU.tolist(), "priors": PRIORS.tolist(), "ridge": RIDGE,
                  "repeats": REPEATS, "test_size": TEST_SIZE},
        "bayes": bayes, "over_confident_teacher_itself": over_teacher,
        "gradient_check_max_error": max(grad_errors), "results": results,
    }
    json.dump(summary, (OUT / "summary.json").open("w"), indent=2)
    print("bayes", bayes, "\nover-confident teacher", over_teacher, "\ngrad check", max(grad_errors))
    figure(results, bayes)
    return 0


def figure(results, bayes):
    plt.rcParams.update({
        "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    colours = {0.0: "#666666", 0.5: "#257de0", 1.0: "#f47230"}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.55), layout="constrained")

    def rows(teacher, alpha, T):
        return sorted((r for r in results if r["teacher"] == teacher and r["alpha"] == alpha
                       and r["T"] == (1.0 if alpha == 0 else T)), key=lambda r: r["n"])

    for ax, teacher in zip(axes[:2], ("oracle", "over-confident")):
        for alpha in ALPHAS:
            for T, style in ((1.0, "-"), (4.0, ":")):
                if alpha == 0 and T == 4.0:
                    continue
                rs = rows(teacher, alpha, T)
                ns = [r["n"] for r in rs]
                kl = [r["kl_to_truth_mean"] for r in rs]
                label = (rf"$\alpha={alpha:g}$" + ("" if alpha == 0 else f", $T={T:g}$"))
                ax.plot(ns, kl, style, color=colours[alpha], marker="o", markersize=3.5,
                        linewidth=1.5, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(SAMPLE_SIZES, [str(n) for n in SAMPLE_SIZES])
        ax.minorticks_off()
        ax.set_xlabel("Training sample size $n$")
        ax.set_title(f"{teacher.capitalize()} teacher: " + r"$\mathbb{E}_x\,\mathrm{KL}(p^*\|q)$",
                     fontsize=8, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6.5, loc="outside lower center", ncol=5)
    axes[0].set_ylim(1e-11, 3)
    axes[0].text(1000, 1.5e-11, r"$\alpha=1$: exact recovery (ridge residual only)", fontsize=5.8,
                 ha="right", va="bottom", color="#666666")

    ax = axes[2]
    pick = [rows("oracle", 0.0, 1.0)[-1], rows("oracle", 1.0, 1.0)[-1], rows("over-confident", 1.0, 1.0)[-1]]
    nll = [r["nll_mean"] for r in pick]
    acc = [r["accuracy_mean"] for r in pick]
    xs = np.arange(3)
    ax.bar(xs, nll, width=0.55, color=["#666666", "#257de0", "#f47230"])
    ax.axhline(bayes["nll"], color="#191919", linestyle="--", linewidth=0.9)
    for xpos, l in zip(xs, nll):
        ax.text(xpos, l + 0.012, f"{l:.3f}", ha="center", fontsize=6.3, color="#191919")
    names = [f"Labels only\n" + r"($\alpha=0$)" + f"\nacc {acc[0]*100:.1f}%",
             f"Oracle\n" + r"($\alpha=1$)" + f"\nacc {acc[1]*100:.1f}%",
             f"Over-conf.\n" + r"($\alpha=1$)" + f"\nacc {acc[2]*100:.1f}%"]
    ax.set_xticks(xs, names, fontsize=6.3)
    ax.set_ylim(0, max(nll) * 1.25)
    ax.set_title(r"Test NLL, $n=1000$, $T=1$", fontsize=8, loc="left")
    ax.set_xlabel(f"dashed line: Bayes NLL {bayes['nll']:.3f}", fontsize=6.5)
    fig.savefig(FIG / "synthetic_results.pdf")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
