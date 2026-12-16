"""Recreate benchmark figures from the public, anonymised CSV tables."""

from pathlib import Path
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
COLORS = {"base": "#7C8694", "ppo": "#006FA6", "grpo": "#B75218", "sft": "#087C64"}
LABEL = {"base": "Base", "ppo": "PPO", "grpo": "GRPO", "sft": "SFT"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": "#32495B",
        "axes.titlecolor": "#112D3B",
        "axes.titleweight": "bold",
        "xtick.color": "#344B5C",
        "ytick.color": "#344B5C",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.titlepad": 11,
    }
)


def finish(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            HERE / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.14,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw_line(ax, x, values, method):
    color = COLORS[method]
    for v in values:
        ax.plot(x, v, color=color, alpha=0.16, lw=0.8)
    ax.plot(
        x,
        np.mean(values, axis=0),
        color=color,
        lw=2,
        marker="o",
        ms=3,
        label=LABEL[method],
    )
    ax.grid(axis="y", color="#DDE4E7", lw=0.6)
    ax.set_xlabel("PPO update" if len(x) == 10 else "Update")


def initial():
    r = read(DATA / "initial/training.csv")
    a = json.loads((DATA / "initial/evaluation.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 2.9), layout="constrained")
    values = np.array([float(i["reward"]) for i in r]).reshape(10, 10).mean(1)
    draw_line(ax[0], np.arange(10, 101, 10), [values], "ppo")
    ax[0].set_title("Training proofs accepted", loc="left")
    ax[0].set_ylabel("Mean in each 10-update block")
    ax[0].set_ylim(0, 1.04)
    ax[0].yaxis.set_major_formatter(PercentFormatter(1))
    ax[0].set_xticks([10, 30, 50, 70, 90, 100])
    ax[1].set_title("Test success by sampling budget", loc="left")
    for i, method in enumerate(["base", "ppo"]):
        scores = a["comparisons"]["test"]["pass_at"]["tuned" if i else "base"]
        ax[1].bar(
            np.arange(4) + (0.18 if i else -0.18),
            list(scores.values()),
            0.34,
            color=COLORS[method],
            label=LABEL[method],
        )
    ax[1].set_xticks(range(4), ["Pass@1", "Pass@2", "Pass@4", "Pass@8"])
    ax[1].set_ylim(0, 1)
    ax[1].grid(axis="y", color="#DDE4E7", lw=0.6)
    ax[1].yaxis.set_major_formatter(PercentFormatter(1))
    ax[1].legend(ncol=2, loc="upper left")
    finish(fig, "initial")


def study():
    tr = read(DATA / "training.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for method in ("sft", "ppo", "grpo"):
        key = (
            "first_loss"
            if method == "sft" and "first_loss" in tr[0]
            else ("loss" if method == "sft" else "reward")
        )
        matrix = np.array(
            [
                [
                    float(r[key])
                    for r in tr
                    if r["method"] == method and int(r["seed"]) == seed
                ]
                for seed in (41, 137, 313)
            ]
        )
        blocks = matrix.reshape(3, 16, 4).mean(axis=-1)
        draw_line(axes[int(method == "sft")], np.arange(4, 65, 4), blocks, method)
    for ax in axes:
        ax.set_xticks([4, 16, 32, 48, 64])
        ax.legend(ncol=2, loc="best")
    axes[0].set_title("RL training proof acceptance", loc="left")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylim(0, 1.03)
    axes[1].set_title("SFT reference-token loss", loc="left")
    axes[1].set_ylabel("Negative log likelihood (nats)")
    axes[1].set_ylim(bottom=0)
    finish(fig, "training")
    results = json.loads((DATA / "summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for ax, metric in zip(axes, ("pass1", "pass4")):
        for j, method in enumerate(("base", "sft", "ppo", "grpo")):
            stats = results["test"][method][metric]
            ax.bar(j, stats["mean"], 0.63, color=COLORS[method])
            ax.scatter(
                j + np.array([-0.11, 0, 0.11]),
                stats["by_seed"],
                s=20,
                edgecolors="white",
                linewidths=0.6,
                facecolors="#112D3B",
                zorder=4,
            )
            ax.text(
                j,
                max(stats["by_seed"]) + 0.039,
                f"{100*stats['mean']:.2f}%",
                ha="center",
                fontsize=8.5,
            )
        ax.set_title("Test Pass@" + metric[-1], loc="left")
        ax.set_ylim(0, 1.13)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(range(4), ["Base", "SFT", "PPO", "GRPO"])
        ax.grid(axis="y", color="#DDE4E7", lw=0.6)
    finish(fig, "evaluation")
    if "extended" in results:
        budgets()


def budgets():
    rows = read(DATA / "breakdown.csv")
    points = {
        (r["method"], int(r["budget"])): r
        for r in rows
        if r["subset"] == "all" and r["budget"]
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    methods = ["base", "sft", "ppo", "grpo"]
    for ax, metric, title in zip(
        axes,
        ("pass4", "at_limit"),
        ("Solved within four attempts", "Attempts reaching the token limit"),
    ):
        for i, method in enumerate(methods):
            pair = [float(points[method, limit][metric]) for limit in (160, 384)]
            ax.plot(pair, [i, i], lw=2, color=COLORS[method], alpha=0.55)
            for j, value in enumerate(pair):
                ax.scatter(
                    value,
                    i,
                    s=42,
                    marker="o" if j else "s",
                    color=COLORS[method] if j else "white",
                    edgecolor=COLORS[method],
                    linewidth=1.5,
                    zorder=4,
                )
        ax.set_title(title, loc="left")
        ax.set_yticks(range(4), [LABEL[m] for m in methods])
        ax.set_ylim(3.55, -0.55)
        ax.set_xlim(-0.035, 1.035)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", color="#DDE4E7", lw=0.6)
        for marker, color, label in [
            ("s", "white", "160 tokens"),
            ("o", "#32495B", "384 tokens"),
        ]:
            ax.scatter(
                [], [], marker=marker, color=color, edgecolor="#32495B", label=label
            )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2)
    finish(fig, "budgets")


if __name__ == "__main__":
    initial()
    if (DATA / "summary.json").is_file():
        study()
