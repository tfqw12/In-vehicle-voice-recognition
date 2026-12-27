"""Recreate the controlled-source figure from the public, text-free measurements."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "results/public/target_speaker_v1/stage7/controlled_source_mixture"
GAINS = ["overlap_minus6db", "overlap_0db", "overlap_plus6db", "overlap_plus12db"]
LABELS = ["−6", "0", "+6", "+12"]
BLUE, ORANGE, INK = "#176090", "#bd551b", "#192d3e"


def main():
    with (PUBLIC / "controlled_source_task_metrics.csv").open(encoding="utf-8") as stream:
        data = [x for x in csv.DictReader(stream) if x["method"] == "fallback"]
    plt.rcParams.update(
        {
            "svg.hashsalt": "aishell5-source-v2",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for ax, title in zip(
        axes, ["(a) Mixtures with additions", "(b) Competitor energy share", "(c) Local SI-SDR"]
    ):
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", pad=10)
        ax.set_xticks(np.arange(4), LABELS)
        ax.set_xlim(-0.5, 3.5)
        ax.set_xlabel("Competitor / target (dB)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe3ea", linewidth=0.75)
    axes[0].set_ylabel("Mixtures (%)")
    axes[1].set_ylabel("Component energy (%)")
    axes[1].set_ylim(-4, 104)
    axes[2].set_ylabel("SI-SDR (dB)")
    axes[2].axhline(0, color=INK, lw=0.75)
    rates = []
    for i, condition in enumerate(GAINS):
        rows = [x for x in data if x["condition"] == condition]
        added = [x for x in rows if int(x["added_samples"])]
        rate = 100 * len(added) / len(rows)
        rates.append(rate)
        axes[0].bar(i, rate, color=BLUE, width=0.57)
        axes[0].annotate(
            f"{len(added)}/{len(rows)}",
            (i, rate),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        if not added:
            continue
        shares = [100 * float(x["competitor_power_share"]) for x in added]
        energy = [
            sum(float(x[f"added_{k}_component_energy"]) for x in added) for k in ("target", "competitor")
        ]
        offsets = np.linspace(-0.19, 0.19, len(added)) if len(added) > 1 else np.zeros(1)
        axes[1].scatter(
            i + offsets, shares, s=20, color=BLUE, alpha=0.72, label="Clip" if i == 0 else None
        )
        axes[1].scatter(
            i,
            100 * energy[1] / sum(energy),
            s=54,
            marker="D",
            color=ORANGE,
            edgecolors="white",
            linewidth=0.7,
            label="Weighted" if i == 0 else None,
            zorder=3,
        )
        for k, pos, color, marker in [("target", -0.13, BLUE, "o"), ("competitor", 0.13, ORANGE, "s")]:
            vals = [float(x[f"added_{k}_si_sdr_db"]) for x in added if x[f"added_{k}_si_sdr_db"]]
            if vals:
                axes[2].scatter(
                    i + pos,
                    np.median(vals),
                    s=45,
                    marker=marker,
                    color=color,
                    label=k.capitalize() if i == 0 else None,
                )
    axes[0].set_ylim(0, 1.22 * max(rates))
    for ax in axes[1:]:
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.25),
            ncol=2,
            handletextpad=0.3,
            columnspacing=0.8,
            fontsize=9,
        )
    stem = PUBLIC / "controlled_source_figure"
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    svg = stem.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if (ROOT / "manuscript").is_dir():
        fig.savefig(ROOT / "manuscript/fig7_controlled_source.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
