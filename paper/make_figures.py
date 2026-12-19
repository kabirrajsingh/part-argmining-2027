"""Generate understated academic vector PDF figures for the PART 2027 system paper."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Understated academic palette
INK = "#111111"
CHARCOAL = "#333333"
MID_GRAY = "#555555"
SLATE_NAVY = "#2B4C7E"
MUTED_BLUE = "#7B93B0"
LIGHT_GRAY = "#C8CED6"
MUTED_RUST = "#B85D3B"


def make_pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.6, 1.65), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 2.65)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8F8F8", ec=CHARCOAL):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.05",
            facecolor=fc, edgecolor=ec, linewidth=1.0,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h - 0.27, title,
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK,
        )
        ax.plot(
            [x + 0.08, x + w - 0.08], [y + h - 0.44, y + h - 0.44],
            color="#BBBBBB", lw=0.6,
        )
        ax.text(
            x + w / 2, y + (h - 0.46) / 2, body,
            ha="center", va="center", fontsize=6.65, color=INK, linespacing=1.32,
        )

    def arrow(x1, y1, x2, y2, color=CHARCOAL, ls="-"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.42,head_width=0.22",
                color=color, lw=1.05, ls=ls,
            ),
        )

    # 5 stages left-to-right in clean monochrome academic style
    box(0.08, 0.62, 1.76, 1.88,
        "Prompt Views",
        "Binary view ($P_{\\mathrm{bin}}$)\nMulti-label view ($P_{\\mathrm{ml}}$)\n\nSame attack graph\n(up to 357 witnesses)",
        fc="#FFFFFF", ec=CHARCOAL)

    box(2.14, 0.62, 1.76, 1.88,
        "1. Sentence Splitter",
        "Abbreviation-safe split\n(Dr., Prof., quotes)\n\nGroup into chunks\nof 16 sentences",
        fc="#F8F8F8", ec=CHARCOAL)

    box(4.20, 0.62, 1.96, 1.88,
        "2. QLoRA Extractor",
        "Qwen2.5-7B-Instruct\n(4-bit QLoRA, $r$=32)\n\n[i] A|att|tgt\n[i] C|wit|claim\n[i] Q|claim or N",
        fc="#F8F8F8", ec=CHARCOAL)

    box(6.46, 0.62, 1.92, 1.88,
        "3. Cross-Prompt Check",
        "Compare $G_{\\mathrm{bin}}$ and $G_{\\mathrm{ml}}$\nFlag edge/speaker diffs\nor cycles\n\nRe-extract up to 20\nsuspect sentences",
        fc="#F8F8F8", ec=CHARCOAL)

    box(8.68, 0.62, 1.84, 1.88,
        "4. Grounded Solver",
        "Two-pass speaker-only\nnode registration\n\nExact Dung fixed-point\nsolver ($<$1 ms/puzzle)\nTask 1 & Task 2 output",
        fc="#F8F8F8", ec=CHARCOAL)

    # Forward arrows
    arrow(1.87, 1.56, 2.11, 1.56)
    arrow(3.93, 1.56, 4.17, 1.56)
    arrow(6.19, 1.56, 6.43, 1.56)
    arrow(8.41, 1.56, 8.65, 1.56)

    # Dashed feedback loop below boxes 3 -> 2
    ax.annotate(
        "", xy=(5.18, 0.56), xytext=(7.42, 0.56),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.42,head_width=0.22",
            color=MID_GRAY, lw=1.0, ls="--",
            connectionstyle="arc3,rad=-0.19",
        ),
    )
    ax.text(
        6.30, 0.14, "re-extract suspect sentences one by one",
        ha="center", va="center", fontsize=6.9, color="#444444", style="italic",
    )

    fig.savefig(OUT_DIR / "fig_pipeline.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig_pipeline.png", dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_pipeline.pdf / .png")


def make_set3_analysis_figure():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 2.02), dpi=300,
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.28},
    )

    # --- Panel A: 5 Controlled Set 3 Shift Blocks (n=200 each) ---
    blocks = [
        "B3: World-Fact\nDistractors",
        "B2: Multi-\nPredicate",
        "B1: Inverted\nQuotes",
        "B4: Nonce\nSymbols",
        "B5: Shuffled\n+ Trust",
    ]
    r1_em = [99.5, 97.5, 85.5, 82.5, 49.5]
    r3_em = [35.0, 22.0, 22.0, 0.0, 12.5]

    y = np.arange(len(blocks))
    h = 0.36
    bars1 = ax1.barh(y - h / 2, r1_em, height=h, color=SLATE_NAVY, label="Run 1 (QLoRA)", edgecolor="white", lw=0.4)
    bars3 = ax1.barh(y + h / 2, r3_em, height=h, color=LIGHT_GRAY, label="Run 3 (Zero-Shot)", edgecolor="white", lw=0.4)

    # Muted rust highlight on B5 bottleneck
    bars1[-1].set_color(MUTED_RUST)

    ax1.set_yticks(y)
    ax1.set_yticklabels(blocks)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Task 2 strict exact match (%)")
    ax1.set_title("(a) Set 3 exact match by shift block", fontweight="bold", pad=22)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color="#999999")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i, b in enumerate(bars1):
        w = b.get_width()
        col = MUTED_RUST if i == len(bars1) - 1 else INK
        ax1.text(w + 1.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=7.1, fontweight="bold", color=col)
    for b in bars3:
        w = b.get_width()
        ax1.text(w + 1.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=6.8, color=MID_GRAY)

    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2,
        frameon=False, fontsize=7.2, columnspacing=1.0, handletextpad=0.4,
    )

    # --- Panel B: Star-Trees (n=495, med depth 39) vs Deep Chains (n=505, med depth 249) ---
    metrics = ["Binary\nAcc.", "ML\nMean F1", "ML Strict\nExact"]
    tree_r1 = [100.0, 99.1, 87.3]
    chain_r1 = [85.7, 90.0, 78.6]
    chain_r3 = [54.9, 66.2, 17.6]

    x = np.arange(len(metrics))
    bw = 0.25
    bt = ax2.bar(x - bw, tree_r1, width=bw, color=MUTED_BLUE, label="R1: Trees (d=39)", edgecolor="white", lw=0.4)
    bc = ax2.bar(x, chain_r1, width=bw, color=SLATE_NAVY, label="R1: Chains (d=249)", edgecolor="white", lw=0.4)
    b3 = ax2.bar(x + bw, chain_r3, width=bw, color=LIGHT_GRAY, label="R3: Chains (ZS)", edgecolor="white", lw=0.4)

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Trees vs. deep chains on Set 3", fontweight="bold", pad=22)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#999999")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for grp, col in [(bt, "#4B637D"), (bc, SLATE_NAVY), (b3, MID_GRAY)]:
        for bar in grp:
            hval = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, hval + 1.8, f"{hval:.1f}",
                ha="center", va="bottom", fontsize=6.8,
                fontweight="bold" if col != MID_GRAY else "normal", color=col,
            )

    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=3,
        frameon=False, fontsize=6.4, columnspacing=0.6, handlelength=1.0, handletextpad=0.3,
    )

    fig.savefig(OUT_DIR / "fig_set3_analysis.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig_set3_analysis.png", dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved fig_set3_analysis.pdf / .png")


if __name__ == "__main__":
    make_pipeline_figure()
    make_set3_analysis_figure()
