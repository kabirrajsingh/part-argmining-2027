"""Generate publication-grade vector PDF figures for the PART 2027 ACL system paper."""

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
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Cohesive ACL academic palette
NAVY = "#1B365D"
TEAL = "#0E7490"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
LIGHT_BLUE = "#EFF6FF"
LIGHT_TEAL = "#ECFEFF"
LIGHT_AMBER = "#FFFBEB"
BORDER = "#CBD5E1"
RED_ACCENT = "#B91C1C"


def make_pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.8, 1.88), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.05)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color=NAVY):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h - 0.28, title,
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=title_color,
        )
        ax.text(
            x + w / 2, y + (h - 0.44) / 2, body,
            ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.30,
        )

    def arrow(x1, y1, x2, y2, color=SLATE, rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.25",
                color=color, lw=1.25,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )

    # 5 stages left-to-right with generous horizontal margin inside each box
    box(0.08, 0.62, 1.76, 1.98,
        "Dual Prompt Views",
        "Binary view ($P_{\\mathrm{bin}}$)\nMulti-label view ($P_{\\mathrm{ml}}$)\n\nSame attack graph;\npaired realizations\n($\\leq$357 witnesses)",
        LIGHT_BG, BORDER, NAVY)

    box(2.14, 0.62, 1.76, 1.98,
        "1. Sentence Chunker",
        "Abbrev.-safe split\n(Dr., Prof., quotes)\n\n16 sentences / chunk\nLinear $O(N)$ scaling;\n0 context truncation",
        LIGHT_BLUE, "#93C5FD", NAVY)

    box(4.20, 0.62, 1.96, 1.98,
        "2. QLoRA 7B Extractor",
        "Qwen2.5-7B-Instruct\n($r$=32, 80.7M params)\n\n[i] A | att | tgt\n[i] C | wit | claim\n[i] Q | claim / N",
        LIGHT_TEAL, "#67E8F9", TEAL)

    box(6.46, 0.62, 1.92, 1.98,
        "3. Cross-Prompt Verify",
        "Compare $G_{\\mathrm{bin}}$ vs $G_{\\mathrm{ml}}$\nFlag edge diffs, isolated\nnodes & cycles\n\nRe-extract suspect\nsentences 1-by-1",
        LIGHT_AMBER, "#FCD34D", "#92400E")

    box(8.68, 0.62, 1.84, 1.98,
        "4. Grounded Solver",
        "Two-pass speaker-only\nnode registration\n\nExact Dung fixed-point\nsolver ($<$1 ms/puzzle)\n$\\rightarrow$ Task 1 & Task 2",
        LIGHT_BG, NAVY, NAVY)

    # Forward arrows
    arrow(1.88, 1.61, 2.11, 1.61)
    arrow(3.94, 1.61, 4.17, 1.61)
    arrow(6.20, 1.61, 6.43, 1.61)
    arrow(8.42, 1.61, 8.65, 1.61)

    # Feedback loop arrow arching cleanly BELOW boxes 3 -> 2
    ax.annotate(
        "", xy=(5.18, 0.56), xytext=(7.42, 0.56),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=AMBER, lw=1.25, ls="--",
            connectionstyle="arc3,rad=-0.20",
        ),
    )
    ax.text(
        6.30, 0.14, "label-free single-sentence re-extraction (suspect sentences only)",
        ha="center", va="center", fontsize=6.9, color="#92400E", style="italic",
    )

    # Compliance badge top
    ax.text(
        5.30, 2.86,
        "100% Open-Weight $\\leq$8B (7.62B merged BF16, Apache-2.0)  |  Zero Closed APIs  |  Frozen Pre-Test (Run 1)",
        ha="center", va="center", fontsize=7.2, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.7),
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
    bars1 = ax1.barh(y - h / 2, r1_em, height=h, color=NAVY, label="Run 1 (QLoRA)", edgecolor="white", lw=0.5)
    bars3 = ax1.barh(y + h / 2, r3_em, height=h, color="#94A3B8", label="Run 3 (Zero-Shot)", edgecolor="white", lw=0.5)

    # Highlight B5 bar in amber to mark dominant bottleneck
    bars1[-1].set_color(AMBER)

    ax1.set_yticks(y)
    ax1.set_yticklabels(blocks)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Task 2 Strict Exact-Match Accuracy (%)")
    ax1.set_title("(a) Official Set 3 by 200-Puzzle Shift Block", fontweight="bold", pad=22)
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i, b in enumerate(bars1):
        w = b.get_width()
        col = "#92400E" if i == len(bars1) - 1 else "#0F172A"
        ax1.text(w + 1.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=7.2, fontweight="bold", color=col)
    for b in bars3:
        w = b.get_width()
        ax1.text(w + 1.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=6.9, color="#475569")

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
    bt = ax2.bar(x - bw, tree_r1, width=bw, color=TEAL, label="R1: Trees (d=39)", edgecolor="white", lw=0.5)
    bc = ax2.bar(x, chain_r1, width=bw, color=NAVY, label="R1: Chains (d=249)", edgecolor="white", lw=0.5)
    b3 = ax2.bar(x + bw, chain_r3, width=bw, color="#CBD5E1", label="R3: Chains (ZS)", edgecolor="white", lw=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Set 3 Topology & Parity-Cascade Effect", fontweight="bold", pad=22)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for grp, col in [(bt, TEAL), (bc, NAVY), (b3, "#475569")]:
        for bar in grp:
            hval = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hval + 1.8, f"{hval:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if col != "#475569" else "normal", color=col)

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
