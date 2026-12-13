"""Regenerate docs/images/*.png.

    python scripts/make_figures.py

Figures 1 and 3 run the library on synthetic data (tone 'voices' and random 192-D vectors from
tests/synth.py; no real speech). Figures 4 and 5 plot numbers measured with the original tools,
written out below with their conditions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))

from scenes import conversation, enrollment_audio, setup  # noqa: E402
from synth import SR, make_voices, render, tone_vad, windows_of  # noqa: E402

from voicesieve import TurnConfig, enroll, extract_detailed  # noqa: E402
from voicesieve.threshold import GRID, error_curves, suggest_threshold  # noqa: E402

OUT = ROOT / "docs" / "images"
ACCENT = "#0a58ca"
GRAY = "#8a8f98"
LIGHT = "#d5d8dd"
DARK = "#24292f"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "axes.edgecolor": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})
DPI = 100  # figsize 12 in -> 1200 px


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print("wrote", OUT / name)


# ----------------------------------------------------------------- 1. hero

def hero() -> None:
    v, clean, shifted = setup(0)
    profile = enroll(enrollment_audio(0), SR, embedder=clean, vad=tone_vad)
    turns, dur = conversation(seed=1)
    wav = render(turns, dur, SR, seed=1)
    ex = extract_detailed(wav, SR, profile, TurnConfig(min_length=1.0), embedder=shifted, vad=tone_vad)
    t0, t1 = 60.0, 150.0

    fig, axes = plt.subplots(3, 1, figsize=(12, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [0.55, 2.2, 0.55], "hspace": 0.12})
    a0, a1, a2 = axes
    names = {0: "target", 1: "similar voice", 2: "other voice"}
    for tr in turns:
        if tr.end < t0 or tr.start > t1:
            continue
        k = tr.speakers[0]
        a0.add_patch(Rectangle((tr.start, 0), tr.end - tr.start, 1, color=ACCENT if k == 0 else (GRAY if k == 1 else LIGHT), lw=0))
    a0.set_ylim(0, 1)
    a0.set_yticks([])
    a0.set_ylabel("truth", rotation=0, ha="right", va="center")
    a0.spines["left"].set_visible(False)

    c = ex.windows.center
    m = (c >= t0) & (c <= t1)
    a1.scatter(c[m], ex.similarity[m], s=16, color=GRAY, label="window similarity to profile (raw)", zorder=2)
    # draw the decision score per speech region, so lines do not bridge silences
    first = True
    for r in np.unique(ex.windows.region[m]):
        k = m & (ex.windows.region == r)
        a1.plot(c[k], ex.score[k], color=ACCENT, lw=2.4, zorder=3, label="decision score (after all steps)" if first else None)
        first = False
    a1.axhline(ex.threshold, color=DARK, lw=1.2, ls="--", zorder=1, label=f"threshold {ex.threshold:.2f}")
    a1.set_ylabel("cosine similarity")
    a1.set_ylim(0.0, 0.85)
    a1.legend(loc="lower left", frameon=False, ncol=3, fontsize=12.5)

    for s in ex.segments:
        if s.end < t0 or s.start > t1:
            continue
        a2.add_patch(Rectangle((s.core_start, 0), s.core_end - s.core_start, 1, color=ACCENT, lw=0))
    a2.set_ylim(0, 1)
    a2.set_yticks([])
    a2.set_ylabel("kept", rotation=0, ha="right", va="center")
    a2.spines["left"].set_visible(False)
    a2.set_xlim(t0, t1)
    a2.set_xlabel("time (s)")

    handles = [Rectangle((0, 0), 1, 1, color=ACCENT), Rectangle((0, 0), 1, 1, color=GRAY), Rectangle((0, 0), 1, 1, color=LIGHT)]
    a0.legend(handles, [names[0], names[1], names[2]], loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    fig.suptitle("Synthetic conversation: windows scored against the profile, target turns kept",
                 x=0.07, y=0.985, ha="left", fontsize=17)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.83, bottom=0.11)
    save(fig, "hero.png")


# ----------------------------------------------------------------- 2. pipeline

def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", accent=False, dashed=False):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=ACCENT if accent else "white",
                               edgecolor=ACCENT if accent else DARK, lw=1.6, ls="--" if dashed else "-"))
        col = "white" if accent else DARK
        ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center", fontsize=14, color=col, weight="bold")
        if sub:
            ax.text(x + w / 2, y + h * 0.34, sub, ha="center", va="center", fontsize=11.5, color=col, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, color=DARK, lw=1.4,
                                     shrinkA=0, shrinkB=0))

    def line(xs, ys):
        ax.plot(xs, ys, color=DARK, lw=1.4)

    # shared front
    y, h = 5.3, 1.0
    box(0.35, y, 2.2, h, "audio", "array or file")
    box(3.0, y, 2.2, h, "vocals only", "Demucs, optional", dashed=True)
    box(5.65, y, 2.2, h, "speech regions", "Silero VAD")
    box(8.45, y, 3.4, h, "profile", "enroll() or discover()", accent=True)
    arrow(2.55, y + h / 2, 3.0, y + h / 2)
    arrow(5.2, y + h / 2, 5.65, y + h / 2)
    ax.text(10.15, y - 0.25, "compared with every window", ha="center", va="center", fontsize=12, color=ACCENT)

    w, gap, h2 = 2.16, 0.2, 1.3
    xs = [0.35 + i * (w + gap) for i in range(5)]
    lanes = [
        (3.05, "TurnConfig: turns inside conversations", [
            ("windows", "1.5 s, hop 0.75 s\nECAPA embedding"),
            ("adapt", "mix in this\nrecording's voice"),
            ("voice groups", "cluster, judge\nper group"),
            ("re-learn line", "logistic regression\nper recording"),
            ("smooth + join", "median per region\njoin gaps < 1 s"),
        ]),
        (0.75, "UtteranceConfig: whole clean utterances", [
            ("utterances", "join gaps < 0.3 s\nsplit > 15 s"),
            ("1st pass", "whole >= 0.45\nwindow min >= 0.25"),
            ("re-centre", "top 50 % of kept\n+ profile"),
            ("2nd pass", "same two checks"),
            ("keep / reject", "with a reason"),
        ]),
    ]
    # connector from the speech regions down the left edge into both lanes
    line([6.75, 6.75], [y, 4.95])
    line([6.75, 0.12], [4.95, 4.95])
    line([0.12, 0.12], [4.95, lanes[1][0] + h2 / 2])
    for ly, title, steps in lanes:
        ax.text(0.35, ly + h2 + 0.25, title, fontsize=15, weight="bold", color=ACCENT, va="center")
        arrow(0.12, ly + h2 / 2, 0.35, ly + h2 / 2)
        for x, (t, sub) in zip(xs, steps):
            box(x, ly, w, h2, t, sub)
        for x in xs[:-1]:
            arrow(x + w, ly + h2 / 2, x + w + gap, ly + h2 / 2)
    ax.text(11.86, 0.3, "output: segments (start, end, similarity)", ha="right", va="center", fontsize=13, color=DARK)
    save(fig, "pipeline.png")


# ----------------------------------------------------------------- 3. threshold

def threshold() -> None:
    v = make_voices(0)
    # windows whose closeness to their voice varies (cosine 0.45-0.8), as with real noise and music
    spread = np.random.default_rng(9).uniform(0.45, 0.8, 1200)

    def scores(center, idx, seed):
        return np.array([windows_of(center, 1, spread=spread[i], seed=seed + i)[0] @ v.profile for i in idx])

    target = scores(v.target, range(0, 600), 1000)
    similar = scores(v.similar, range(600, 1000), 2000)
    distant = scores(v.distant, range(1000, 1200), 3000)
    others = np.r_[similar, distant]
    t, _ = suggest_threshold(target, others)
    miss, fa = error_curves(target, others)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"wspace": 0.28})
    bins = np.linspace(-0.2, 0.9, 56)
    a0.hist(others, bins=bins, color=GRAY, alpha=0.85, label="other voices")
    a0.hist(target, bins=bins, color=ACCENT, alpha=0.85, label="target")
    a0.axvline(t, color=DARK, ls="--", lw=1.4, label=f"chosen {t:.3f}")
    a0.set_xlabel("window similarity to profile")
    a0.set_ylabel("windows")
    a0.set_title("Score distributions", loc="left")
    a0.legend(frameon=False, loc="upper left")

    a1.plot(GRID, miss, color=ACCENT, lw=2.2, label="target missed")
    a1.plot(GRID, fa, color=GRAY, lw=2.2, label="others accepted")
    a1.plot(GRID, miss + fa, color=DARK, lw=1.4, ls=":", label="sum")
    a1.axvline(t, color=DARK, ls="--", lw=1.4)
    a1.set_xlim(0.0, 0.9)
    a1.set_xlabel("threshold")
    a1.set_ylabel("rate")
    a1.set_title("Errors by threshold", loc="left")
    a1.legend(frameon=False, loc="center right")
    fig.suptitle("Automatic threshold: the point with the fewest errors (synthetic 192-D vectors)",
                 x=0.07, ha="left", fontsize=16)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.14)
    save(fig, "threshold.png")


# ----------------------------------------------------------------- 4. measured ranges and precision

# Original tool's test: 3 voices synthesised with a TTS model, mixed with BGM at 6 dB,
# Demucs vocals, fixed random seed; cosine similarity to the re-centred profile (ECAPA).
MEASURED_RANGES = [
    ("target", 0.474, 0.870),
    ("similar female voice", 0.005, 0.386),
    ("male voice", 0.025, 0.293),
    ("overlap: whole", 0.131, 0.621),
    ("overlap: lowest window", 0.079, 0.193),
]
MEASURED_RESULT = {"recall_time": 0.901, "precision_time": 1.000, "precision_without_window_check": 0.925}


def measured() -> None:
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [2.0, 1.0], "wspace": 0.12})
    labels = [r[0] for r in MEASURED_RANGES][::-1]
    for i, (name, lo, hi) in enumerate(MEASURED_RANGES[::-1]):
        col = ACCENT if name == "target" else GRAY
        a0.plot([lo, hi], [i, i], color=col, lw=9, solid_capstyle="butt")
        a0.text(hi + 0.015, i, f"{lo:.3f}-{hi:.3f}", va="center", fontsize=12, color=DARK, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    a0.axvline(0.45, color=DARK, ls="--", lw=1.3, label="whole utterance >= 0.45")
    a0.axvline(0.25, color=DARK, ls=":", lw=1.3, label="lowest window >= 0.25")
    a0.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=12)
    a0.set_yticks(range(len(labels)))
    a0.set_yticklabels(labels)
    a0.set_xlim(0, 1.12)
    a0.set_ylim(-0.6, len(labels) - 0.4)
    a0.set_xlabel("cosine similarity (ECAPA)")

    names = ["with lowest-\nwindow check", "without"]
    vals = [MEASURED_RESULT["precision_time"], MEASURED_RESULT["precision_without_window_check"]]
    bars = a1.bar(names, vals, color=[ACCENT, GRAY], width=0.6)
    for b, val in zip(bars, vals):
        a1.text(b.get_x() + b.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=14)
    a1.set_ylim(0.85, 1.02)
    a1.set_ylabel("precision (time)")
    a1.text(0.5, -0.27, f"recall with the check: {MEASURED_RESULT['recall_time']:.3f}", transform=a1.transAxes,
            ha="center", fontsize=12)
    fig.suptitle("UtteranceConfig, original tool's test: 3 TTS voices, BGM at 6 dB", x=0.02, ha="left", fontsize=16)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.8, bottom=0.2)
    save(fig, "measured.png")


# ----------------------------------------------------------------- 5. embedding models

# Original tool's comparison on hand-labelled windows (target vs. other voices), raw similarity.
# The test split is small; the numbers move a lot with a few windows.
MODEL_AUC = [  # (model, dev AUC, test AUC)
    ("ECAPA-TDNN\n(SpeechBrain)", 0.961, 0.711),
    ("CAM++", 0.948, 0.511),
    ("ResNet34\n(WeSpeaker)", 0.740, 0.533),
]


def models() -> None:
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(MODEL_AUC))
    w = 0.36
    dev = [m[1] for m in MODEL_AUC]
    test = [m[2] for m in MODEL_AUC]
    b0 = ax.bar(x - w / 2, dev, w, color=LIGHT, label="dev")
    b1 = ax.bar(x + w / 2, test, w, color=[ACCENT, GRAY, GRAY], label="test (small)")
    for bars in (b0, b1):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=13)
    ax.axhline(0.5, color=DARK, ls=":", lw=1.2)
    ax.set_xlim(-0.6, 2.95)
    ax.text(2.93, 0.515, "chance", fontsize=12, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in MODEL_AUC])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("AUC, target vs. others")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("Speaker embedding models, raw window similarity (original tool, small labelled set)", loc="left", fontsize=16)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.16)
    save(fig, "models.png")


if __name__ == "__main__":
    hero()
    pipeline()
    threshold()
    measured()
    models()
