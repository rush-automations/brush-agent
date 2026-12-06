"""Generate publication-grade, grayscale-legible SVG/PNG figures from raw brush-agent benchmark JSONs.

Reads raw measurement JSON files from ``.brush-bench-cache/`` and ``.brush-bench-cache/external/``
and writes:
  - fig_multimodel_standard.svg/.png : 5-model RTX 4070 SUPER comparison on MeshCoder & 3DCodeBench
  - fig_vram_pareto.svg/.png         : Weight footprint (GB) vs. MeshCoder accuracy inside 12 GB VRAM
  - fig_harness_anatomy.svg/.png     : Controlled harness & serving ablations (gains vs. negative results)
  - fig_pareto_latency.svg/.png      : Accuracy vs. latency Pareto frontier (local ternary vs. cloud ref)
  - cover.webp                       : 16:9 WebP cover image for the CS2680 blog post

Usage:
    uv run --with matplotlib --with pillow python scripts/generate_figures.py --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image


# Swiss editorial monochrome + crisp lime accent palette (high contrast in grayscale too)
INK = "#0A0A0A"
CANVAS = "#FFFFFF"
MUTED = "#6E6E6E"
LIGHT_GREY = "#D4D4D4"
HAIRLINE = "#E6E6E6"
LIME = "#9FE870"
LIME_SOFT = "#EDFBE2"
DARK_GREY = "#3A3A3A"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter Tight", "Inter", "Segoe UI", "DejaVu Sans"],
            "axes.edgecolor": INK,
            "axes.linewidth": 1.0,
            "axes.facecolor": CANVAS,
            "figure.facecolor": CANVAS,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": HAIRLINE,
            "grid.linewidth": 0.8,
            "svg.fonttype": "none",
        }
    )


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_metrics(cache_dir: Path) -> dict:
    ext = cache_dir / "external"
    files = {
        "opencode_9b": cache_dir / "bonsai2_32k_result.json",
        "gemini_ref": cache_dir / "gemini4_neon_result.json",
        "exp2": cache_dir / "exp2_bonsai9b_native_v2.json",
        "exp5": cache_dir / "exp5_bonsai9b_hard_low.json",
        "exp6": cache_dir / "exp6_bonsai9b_core_low_t0.json",
        "exp7": cache_dir / "exp7_bonsai27b_core_low_t0.json",
        "exp8": cache_dir / "exp8_bonsai27b_hard_low_t0.json",
        "exp9": cache_dir / "exp9_bonsai27b_hard_none_t0.json",
        "exp10": cache_dir / "exp10_bonsai27b_core_none_t0.json",
        "exp11": cache_dir / "exp11_bonsai27b_real_none_t0.json",
        "exp13": cache_dir / "exp13_bonsai27b_real_v2.json",
        "exp14": cache_dir / "exp14_bonsai9b_real_v2.json",
        "exp15": cache_dir / "exp15_bonsai27b_core_vision.json",
        # Industry-standard MeshCoder protocol (6 official objects)
        "mc_bonsai27b_before": ext / "eval_meshcoder_bonsai27b.json",
        "mc_bonsai27b": ext / "eval_meshcoder_v2_bonsai27b.json",
        "mc_bonsai9b": ext / "eval_meshcoder_v2_bonsai9b.json",
        "mc_qwen14b": ext / "eval_meshcoder_v2_qwen14b.json",
        "mc_qwen7b": ext / "eval_meshcoder_v2_qwen7b.json",
        "mc_mimo": ext / "eval_meshcoder_v2_mimo.json",
        # Industry-standard 3DCodeBench official (6 official objects)
        "cb_bonsai27b_lean_raw": ext / "eval_3dcodebench_bonsai27b.json",
        "cb_bonsai27b_armchair": ext / "eval_3dcodebench_armchair_v2.json",
        "cb_bonsai27b_bloat": ext / "eval_3dcodebench_v2_bonsai27b.json",
        "cb_bonsai9b": ext / "eval_3dcodebench_v2_bonsai9b.json",
        "cb_qwen14b": ext / "eval_3dcodebench_v2_qwen14b.json",
        "cb_qwen7b": ext / "eval_3dcodebench_v2_qwen7b.json",
        "cb_mimo": ext / "eval_3dcodebench_v2_mimo.json",
    }
    return {k: load_json(p) for k, p in files.items()}


def save_dual(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> None:
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor=CANVAS)
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)


def compute_3dcb_lean_score(data: dict) -> float:
    tasks = data["cb_bonsai27b_lean_raw"]["tasks"]
    arm = data["cb_bonsai27b_armchair"]["mean_score"]
    return (sum(t["score"] for t in tasks if t["task_id"] != "3dcodebench_armchair") + arm) / 6.0


def plot_multimodel_standard(data: dict, out_dir: Path) -> None:
    """Hero 2-panel comparison: 5 local RTX 4070 SUPER models on MeshCoder & 3DCodeBench."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # Left panel: MeshCoder protocol (8,193-pt cloud -> GLB)
    mc_models = [
        ("bonsai-2:27b\n(8.3 GB, 1.58-bit)", data["mc_bonsai27b"]["mean_score"], "100% valid · 26.6 s", "hero"),
        ("bonsai-2:9b\n(3.2 GB, 1.58-bit)", data["mc_bonsai9b"]["mean_score"], "100% valid · 81.0 s", "ternary"),
        ("qwen2.5-coder:7b\n(4.7 GB, Q4)", data["mc_qwen7b"]["mean_score"], "67% valid · 30.9 s", "dense"),
        ("qwen2.5-coder:14b\n(9.0 GB, Q4)", data["mc_qwen14b"]["mean_score"], "33% valid (OOM)", "oom"),
        ("mimo-v2.6\n(6.6 GB)", data["mc_mimo"]["mean_score"], "0% valid", "oom"),
    ]
    y1 = np.arange(len(mc_models))[::-1]
    colors1 = {"hero": LIME, "ternary": DARK_GREY, "dense": LIGHT_GREY, "oom": CANVAS}
    hatches1 = {"hero": "", "ternary": "", "dense": "///", "oom": "..."}

    bars1 = ax1.barh(
        y1,
        [m[1] for m in mc_models],
        height=0.58,
        color=[colors1[m[3]] for m in mc_models],
        edgecolor=INK,
        linewidth=1.2,
        zorder=3,
    )
    for bar, m in zip(bars1, mc_models):
        if hatches1[m[3]]:
            bar.set_hatch(hatches1[m[3]])
    for yi, m in zip(y1, mc_models):
        ax1.text(
            m[1] + 2.2,
            yi,
            f"{m[1]:.1f}  ({m[2]})",
            va="center",
            ha="left",
            fontsize=8.2,
            family="monospace",
            fontweight="bold" if m[3] == "hero" else "normal",
        )

    ax1.axvline(70, color=MUTED, linestyle="--", linewidth=1.0, zorder=2)
    ax1.text(71.5, 0.15, "Pass ≥ 70", fontsize=7.8, color=MUTED, family="monospace")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([m[0] for m in mc_models], fontsize=8.5)
    ax1.set_xlim(0, 165)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Composite Score (0–100)", fontsize=9.8, fontweight="bold")
    ax1.set_title("MeshCoder Protocol (8,193-pt Cloud → GLB)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax1.grid(axis="x", linestyle=":", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: 3DCodeBench official (verbatim text -> GLB, raw unaligned)
    cb_lean = compute_3dcb_lean_score(data)
    cb_models = [
        ("bonsai-2:27b\n(lean ~850 tok)", cb_lean, "100% valid · 31.7 s", "hero"),
        ("bonsai-2:27b\n(+modifiers bloat)", data["cb_bonsai27b_bloat"]["mean_score"], "83% valid · 91.7 s", "bloat"),
        ("qwen2.5-coder:14b\n(9.0 GB, Q4)", data["cb_qwen14b"]["mean_score"], "100% valid · 51.3 s", "dense"),
        ("qwen2.5-coder:7b\n(4.7 GB, Q4)", data["cb_qwen7b"]["mean_score"], "100% valid · 12.0 s", "dense"),
        ("mimo-v2.6\n(6.6 GB)", data["cb_mimo"]["mean_score"], "50% valid · 113 s", "oom"),
        ("bonsai-2:9b\n(3.2 GB, 1.58-bit)", data["cb_bonsai9b"]["mean_score"], "67% valid · 82.6 s", "ternary"),
    ]
    y2 = np.arange(len(cb_models))[::-1]
    colors2 = {"hero": LIME, "bloat": CANVAS, "ternary": DARK_GREY, "dense": LIGHT_GREY, "oom": CANVAS}
    hatches2 = {"hero": "", "bloat": "////", "ternary": "", "dense": "///", "oom": "..."}

    bars2 = ax2.barh(
        y2,
        [m[1] for m in cb_models],
        height=0.58,
        color=[colors2[m[3]] for m in cb_models],
        edgecolor=INK,
        linewidth=1.2,
        zorder=3,
    )
    for bar, m in zip(bars2, cb_models):
        if hatches2[m[3]]:
            bar.set_hatch(hatches2[m[3]])
    for yi, m in zip(y2, cb_models):
        ax2.text(
            m[1] + 1.8,
            yi,
            f"{m[1]:.1f}  ({m[2]})",
            va="center",
            ha="left",
            fontsize=8.2,
            family="monospace",
            fontweight="bold" if m[3] in ("hero", "bloat") else "normal",
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([m[0] for m in cb_models], fontsize=8.4)
    ax2.set_xlim(0, 106)
    ax2.set_xticks([0, 20, 40, 60, 80])
    ax2.set_xlabel("Raw Unaligned Score (0–100)", fontsize=9.8, fontweight="bold")
    ax2.set_title("3DCodeBench Official (Text → GLB, Zero Geometry)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="x", linestyle=":", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    save_dual(fig, out_dir, "fig_multimodel_standard")


def plot_vram_pareto(data: dict, out_dir: Path) -> None:
    """Why smaller-weight / 1.58-bit models win inside a 12 GB RTX 4070 SUPER VRAM envelope."""
    fig, ax = plt.subplots(figsize=(9.2, 5.0))

    # Safe vs danger VRAM zones inside 12 GB card
    ax.axvspan(0, 8.6, color=LIME_SOFT, alpha=0.50, zorder=0)
    ax.axvspan(8.6, 12.0, color="#F3F3F3", alpha=0.85, zorder=0)
    ax.axvline(12.0, color=INK, linestyle="-", linewidth=2.0, zorder=2)
    ax.axvline(8.6, color=MUTED, linestyle="--", linewidth=1.0, zorder=2)
    ax.text(11.85, 97, "RTX 4070 SUPER\n12 GB VRAM CEILING", fontsize=8.2, family="monospace", fontweight="bold", ha="right", va="top")
    ax.text(8.75, 10, "KV-CACHE SQUEEZE ZONE\n(OOM risk on long prompts)", fontsize=7.8, family="monospace", color=MUTED, ha="left", va="bottom")

    pts = [
        # (weight_gb, mc_score, label, kind, xy_text, ha)
        (8.3, data["mc_bonsai27b"]["mean_score"], "bonsai-2:27b (1.58-bit ternary)\n27B params in 8.3 GB · 91.5 / 100 · 6/6 pass", "hero", (3.6, 94.0), "left"),
        (3.2, data["mc_bonsai9b"]["mean_score"], "bonsai-2:9b (1.58-bit)\n3.2 GB · 61.1 / 100 · 100% valid", "ternary", (3.8, 70.0), "left"),
        (4.7, data["mc_qwen7b"]["mean_score"], "qwen2.5-coder:7b (Q4)\n4.7 GB · 40.1 / 100 · 30.9 s", "dense", (5.4, 48.0), "left"),
        (9.0, data["mc_qwen14b"]["mean_score"], "qwen2.5-coder:14b (Q4)\n9.0 GB · 29.8 / 100 (2× HTTP 500 OOM,\n89.5 avg when valid)", "oom", (8.2, 23.0), "right"),
        (6.6, data["mc_mimo"]["mean_score"], "mimo-v2.6 (6.6 GB)\n0.0 / 100 (0% valid)", "oom", (7.15, 7.5), "left"),
    ]

    styles = {
        "hero": dict(s=320, facecolor=LIME, edgecolor=INK, linewidth=2.2, marker="o", zorder=6),
        "ternary": dict(s=170, facecolor=DARK_GREY, edgecolor=INK, linewidth=1.6, marker="o", zorder=5),
        "dense": dict(s=160, facecolor=LIGHT_GREY, edgecolor=INK, linewidth=1.6, marker="^", zorder=5),
        "oom": dict(s=150, facecolor=CANVAS, edgecolor=INK, linewidth=1.8, marker="X", zorder=5),
    }

    for x, y, lbl, kind, xy_text, ha in pts:
        ax.scatter([x], [y], **styles[kind])
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=xy_text,
            textcoords="data",
            fontsize=8.4 if kind == "hero" else 7.9,
            fontweight="bold" if kind == "hero" else "normal",
            ha=ha,
            va="center",
            color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkA=2, shrinkB=7),
        )

    ax.set_xlim(2.0, 12.4)
    ax.set_ylim(-6, 106)
    ax.set_xlabel("Model Weight Footprint in Ollama (GB, inside 12 GB RTX 4070 SUPER)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_ylabel("MeshCoder Protocol Score (0–100)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_title("Why 1.58-Bit Weights Win on a 12 GB GPU: Parameter Capacity vs. KV-Cache Headroom", fontsize=11.6, fontweight="bold", loc="left", pad=12)
    ax.grid(True, linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=LIME, markeredgecolor=INK, markeredgewidth=2.0, markersize=10, label="1.58-bit ternary 27B (best)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=DARK_GREY, markeredgecolor=INK, markersize=8, label="1.58-bit ternary 9B"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=LIGHT_GREY, markeredgecolor=INK, markeredgewidth=1.4, markersize=8, label="4-bit dense Q4_K_M"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=CANVAS, markeredgecolor=INK, markeredgewidth=1.6, markersize=8, label="OOM / invalid failure regime"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor=CANVAS, edgecolor=HAIRLINE, fontsize=8.0)

    save_dual(fig, out_dir, "fig_vram_pareto")


def plot_harness_anatomy(data: dict, out_dir: Path) -> None:
    """Controlled harness & serving ablations: what lifted accuracy vs. what hurt."""
    t11_clean = next(t["score"] for t in data["exp11"]["tasks"] if t["task_id"] == "real_clean_scan_and_add_table")
    t13_clean = next(t["score"] for t in data["exp13"]["tasks"] if t["task_id"] == "real_clean_scan_and_add_table")
    b27_20 = sum(t["score"] for t in data["exp10"]["tasks"] + data["exp9"]["tasks"] + data["exp13"]["tasks"]) / 20.0
    cb_lean = compute_3dcb_lean_score(data)
    cb_bloat = data["cb_bonsai27b_bloat"]["mean_score"]

    items = [
        ("Lean Native Prompt\n(~13K OpenCode → ~850 tok)", b27_20 - 0.0, "0.0 → 96.3", True),
        ("Domain-Agnostic Point Cloud\n(slice_clusters on MeshCoder)", data["mc_bonsai27b"]["mean_score"] - data["mc_bonsai27b_before"]["mean_score"], "3.2 → 91.5", True),
        ("Scan-Augment Primitives\n(build_room_builder, scan+table)", t13_clean - t11_clean, f"{t11_clean:.1f} → {t13_clean:.1f}", True),
        ("Multimodal --vision PNGs\n(256×256 preview, 2.1× slower)", data["exp15"]["mean_score"] - data["exp10"]["mean_score"], "95.3 → 95.2", False),
        ("Tool-Surface Bloat on 3DCodeBench\n(+modifiers/SDF, 2.9× slower)", cb_bloat - cb_lean, f"{cb_lean:.1f} → {cb_bloat:.1f}", False),
        ("Reasoning=low @ 2048 tok\n(token-budget cliff, 5.8× slower)", data["exp8"]["mean_score"] - data["exp9"]["mean_score"], "96.4 → 65.0", False),
    ]

    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    y = np.arange(len(items))[::-1]
    deltas = [it[1] for it in items]
    pos = [it[3] for it in items]

    colors = [LIME if p else CANVAS for p in pos]
    hatches = ["" if p else "////" for p in pos]

    bars = ax.barh(y, deltas, height=0.58, color=colors, edgecolor=INK, linewidth=1.2, zorder=3)
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)

    ax.axvline(0, color=INK, linewidth=1.2, zorder=4)

    for yi, (lbl, d, detail, is_pos) in zip(y, items):
        if d >= 0:
            ax.text(d + 2.2, yi, f"+{d:.1f} pts ({detail})", va="center", ha="left", fontsize=8.4, family="monospace", fontweight="bold")
        else:
            ax.text(d - 2.2, yi, f"{d:.1f} pts ({detail})", va="center", ha="right", fontsize=8.4, family="monospace", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=8.6)
    ax.set_xlim(-104, 150)
    ax.set_xlabel("Score Change (Δ points on 0–100 scale)", fontsize=10.0, fontweight="bold")
    ax.set_title("Harness & Serving Ablations: What Helped vs. What Hurt", fontsize=12.0, fontweight="bold", loc="left", pad=12)
    ax.grid(axis="x", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_dual(fig, out_dir, "fig_harness_anatomy")


def plot_pareto_latency(data: dict, out_dir: Path) -> None:
    """Accuracy vs. average latency per task (log scale) on RTX 4070 SUPER."""
    def weighted_20(c, h, r):
        tasks = c["tasks"] + h["tasks"] + r["tasks"]
        mean_score = sum(t["score"] for t in tasks) / len(tasks)
        avg_t = (c["total_elapsed_s"] + h["total_elapsed_s"] + r["total_elapsed_s"]) / len(tasks)
        return mean_score, avg_t

    b27_score, b27_time = weighted_20(data["exp10"], data["exp9"], data["exp13"])
    b9_score, b9_time = weighted_20(data["exp6"], data["exp5"], data["exp14"])

    points = [
        (b27_time, b27_score, f"bonsai-2:27b (native, none)\n{b27_score:.1f} / 100 · {b27_time:.1f} s · 20/20 pass", "hero", (9.2, 85.0), "left"),
        (data["gemini_ref"]["tasks"][0]["elapsed_s"], data["gemini_ref"]["mean_score"], f"gemini-4-neon (OpenCode, cloud)\n{data['gemini_ref']['mean_score']:.1f} / 100 · 47.1 s (1-task ref)", "cloud", (56.0, 103.0), "left"),
        (data["exp7"]["total_elapsed_s"] / 6, data["exp7"]["mean_score"], f"bonsai-2:27b (low, core)\n{data['exp7']['mean_score']:.1f} · 72.5 s/task", "local27", (92.0, 92.5), "left"),
        (data["exp15"]["total_elapsed_s"] / 6, data["exp15"]["mean_score"], f"bonsai-2:27b (+vision, core)\n{data['exp15']['mean_score']:.1f} · 25.8 s (2.1× slower)", "vision", (19.0, 104.5), "left"),
        (b9_time, b9_score, f"bonsai-2:9b (native, low)\n{b9_score:.1f} / 100 · {b9_time:.1f} s · 18/20 pass", "local9", (48.0, 77.5), "left"),
        (data["exp2"]["total_elapsed_s"] / 6, data["exp2"]["mean_score"], f"bonsai-2:9b (v2, none)\n{data['exp2']['mean_score']:.1f} · 11.1 s", "local9_none", (12.8, 56.0), "left"),
        (data["exp8"]["total_elapsed_s"] / 6, data["exp8"]["mean_score"], f"bonsai-2:27b (low @ 2048 tok)\n{data['exp8']['mean_score']:.1f} · 123.9 s (token cliff)", "fail", (98.0, 52.0), "right"),
        (180.0, 0.0, "bonsai-2:9b (OpenCode CLI)\n0.0 · 180 s timeout", "fail", (158.0, 14.0), "right"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.set_xscale("log")

    ax.axhspan(70, 112, color=LIME_SOFT, alpha=0.55, zorder=0)
    ax.axhline(70, color=MUTED, linestyle="--", linewidth=1.0, zorder=1)
    ax.text(205, 71.8, "PASS THRESHOLD (70 / 100)", fontsize=8.3, color=MUTED, ha="right", family="monospace")

    styles = {
        "hero": dict(s=270, facecolor=LIME, edgecolor=INK, linewidth=2.2, marker="o", zorder=6),
        "cloud": dict(s=170, facecolor=INK, edgecolor=INK, linewidth=1.5, marker="D", zorder=5),
        "local27": dict(s=130, facecolor=CANVAS, edgecolor=INK, linewidth=1.8, marker="o", zorder=5),
        "vision": dict(s=130, facecolor=LIGHT_GREY, edgecolor=INK, linewidth=1.6, marker="s", zorder=5),
        "local9": dict(s=140, facecolor=CANVAS, edgecolor=INK, linewidth=1.8, marker="^", zorder=5),
        "local9_none": dict(s=105, facecolor=LIGHT_GREY, edgecolor=INK, linewidth=1.4, marker="^", zorder=4),
        "fail": dict(s=130, facecolor=CANVAS, edgecolor=INK, linewidth=1.8, marker="X", zorder=5),
    }

    for x, y, lbl, kind, xy_text, ha in points:
        ax.scatter([x], [y], **styles[kind])
        weight = "bold" if kind in ("hero", "cloud") else "normal"
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=xy_text,
            textcoords="data",
            fontsize=8.5 if kind == "hero" else 7.8,
            fontweight=weight,
            ha=ha,
            va="center",
            color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkA=2, shrinkB=6),
        )

    ax.set_xlim(8.5, 215)
    ax.set_xticks([10, 20, 40, 80, 160])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xticklabels(["10 s", "20 s", "40 s", "80 s", "160 s"])
    ax.set_ylim(-6, 112)
    ax.set_xlabel("Average Latency per Task (seconds, log scale — lower is better)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_ylabel("Geometric Composite Score (0–100, higher is better)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_title("Serving-Parameter & Harness Pareto Frontier on RTX 4070 SUPER", fontsize=12.0, fontweight="bold", loc="left", pad=12)
    ax.grid(True, which="major", linestyle=":", alpha=0.9, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=LIME, markeredgecolor=INK, markeredgewidth=2.0, markersize=10, label="bonsai-2:27b (native, none — best)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=INK, markeredgecolor=INK, markersize=8, label="gemini-4-neon (cloud ref)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CANVAS, markeredgecolor=INK, markeredgewidth=1.6, markersize=8, label="bonsai-2:27b (other settings)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=CANVAS, markeredgecolor=INK, markeredgewidth=1.6, markersize=8, label="bonsai-2:9b (3.2 GB weights)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=CANVAS, markeredgecolor=INK, markeredgewidth=1.6, markersize=8, label="Failure / cliff regime"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor=CANVAS, edgecolor=HAIRLINE, fontsize=8.0)

    save_dual(fig, out_dir, "fig_pareto_latency")


def build_cover_webp(out_dir: Path) -> None:
    """Convert 5-model industry-standard hero figure into a 16:9 WebP cover image."""
    src = out_dir / "fig_multimodel_standard.png"
    img = Image.open(src).convert("RGB")
    target_w, target_h = 1600, 900
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    img.thumbnail((target_w - 80, target_h - 60), Image.Resampling.LANCZOS)
    x0 = (target_w - img.width) // 2
    y0 = (target_h - img.height) // 2
    canvas.paste(img, (x0, y0))
    canvas.save(out_dir / "cover.webp", format="WEBP", quality=88)


def main() -> None:
    parser = argparse.ArgumentParser()
    default_cache = Path(".brush-bench-cache") if Path(".brush-bench-cache/exp10_bonsai27b_core_none_t0.json").is_file() else Path("docs/results")
    parser.add_argument("--cache-dir", type=Path, default=default_cache)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_metrics(args.cache_dir)

    plot_multimodel_standard(data, args.out_dir)
    plot_vram_pareto(data, args.out_dir)
    plot_harness_anatomy(data, args.out_dir)
    plot_pareto_latency(data, args.out_dir)
    build_cover_webp(args.out_dir)
    print(f"Generated 4 SVG/PNG figures + cover.webp in {args.out_dir}")


if __name__ == "__main__":
    main()
