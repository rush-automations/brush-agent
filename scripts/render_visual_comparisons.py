"""Render studio-lit 3/4 isometric comparison sheets of actual benchmark GLB outputs.

Produces two publication-grade visual comparison grids (PNG for PowerPoint + WebP for blog):
  1. fig_visual_meshcoder.{png,webp}   : MeshCoder Protocol (GT | Input Cloud | 4 local models)
  2. fig_visual_3dcodebench.{png,webp} : 3DCodeBench Official (GT | 5 local models, text -> GLB)

Uses a fast pure-NumPy + PIL supersampled painter's-algorithm triangle rasterizer with
directional Lambertian shading and locked camera/scale per object row so geometric scale,
orientation, and proportions are directly comparable across models.

Usage:
    uv run --with matplotlib --with pillow python scripts/render_visual_comparisons.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from brush_agent.glb import linear_to_srgb_u8, read_glb


REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE = REPO_ROOT / ".brush-bench-cache"
EXT = CACHE / "external"
OUTS = CACHE / "outputs"
FIG_DIR = REPO_ROOT / "docs" / "figures"

INK = "#0A0A0A"
MUTED = "#6E6E6E"
HAIRLINE = "#E0E0E0"
LIME = "#9FE870"
LIME_SOFT = "#EDFBE2"
BG_PANEL = (247, 247, 247)


def _camera_basis(azim_deg: float = 38.0, elev_deg: float = 24.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Camera looks from direction `view` toward origin (Z-up)
    view = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, view)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(view, right)
    up /= np.linalg.norm(up) + 1e-12
    return right, up, view


def render_mesh_iso(
    glb_path: Path,
    *,
    center: np.ndarray,
    span: float,
    img_size: int = 360,
    azim_deg: float = 38.0,
    elev_deg: float = 24.0,
    point_cloud: bool = False,
) -> Image.Image:
    """Render a GLB mesh (or unstructured point cloud) into a clean studio-lit RGB PIL image."""
    ss = 2  # 2x supersampling for crisp edges
    W = img_size * ss
    mesh = read_glb(glb_path, to_z_up=True)
    verts = mesh.vertices
    faces = mesh.faces
    cols_lin = np.clip(mesh.colors, 0.0, 1.0)

    img = Image.new("RGB", (W, W), BG_PANEL)
    if len(verts) == 0:
        return img.resize((img_size, img_size), Image.Resampling.LANCZOS)

    right, up, view = _camera_basis(azim_deg, elev_deg)
    p = verts - center[None, :]
    u = p @ right
    v = p @ up
    depth = p @ view  # larger = closer to camera

    scale = (W * 0.78) / max(span, 1e-3)
    px = (u * scale + W * 0.5).astype(np.float64)
    py = (W * 0.52 - v * scale).astype(np.float64)

    draw = ImageDraw.Draw(img)

    # Subtle ground reference ellipse/crosshair at z_min
    z_floor = float(verts[:, 2].min() - center[2])
    floor_r = span * 0.38
    ang = np.linspace(0, 2 * math.pi, 48)
    ring = np.stack([floor_r * np.cos(ang), floor_r * np.sin(ang), np.full_like(ang, z_floor)], axis=1)
    ru = ring @ right * scale + W * 0.5
    rv = W * 0.52 - ring @ up * scale
    ring_pts = [(float(x), float(y)) for x, y in zip(ru, rv)]
    draw.line(ring_pts, fill=(222, 222, 222), width=2)

    if point_cloud or len(faces) == 0:
        # Sort back-to-front and draw crisp dark-slate/vertex-colored dots
        order = np.argsort(depth)
        cols_srgb = linear_to_srgb_u8(cols_lin)
        # If point cloud is almost white/grey, tint slightly darker for contrast on studio bg
        med_lum = float(np.median(cols_srgb))
        rad = max(2, ss)
        for idx in order[:: max(1, len(order) // 4500)]:
            x0, y0 = float(px[idx]), float(py[idx])
            c = cols_srgb[idx]
            if med_lum > 205:
                c = np.clip(c * 0.42, 30, 120).astype(np.uint8)
            rgb = (int(c[0]), int(c[1]), int(c[2]))
            draw.ellipse((x0 - rad, y0 - rad, x0 + rad, y0 + rad), fill=rgb)
        return img.resize((img_size, img_size), Image.Resampling.LANCZOS)

    # Subsample huge GT meshes mildly only if > 40k faces so rendering stays snappy
    if len(faces) > 40_000:
        step = max(1, len(faces) // 30_000)
        faces = faces[::step]

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    valid_f = n_len[:, 0] > 1e-10
    faces = faces[valid_f]
    normals = normals[valid_f] / n_len[valid_f]

    # Two-sided directional key + fill + rim lighting for clear 3D form even in grayscale
    light_key = right * 0.45 + up * 0.65 + view * 0.60
    light_key /= np.linalg.norm(light_key)
    light_fill = -right * 0.55 + up * 0.35 + view * 0.40
    light_fill /= np.linalg.norm(light_fill)

    nd_key = np.abs(normals @ light_key)
    nd_fill = np.abs(normals @ light_fill)
    shade = np.clip(0.28 + 0.58 * nd_key + 0.18 * nd_fill, 0.22, 1.08)

    # Face colors (average linear RGB of 3 vertices, convert to sRGB)
    f_lin = (cols_lin[faces[:, 0]] + cols_lin[faces[:, 1]] + cols_lin[faces[:, 2]]) / 3.0
    f_srgb = linear_to_srgb_u8(f_lin).astype(np.float64)
    # Give pure-white untextured GT meshes a warm clay neutral tone so shading reads clearly
    if float(np.median(f_srgb)) > 235 and float(np.std(f_srgb)) < 12:
        f_srgb = np.full_like(f_srgb, [208.0, 206.0, 200.0])
    f_shaded = np.clip(f_srgb * shade[:, None], 0, 255).astype(np.uint8)

    # Painter's sort back-to-front by triangle centroid depth
    f_depth = (depth[faces[:, 0]] + depth[faces[:, 1]] + depth[faces[:, 2]]) / 3.0
    order = np.argsort(f_depth)

    p0x, p0y = px[faces[:, 0]], py[faces[:, 0]]
    p1x, p1y = px[faces[:, 1]], py[faces[:, 1]]
    p2x, p2y = px[faces[:, 2]], py[faces[:, 2]]

    outline_ok = len(faces) < 1200  # crisp subtle edges on low-poly CAD meshes
    for i in order:
        poly = [(float(p0x[i]), float(p0y[i])), (float(p1x[i]), float(p1y[i])), (float(p2x[i]), float(p2y[i]))]
        c = f_shaded[i]
        fill_rgb = (int(c[0]), int(c[1]), int(c[2]))
        if outline_ok:
            edge_rgb = (max(0, fill_rgb[0] - 28), max(0, fill_rgb[1] - 28), max(0, fill_rgb[2] - 28))
            draw.polygon(poly, fill=fill_rgb, outline=edge_rgb)
        else:
            draw.polygon(poly, fill=fill_rgb)

    return img.resize((img_size, img_size), Image.Resampling.LANCZOS)


def render_failure_tile(reason: str, img_size: int = 360) -> Image.Image:
    img = Image.new("RGB", (img_size, img_size), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    # Subtle diagonal cross-hatch border
    for step in range(-img_size, img_size * 2, 22):
        draw.line([(step, 0), (step + img_size, img_size)], fill=(235, 235, 235), width=2)
    draw.rectangle([28, img_size // 2 - 44, img_size - 28, img_size // 2 + 44], fill=(255, 255, 255), outline=(30, 30, 30), width=2)
    return img


def load_task_scores(json_path: Path) -> dict[str, dict]:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    return {t["task_id"]: t for t in d.get("tasks", [])}


def build_meshcoder_grid() -> None:
    """3-row x 6-col visual comparison for MeshCoder Protocol."""
    rows = [
        ("DeskLamp", "meshcoder_desklamp", 38.0, 22.0),
        ("LargeShelf", "meshcoder_largeshelf", 32.0, 18.0),
        ("Sofa", "meshcoder_sofa", 42.0, 24.0),
    ]
    scores = {
        "b27": load_task_scores(EXT / "eval_meshcoder_v2_bonsai27b.json"),
        "q14": load_task_scores(EXT / "eval_meshcoder_v2_qwen14b.json"),
        "b9": load_task_scores(EXT / "eval_meshcoder_v2_bonsai9b.json"),
        "q7": load_task_scores(EXT / "eval_meshcoder_v2_qwen7b.json"),
        "mimo": load_task_scores(EXT / "eval_meshcoder_v2_mimo.json"),
    }
    cols = [
        ("Ground Truth", "gt", None),
        ("Input Cloud (8,193 pts)", "pc", None),
        ("bonsai-2:27b (8.3 GB)", "ollama_bonsai-2_27b", "b27"),
        ("qwen2.5-coder:14b (9.0 GB)", "ollama_qwen2.5-coder_14b", "q14"),
        ("bonsai-2:9b (3.2 GB)", "ollama_bonsai-2-32k", "b9"),
        ("qwen2.5-coder:7b (4.7 GB)", "ollama_qwen2.5-coder_7b", "q7"),
        ("mimo-v2.6 (6.6 GB)", "ollama_mimo-v2.6_latest", "mimo"),
    ]

    fig, axes = plt.subplots(len(rows), len(cols), figsize=(14.4, 7.6), facecolor="#FFFFFF")
    plt.rcParams["font.sans-serif"] = ["Inter Tight", "Inter", "Segoe UI", "DejaVu Sans"]

    for r_idx, (obj_name, task_id, az, el) in enumerate(rows):
        gt_path = EXT / obj_name / f"{obj_name}_gt_clean.glb"
        pc_path = EXT / obj_name / f"{obj_name}_pointcloud.glb"
        gt_mesh = read_glb(gt_path, to_z_up=True)
        lo, hi = gt_mesh.vertices.min(axis=0), gt_mesh.vertices.max(axis=0)
        center = 0.5 * (lo + hi)
        span = float(np.max(hi - lo)) * 1.18

        for c_idx, (col_title, src_key, score_key) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])

            is_best = False
            sub_label = ""
            if src_key == "gt":
                tile = render_mesh_iso(gt_path, center=center, span=span, azim_deg=az, elev_deg=el)
                sub_label = f"{len(gt_mesh.faces):,} tris"
            elif src_key == "pc":
                tile = render_mesh_iso(pc_path, center=center, span=span, azim_deg=az, elev_deg=el, point_cloud=True)
                sub_label = "8,193 pts"
            else:
                t_info = scores[score_key][task_id]
                pred_path = OUTS / src_key / f"{task_id}.glb"
                if t_info["valid"] and pred_path.is_file():
                    tile = render_mesh_iso(pred_path, center=center, span=span, azim_deg=az, elev_deg=el)
                    ch = t_info["chamfer_m"]
                    sub_label = f"{t_info['score']:.1f} / 100 · {ch:.3f} m"
                    if t_info["score"] >= 85.0:
                        is_best = True
                else:
                    err = str(t_info.get("error") or "No valid GLB")
                    if "500" in err:
                        short_err = "OOM (HTTP 500)"
                    elif "sdf_sphere" in err:
                        short_err = "sdf_sphere() crash"
                    elif "rounded_box" in err:
                        short_err = "rounded_box() crash"
                    elif "without writing" in err:
                        short_err = f"No valid GLB ({t_info['elapsed_s']:.0f}s)"
                    else:
                        short_err = "Invalid / timeout"
                    tile = render_failure_tile(short_err)
                    sub_label = f"0.0 · {short_err}"
                    ax.text(0.5, 0.5, short_err, transform=ax.transAxes, ha="center", va="center", fontsize=7.6, fontweight="bold", family="monospace", color=INK)

            ax.imshow(tile)
            for spine in ax.spines.values():
                spine.set_edgecolor(INK if is_best else HAIRLINE)
                spine.set_linewidth(2.2 if is_best else 0.9)

            if r_idx == 0:
                ax.set_title(col_title, fontsize=9.0, fontweight="bold", pad=8, color=INK)
            if c_idx == 0:
                ax.set_ylabel(obj_name, fontsize=10.5, fontweight="bold", labelpad=8, color=INK)

            badge_bg = LIME if is_best else ("#FFFFFF" if "0.0" not in sub_label else "#F0F0F0")
            ax.set_xlabel(sub_label, fontsize=8.0, family="monospace", fontweight="bold" if is_best else "normal", labelpad=4, color=INK, bbox=dict(boxstyle="square,pad=0.22", facecolor=badge_bg, edgecolor=INK if is_best else HAIRLINE, linewidth=0.9))

    fig.suptitle("MeshCoder Protocol: Actual Rendered GLB Reconstructions vs. Ground Truth (RTX 4070 SUPER)", fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=0.985)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.05, hspace=0.28, wspace=0.08)
    png_out = FIG_DIR / "fig_visual_meshcoder.png"
    fig.savefig(png_out, dpi=260, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    Image.open(png_out).convert("RGB").save(FIG_DIR / "fig_visual_meshcoder.webp", format="WEBP", quality=88)


def build_3dcodebench_grid() -> None:
    """3-row x 6-col visual comparison for 3DCodeBench Official (verbatim text -> GLB)."""
    rows = [
        ("CoffeeTable", "3dcodebench_coffeetable", 38.0, 24.0),
        ("SimpleDesk", "3dcodebench_simpledesk", 36.0, 22.0),
        ("LargeShelf", "3dcodebench_largeshelf", 32.0, 18.0),
    ]
    scores = {
        "b27": load_task_scores(EXT / "eval_3dcodebench_v2_bonsai27b.json"),
        "q14": load_task_scores(EXT / "eval_3dcodebench_v2_qwen14b.json"),
        "q7": load_task_scores(EXT / "eval_3dcodebench_v2_qwen7b.json"),
        "b9": load_task_scores(EXT / "eval_3dcodebench_v2_bonsai9b.json"),
        "mimo": load_task_scores(EXT / "eval_3dcodebench_v2_mimo.json"),
    }
    cols = [
        ("Ground Truth (_geo.glb)", "gt", None),
        ("bonsai-2:27b (8.3 GB)", "ollama_bonsai-2_27b", "b27"),
        ("qwen2.5-coder:14b (9.0 GB)", "ollama_qwen2.5-coder_14b", "q14"),
        ("qwen2.5-coder:7b (4.7 GB)", "ollama_qwen2.5-coder_7b", "q7"),
        ("bonsai-2:9b (3.2 GB)", "ollama_bonsai-2-32k", "b9"),
        ("mimo-v2.6 (6.6 GB)", "ollama_mimo-v2.6_latest", "mimo"),
    ]

    fig, axes = plt.subplots(len(rows), len(cols), figsize=(12.6, 7.6), facecolor="#FFFFFF")
    plt.rcParams["font.sans-serif"] = ["Inter Tight", "Inter", "Segoe UI", "DejaVu Sans"]

    for r_idx, (obj_name, task_id, az, el) in enumerate(rows):
        gt_path = EXT / obj_name / f"{obj_name}_gt_clean.glb"
        gt_mesh = read_glb(gt_path, to_z_up=True)
        lo, hi = gt_mesh.vertices.min(axis=0), gt_mesh.vertices.max(axis=0)
        gt_center = 0.5 * (lo + hi)
        gt_span = float(np.max(hi - lo)) * 1.18

        for c_idx, (col_title, src_key, score_key) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])

            is_top = False
            if src_key == "gt":
                tile = render_mesh_iso(gt_path, center=gt_center, span=gt_span, azim_deg=az, elev_deg=el)
                sub_label = f"{len(gt_mesh.faces):,} tris"
            else:
                t_info = scores[score_key][task_id]
                pred_path = OUTS / src_key / f"{task_id}.glb"
                if t_info["valid"] and pred_path.is_file():
                    # Frame predicted mesh cleanly around its own bounds if scale drifted slightly,
                    # while keeping GT-scale framing when close so proportion drift is visible!
                    pm = read_glb(pred_path, to_z_up=True)
                    plo, phi = pm.vertices.min(axis=0), pm.vertices.max(axis=0)
                    p_center = 0.5 * (plo + phi)
                    p_span = max(gt_span, float(np.max(phi - plo)) * 1.18)
                    tile = render_mesh_iso(pred_path, center=p_center, span=p_span, azim_deg=az, elev_deg=el)
                    sub_label = f"{t_info['score']:.1f} / 100 · {t_info['elapsed_s']:.0f} s"
                    if t_info["score"] >= 45.0:
                        is_top = True
                else:
                    tile = render_failure_tile("No valid GLB")
                    sub_label = "0.0 · no valid GLB"
                    ax.text(0.5, 0.5, "No valid GLB", transform=ax.transAxes, ha="center", va="center", fontsize=8.0, fontweight="bold", family="monospace", color=INK)

            ax.imshow(tile)
            for spine in ax.spines.values():
                spine.set_edgecolor(INK if is_top else HAIRLINE)
                spine.set_linewidth(2.0 if is_top else 0.9)

            if r_idx == 0:
                ax.set_title(col_title, fontsize=9.0, fontweight="bold", pad=8, color=INK)
            if c_idx == 0:
                ax.set_ylabel(obj_name, fontsize=10.5, fontweight="bold", labelpad=8, color=INK)

            badge_bg = LIME if is_top else ("#FFFFFF" if "0.0" not in sub_label else "#F0F0F0")
            ax.set_xlabel(sub_label, fontsize=8.0, family="monospace", fontweight="bold" if is_top else "normal", labelpad=4, color=INK, bbox=dict(boxstyle="square,pad=0.22", facecolor=badge_bg, edgecolor=INK if is_top else HAIRLINE, linewidth=0.9))

    fig.suptitle("3DCodeBench Official (Text → GLB, Zero Input Geometry): Rendered Outputs Across 5 Local Models", fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=0.985)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.05, hspace=0.28, wspace=0.08)
    png_out = FIG_DIR / "fig_visual_3dcodebench.png"
    fig.savefig(png_out, dpi=260, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    Image.open(png_out).convert("RGB").save(FIG_DIR / "fig_visual_3dcodebench.webp", format="WEBP", quality=88)


def build_harness_meshcoder_grid() -> None:
    """3-row x 7-col fixed-model (bonsai-2:27b) 5-harness comparison on MeshCoder."""
    sweep = EXT / "harness_sweep"
    rows = [
        ("DeskLamp", "meshcoder_desklamp", 38.0, 22.0),
        ("LargeShelf", "meshcoder_largeshelf", 32.0, 18.0),
        ("Sofa", "meshcoder_sofa", 42.0, 24.0),
    ]
    cols = [
        ("Ground Truth", "gt"),
        ("Input Cloud (8,193 pts)", "pc"),
        ("Bare Python (trimesh)", "meshcoder_bare_python"),
        ("MeshBuilder (no inspect)", "meshcoder_builder_only"),
        ("Lean Native (+inspect)", "meshcoder_lean_native"),
        ("Full + Modifiers", "meshcoder_full_modifiers"),
        ("Lean + Vision (PNG)", "meshcoder_lean_vision"),
    ]
    summaries = {
        k: load_task_scores(sweep / k / "summary.json")
        for _, k in cols
        if k not in ("gt", "pc")
    }

    fig, axes = plt.subplots(len(rows), len(cols), figsize=(14.4, 7.6), facecolor="#FFFFFF")
    plt.rcParams["font.sans-serif"] = ["Inter Tight", "Inter", "Segoe UI", "DejaVu Sans"]

    for r_idx, (obj_name, task_id, az, el) in enumerate(rows):
        gt_path = EXT / obj_name / f"{obj_name}_gt_clean.glb"
        pc_path = EXT / obj_name / f"{obj_name}_pointcloud.glb"
        gt_mesh = read_glb(gt_path, to_z_up=True)
        lo, hi = gt_mesh.vertices.min(axis=0), gt_mesh.vertices.max(axis=0)
        center = 0.5 * (lo + hi)
        span = float(np.max(hi - lo)) * 1.18

        for c_idx, (col_title, key) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])

            is_best = False
            if key == "gt":
                tile = render_mesh_iso(gt_path, center=center, span=span, azim_deg=az, elev_deg=el)
                sub_label = f"{len(gt_mesh.faces):,} tris"
            elif key == "pc":
                tile = render_mesh_iso(pc_path, center=center, span=span, azim_deg=az, elev_deg=el, point_cloud=True)
                sub_label = "8,193 pts"
            else:
                t_info = summaries[key][task_id]
                pred_path = sweep / key / f"{task_id}.glb"
                if t_info["valid"] and pred_path.is_file():
                    tile = render_mesh_iso(pred_path, center=center, span=span, azim_deg=az, elev_deg=el)
                    sub_label = f"{t_info['score']:.1f} / 100 · {t_info['elapsed_s']:.0f} s"
                    if t_info["score"] >= 85.0:
                        is_best = True
                else:
                    err = str(t_info.get("error") or "No valid GLB")
                    short_err = "PyPI dep fail" if "No solution" in err else ("No valid GLB" if "did not write" in err else "Runtime crash")
                    tile = render_failure_tile(short_err)
                    sub_label = f"0.0 · {short_err}"
                    ax.text(0.5, 0.5, short_err, transform=ax.transAxes, ha="center", va="center", fontsize=8.0, fontweight="bold", family="monospace", color=INK)

            ax.imshow(tile)
            for spine in ax.spines.values():
                spine.set_edgecolor(INK if is_best else HAIRLINE)
                spine.set_linewidth(2.2 if is_best else 0.9)

            if r_idx == 0:
                ax.set_title(col_title, fontsize=9.0, fontweight="bold", pad=8, color=INK)
            if c_idx == 0:
                ax.set_ylabel(obj_name, fontsize=10.5, fontweight="bold", labelpad=8, color=INK)

            badge_bg = LIME if is_best else ("#FFFFFF" if "0.0" not in sub_label else "#F0F0F0")
            ax.set_xlabel(sub_label, fontsize=8.0, family="monospace", fontweight="bold" if is_best else "normal", labelpad=4, color=INK, bbox=dict(boxstyle="square,pad=0.22", facecolor=badge_bg, edgecolor=INK if is_best else HAIRLINE, linewidth=0.9))

    fig.suptitle("Fixed Model (bonsai-2:27b) — Harness Ablation on MeshCoder (8,193-pt Cloud → GLB)", fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=0.985)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.05, hspace=0.28, wspace=0.08)
    png_out = FIG_DIR / "fig_harness_visual_meshcoder.png"
    fig.savefig(png_out, dpi=260, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    Image.open(png_out).convert("RGB").save(FIG_DIR / "fig_harness_visual_meshcoder.webp", format="WEBP", quality=88)


def build_harness_3dcodebench_grid() -> None:
    """3-row x 6-col fixed-model (bonsai-2:27b) 5-harness comparison on 3DCodeBench."""
    sweep = EXT / "harness_sweep"
    rows = [
        ("CoffeeTable", "3dcodebench_coffeetable", 38.0, 24.0),
        ("SimpleDesk", "3dcodebench_simpledesk", 36.0, 22.0),
        ("LargeShelf", "3dcodebench_largeshelf", 32.0, 18.0),
    ]
    cols = [
        ("Ground Truth (_geo.glb)", "gt"),
        ("Bare Python (trimesh)", "3dcodebench_bare_python"),
        ("MeshBuilder Only", "3dcodebench_builder_only"),
        ("Lean Native (+inspect)", "3dcodebench_lean_native"),
        ("Full + Modifiers", "3dcodebench_full_modifiers"),
        ("Lean + Vision (PNG)", "3dcodebench_lean_vision"),
    ]
    summaries = {
        k: load_task_scores(sweep / k / "summary.json")
        for _, k in cols
        if k != "gt"
    }

    fig, axes = plt.subplots(len(rows), len(cols), figsize=(13.0, 7.6), facecolor="#FFFFFF")
    plt.rcParams["font.sans-serif"] = ["Inter Tight", "Inter", "Segoe UI", "DejaVu Sans"]

    for r_idx, (obj_name, task_id, az, el) in enumerate(rows):
        gt_path = EXT / obj_name / f"{obj_name}_gt_clean.glb"
        gt_mesh = read_glb(gt_path, to_z_up=True)
        lo, hi = gt_mesh.vertices.min(axis=0), gt_mesh.vertices.max(axis=0)
        gt_center = 0.5 * (lo + hi)
        gt_span = float(np.max(hi - lo)) * 1.18

        for c_idx, (col_title, key) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])

            is_top = False
            if key == "gt":
                tile = render_mesh_iso(gt_path, center=gt_center, span=gt_span, azim_deg=az, elev_deg=el)
                sub_label = f"{len(gt_mesh.faces):,} tris"
            else:
                t_info = summaries[key][task_id]
                pred_path = sweep / key / f"{task_id}.glb"
                if t_info["valid"] and pred_path.is_file():
                    pm = read_glb(pred_path, to_z_up=True)
                    plo, phi = pm.vertices.min(axis=0), pm.vertices.max(axis=0)
                    p_center = 0.5 * (plo + phi)
                    p_span = max(gt_span, float(np.max(phi - plo)) * 1.18)
                    tile = render_mesh_iso(pred_path, center=p_center, span=p_span, azim_deg=az, elev_deg=el)
                    sub_label = f"{t_info['score']:.1f} / 100 · {t_info['elapsed_s']:.0f} s"
                    if t_info["score"] >= 50.0:
                        is_top = True
                else:
                    err = str(t_info.get("error") or "No valid GLB")
                    short_err = "HTTP 500" if "500" in err else "No valid GLB"
                    tile = render_failure_tile(short_err)
                    sub_label = f"0.0 · {short_err}"
                    ax.text(0.5, 0.5, short_err, transform=ax.transAxes, ha="center", va="center", fontsize=8.0, fontweight="bold", family="monospace", color=INK)

            ax.imshow(tile)
            for spine in ax.spines.values():
                spine.set_edgecolor(INK if is_top else HAIRLINE)
                spine.set_linewidth(2.2 if is_top else 0.9)

            if r_idx == 0:
                ax.set_title(col_title, fontsize=9.2, fontweight="bold", pad=8, color=INK)
            if c_idx == 0:
                ax.set_ylabel(obj_name, fontsize=10.5, fontweight="bold", labelpad=8, color=INK)

            badge_bg = LIME if is_top else ("#FFFFFF" if "0.0" not in sub_label else "#F0F0F0")
            ax.set_xlabel(sub_label, fontsize=8.0, family="monospace", fontweight="bold" if is_top else "normal", labelpad=4, color=INK, bbox=dict(boxstyle="square,pad=0.22", facecolor=badge_bg, edgecolor=INK if is_top else HAIRLINE, linewidth=0.9))

    fig.suptitle("Fixed Model (bonsai-2:27b) — Harness Ablation on 3DCodeBench (Text → GLB)", fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=0.985)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.05, hspace=0.28, wspace=0.08)
    png_out = FIG_DIR / "fig_harness_visual_3dcodebench.png"
    fig.savefig(png_out, dpi=260, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    Image.open(png_out).convert("RGB").save(FIG_DIR / "fig_harness_visual_3dcodebench.webp", format="WEBP", quality=88)


def build_scoring_explainer() -> None:
    """Create a crisp Swiss-editorial visual diagram explaining Surface Match (Surface F1 @ tau)."""
    fig = plt.figure(figsize=(11.0, 5.2), facecolor="#FFFFFF")
    plt.rcParams["font.sans-serif"] = ["Inter Tight", "Inter", "Segoe UI", "DejaVu Sans"]

    # Two side-by-side 2D cross-section panels: Precision (left) and Recall (right)
    ax1 = fig.add_axes([0.04, 0.28, 0.43, 0.60])
    ax2 = fig.add_axes([0.53, 0.28, 0.43, 0.60])

    # Ground-truth desk cross-section (top bar + 2 vertical legs)
    gt_x = [1.0, 1.0, 5.0, 5.0]
    gt_y = [0.0, 3.0, 3.0, 0.0]

    for ax, title, subtitle in [
        (ax1, "Precision: Did the AI Build Extra Junk?", "Share of the AI's 5,000 dots within ±τ of the true surface"),
        (ax2, "Recall: Did the AI Cover the Whole Object?", "Share of the true object's 5,000 dots within ±τ of the AI's mesh"),
    ]:
        ax.set_facecolor("#FAFAFA")
        # Tolerance band (±tau) around ground truth
        ax.plot(gt_x, gt_y, color=LIME_SOFT, linewidth=24, solid_capstyle="round", solid_joinstyle="round", zorder=1)
        ax.plot(gt_x, gt_y, color=LIME, linewidth=24, alpha=0.35, solid_capstyle="round", solid_joinstyle="round", zorder=1)
        # True surface outline
        ax.plot(gt_x, gt_y, color=INK, linewidth=2.6, zorder=2, label="True 3D surface")

        ax.set_xlim(0.0, 6.2)
        ax.set_ylim(-0.6, 4.2)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(HAIRLINE)
            sp.set_linewidth(1.0)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left", pad=16, color=INK)
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.3, color=MUTED, va="bottom")

    # Left panel dots (AI's predicted dots): mostly inside ±tau band, plus floating junk outside!
    rng = np.random.default_rng(7)
    in_pts = np.vstack([
        np.column_stack([rng.uniform(0.92, 1.08, 12), rng.uniform(0.1, 2.95, 12)]),
        np.column_stack([rng.uniform(1.05, 4.95, 18), rng.uniform(2.90, 3.10, 18)]),
        np.column_stack([rng.uniform(4.92, 5.08, 12), rng.uniform(0.1, 2.95, 12)]),
    ])
    out_pts = np.array([[2.6, 1.2], [2.9, 1.35], [3.2, 1.1], [3.5, 1.3], [5.7, 2.5], [5.8, 2.1]])
    ax1.scatter(in_pts[:, 0], in_pts[:, 1], s=36, facecolor=LIME, edgecolor=INK, linewidth=0.9, zorder=4, label="Within ±τ (hit)")
    ax1.scatter(out_pts[:, 0], out_pts[:, 1], s=55, facecolor="#FFFFFF", edgecolor=INK, linewidth=1.5, marker="X", zorder=5, label="Outside ±τ (extra junk)")
    ax1.annotate("±τ tolerance band\n(8 cm MeshCoder /\n10 cm 3DCodeBench)", xy=(1.25, 3.22), xytext=(1.75, 3.48), fontsize=7.6, family="monospace", color=INK, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
    ax1.annotate("Floating extra part\n(lowers Precision)", xy=(3.05, 1.22), xytext=(1.9, 0.25), fontsize=7.8, family="monospace", color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=HAIRLINE, fontsize=7.6)

    # Right panel dots (True object's dots): left leg & top covered, right leg MISSING!
    cov_pts = np.vstack([
        np.column_stack([np.full(10, 1.0), np.linspace(0.2, 2.8, 10)]),
        np.column_stack([np.linspace(1.15, 4.85, 16), np.full(16, 3.0)]),
    ])
    miss_pts = np.column_stack([np.full(10, 5.0), np.linspace(0.2, 2.8, 10)])
    ax2.scatter(cov_pts[:, 0], cov_pts[:, 1], s=36, facecolor=LIME, edgecolor=INK, linewidth=0.9, zorder=4, label="Covered by AI (hit)")
    ax2.scatter(miss_pts[:, 0], miss_pts[:, 1], s=55, facecolor="#FFFFFF", edgecolor=INK, linewidth=1.5, marker="X", zorder=5, label="Uncovered (missing part)")
    ax2.annotate("Missing desk leg\n(lowers Recall)", xy=(4.95, 1.4), xytext=(2.4, 1.25), fontsize=7.8, family="monospace", color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    ax2.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=HAIRLINE, fontsize=7.6)

    # Bottom weighted score bar
    axb = fig.add_axes([0.04, 0.04, 0.92, 0.17])
    axb.set_xlim(0, 100)
    axb.set_ylim(0, 1)
    axb.axis("off")

    segments = [
        (0, 60, LIME, "60%  Surface Match (Surface F1 = 2·P·R / (P+R))"),
        (60, 25, "#E6E6E6", "25%  3D Box IoU"),
        (85, 15, "#F7F7F7", "15%  Color"),
    ]
    for x0, w, col, lbl in segments:
        axb.add_patch(plt.Rectangle((x0, 0.22), w, 0.56, facecolor=col, edgecolor=INK, linewidth=1.3))
        axb.text(x0 + w / 2, 0.50, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK, family="monospace")
    axb.text(0, 0.90, "FINAL SCORE (0–100) = VALID 3D FILE GATE × WEIGHTED SUM  ·  Plus Chamfer Distance = avg nearest-dot error (meters)", fontsize=8.5, fontweight="bold", family="monospace", color=INK)

    out_p = FIG_DIR / "fig_scoring_explainer.png"
    fig.savefig(out_p, dpi=260, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_meshcoder_grid()
    build_3dcodebench_grid()
    build_harness_meshcoder_grid()
    build_harness_3dcodebench_grid()
    build_scoring_explainer()
    print("Generated all 4 visual comparison grids + fig_scoring_explainer.png")


if __name__ == "__main__":
    main()
