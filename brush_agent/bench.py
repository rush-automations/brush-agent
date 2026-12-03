"""Benchmarking and scoring harness for brush-agent (GLB -> GLB).

Scores any provider/model (local Ollama, OpenRouter, or deterministic ``fastpass`` baseline)
against built-in procedural GLB tasks (``brush-core``) or an external ``suite.json`` manifest
(e.g. converted CADGenBench / BenchCAD / real Brush scan ground-truth pairs).

Metrics (CADGenBench-inspired, adapted for vertex-colored GLB):
    - **Validity gate**: binary glTF 2.0 header, non-empty finite geometry, valid face indices.
    - **Surface F1** (at tolerance ``tau`` meters): precision/recall of uniformly sampled surface points.
    - **Chamfer distance** (meters): symmetric mean nearest-surface distance.
    - **3D BBox IoU**: intersection-over-union of axis-aligned 3D bounding boxes.
    - **Color accuracy**: 1 - mean linear RGB distance on matched surface points.
    - **Composite score** (0..100): gated by validity, weighted sum of Surface F1 (60%),
      BBox IoU (25%), and Color accuracy (15%).
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .builder import MeshBuilder, srgb
from .fastpass import FastPassConfig, run_glb as fastpass_run_glb
from .frame import RoomFrame
from .glb import GLBMesh, is_valid_glb, read_glb, write_glb
from .harness import HarnessConfig, run_glb_agent

BenchProvider = Literal["openrouter", "ollama", "fastpass"]


@dataclass
class BenchTask:
    """Single GLB -> GLB benchmark task."""

    id: str
    prompt: str
    input_glb: Path
    target_glb: Path
    tau: float = 0.08  # surface F1 tolerance in meters
    category: str = "edit"
    description: str = ""


@dataclass
class TaskScore:
    """Detailed geometric score for one task."""

    task_id: str
    category: str
    valid: bool
    score: float  # 0..100
    surface_f1: float
    precision: float
    recall: float
    chamfer_m: float
    bbox_iou: float
    color_score: float
    elapsed_s: float
    pred_vertices: int = 0
    pred_faces: int = 0
    error: str | None = None


@dataclass
class BenchReport:
    """Aggregated benchmark run report."""

    suite: str
    provider: str
    model: str
    mean_score: float
    pass_rate: float  # fraction with valid=True and score >= 70
    valid_rate: float
    total_elapsed_s: float
    tasks: list[TaskScore] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_markdown(self) -> str:
        lines = [
            f"### Benchmark: `{self.suite}` — `{self.provider}/{self.model}`",
            "",
            f"- **Mean score**: **{self.mean_score:.1f} / 100**",
            f"- **Valid rate**: {self.valid_rate * 100:.1f}%",
            f"- **Pass rate (≥70)**: {self.pass_rate * 100:.1f}%",
            f"- **Total time**: {self.total_elapsed_s:.1f}s",
            "",
            "| Task | Category | Valid | Score | Surface F1 | Chamfer (m) | BBox IoU | Color | Time (s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for t in self.tasks:
            v = "yes" if t.valid else "no"
            ch = f"{t.chamfer_m:.4f}" if math.isfinite(t.chamfer_m) else "inf"
            lines.append(
                f"| `{t.task_id}` | {t.category} | {v} | **{t.score:.1f}** | "
                f"{t.surface_f1 * 100:.1f}% | {ch} | {t.bbox_iou * 100:.1f}% | "
                f"{t.color_score * 100:.1f}% | {t.elapsed_s:.1f} |"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------- pure-NumPy surface metrics
def sample_surface(mesh: GLBMesh, n_samples: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted uniform point + color sampling across triangle faces."""
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    v = mesh.vertices
    c = mesh.colors
    f = mesh.faces
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())
    rng = np.random.default_rng(seed)

    if total_area <= 1e-12:
        # Degenerate point-cloud-like triangles: sample vertices directly
        idx = rng.choice(len(v), size=min(n_samples, len(v)), replace=len(v) < n_samples)
        return v[idx].copy(), c[idx].copy()

    probs = areas / total_area
    tri_idx = rng.choice(len(f), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    pts = w0 * v0[tri_idx] + w1 * v1[tri_idx] + w2 * v2[tri_idx]
    c0, c1, c2 = c[f[tri_idx, 0]], c[f[tri_idx, 1]], c[f[tri_idx, 2]]
    cols = w0 * c0 + w1 * c1 + w2 * c2
    return pts, cols


def _nearest_distances(src: np.ndarray, dst: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """For each point in ``src`` (N,3), return (min_dist, nearest_idx_in_dst) using pure NumPy."""
    n = len(src)
    dists = np.empty(n, dtype=np.float64)
    idxs = np.empty(n, dtype=np.int64)
    dst_sq = np.sum(dst * dst, axis=1)  # (M,)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        s = src[start:end]
        s_sq = np.sum(s * s, axis=1, keepdims=True)
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        d2 = np.maximum(s_sq + dst_sq[None, :] - 2.0 * (s @ dst.T), 0.0)
        best = np.argmin(d2, axis=1)
        idxs[start:end] = best
        dists[start:end] = np.sqrt(d2[np.arange(end - start), best])
    return dists, idxs


def bbox_iou(verts_a: np.ndarray, verts_b: np.ndarray) -> float:
    """3D axis-aligned bounding-box IoU in [0, 1]."""
    if len(verts_a) == 0 or len(verts_b) == 0:
        return 0.0
    lo_a, hi_a = verts_a.min(axis=0), verts_a.max(axis=0)
    lo_b, hi_b = verts_b.min(axis=0), verts_b.max(axis=0)
    inter = np.maximum(0.0, np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b))
    vol_i = float(np.prod(inter))
    vol_a = float(np.prod(np.maximum(hi_a - lo_a, 0.0)))
    vol_b = float(np.prod(np.maximum(hi_b - lo_b, 0.0)))
    union = vol_a + vol_b - vol_i
    return vol_i / union if union > 1e-12 else 0.0


def score_glb(
    pred_glb: str | Path,
    target_glb: str | Path,
    *,
    task_id: str = "task",
    category: str = "edit",
    tau: float = 0.08,
    n_samples: int = 5000,
    elapsed_s: float = 0.0,
) -> TaskScore:
    """Score a predicted GLB against a ground-truth target GLB."""
    pred_path = Path(pred_glb)
    if not is_valid_glb(pred_path):
        return TaskScore(
            task_id=task_id,
            category=category,
            valid=False,
            score=0.0,
            surface_f1=0.0,
            precision=0.0,
            recall=0.0,
            chamfer_m=float("inf"),
            bbox_iou=0.0,
            color_score=0.0,
            elapsed_s=elapsed_s,
            error="Invalid or missing GLB output",
        )

    try:
        pred = read_glb(pred_path, to_z_up=True)
        gt = read_glb(target_glb, to_z_up=True)
    except Exception as exc:
        return TaskScore(
            task_id=task_id,
            category=category,
            valid=False,
            score=0.0,
            surface_f1=0.0,
            precision=0.0,
            recall=0.0,
            chamfer_m=float("inf"),
            bbox_iou=0.0,
            color_score=0.0,
            elapsed_s=elapsed_s,
            error=f"Failed to parse GLB: {exc}",
        )

    if (
        len(pred.vertices) == 0
        or len(pred.faces) == 0
        or not np.isfinite(pred.vertices).all()
        or int(pred.faces.min()) < 0
        or int(pred.faces.max()) >= len(pred.vertices)
    ):
        return TaskScore(
            task_id=task_id,
            category=category,
            valid=False,
            score=0.0,
            surface_f1=0.0,
            precision=0.0,
            recall=0.0,
            chamfer_m=float("inf"),
            bbox_iou=0.0,
            color_score=0.0,
            elapsed_s=elapsed_s,
            pred_vertices=len(pred.vertices),
            pred_faces=len(pred.faces),
            error="Mesh is empty or has non-finite vertices / out-of-range indices",
        )

    p_pts, p_col = sample_surface(pred, n_samples=n_samples, seed=0)
    g_pts, g_col = sample_surface(gt, n_samples=n_samples, seed=1)

    d_p2g, idx_p2g = _nearest_distances(p_pts, g_pts)
    d_g2p, _ = _nearest_distances(g_pts, p_pts)

    precision = float((d_p2g <= tau).mean())
    recall = float((d_g2p <= tau).mean())
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-12 else 0.0
    chamfer = 0.5 * (float(d_p2g.mean()) + float(d_g2p.mean()))
    iou = bbox_iou(pred.vertices, gt.vertices)

    # Color accuracy over matched surface points (normalized L2 RGB distance in [0, sqrt(3)])
    col_err = np.linalg.norm(p_col - g_col[idx_p2g], axis=1) / math.sqrt(3.0)
    color_score = float(np.clip(1.0 - col_err.mean(), 0.0, 1.0))

    composite = 100.0 * (0.60 * f1 + 0.25 * iou + 0.15 * color_score)
    return TaskScore(
        task_id=task_id,
        category=category,
        valid=True,
        score=round(composite, 2),
        surface_f1=round(f1, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        chamfer_m=round(chamfer, 5),
        bbox_iou=round(iou, 4),
        color_score=round(color_score, 4),
        elapsed_s=round(elapsed_s, 2),
        pred_vertices=len(pred.vertices),
        pred_faces=len(pred.faces),
    )


# --------------------------------------------------------------------------- built-in suite ("brush-core")
def generate_builtin_suite(cache_dir: str | Path) -> list[BenchTask]:
    """Generate the procedural ``brush-core`` GLB -> GLB benchmark suite in ``cache_dir``."""
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks: list[BenchTask] = []

    # Task 1: Resize & recolor a primitive (tests basic GLB read/write + Y-up convention + vertex colors)
    t1_in, t1_gt = root / "01_resize_in.glb", root / "01_resize_gt.glb"
    b = MeshBuilder()
    b.box(-0.5, -0.5, 0.0, 0.5, 0.5, 1.0, srgb(150, 150, 150))
    b.write_glb(t1_in)
    b = MeshBuilder()
    b.box(-1.0, -0.5, 0.0, 1.0, 0.5, 0.5, srgb(190, 145, 95))
    b.write_glb(t1_gt)
    tasks.append(
        BenchTask(
            id="resize_and_recolor_plinth",
            category="edit",
            prompt=(
                "Replace the 1m cube in input.glb with a centered rectangular plinth measuring "
                "2.0m along X (-1.0 to 1.0), 1.0m along Y (-0.5 to 0.5 in Z-up; -0.5 to 0.5 in Z in Y-up), "
                "and 0.5m tall resting on the floor (z=0 to 0.5 in Z-up / y=0 to 0.5 in Y-up), "
                "colored warm oak sRGB(190, 145, 95)."
            ),
            input_glb=t1_in,
            target_glb=t1_gt,
            tau=0.05,
        )
    )

    # Task 2: Remove floating clutter while preserving floor and back wall
    t2_in, t2_gt = root / "02_declutter_in.glb", root / "02_declutter_gt.glb"
    floor_c, wall_c = srgb(210, 200, 185), srgb(230, 228, 224)
    b = MeshBuilder()
    b.box(-2.0, -2.0, -0.05, 2.0, 0.0, 0.0, floor_c)
    b.box(-2.0, 0.0, 0.0, 2.0, 0.2, 2.6, wall_c)
    b.write_glb(t2_gt)
    # Add 3 floating clutter boxes in the middle of the room
    b.box(-0.6, -1.3, 0.8, -0.1, -0.8, 1.4, srgb(220, 60, 60))
    b.box(0.4, -1.5, 1.2, 0.9, -1.0, 1.8, srgb(60, 220, 60))
    b.box(-0.2, -0.7, 1.7, 0.3, -0.3, 2.1, srgb(60, 60, 220))
    b.write_glb(t2_in)
    tasks.append(
        BenchTask(
            id="remove_floating_clutter",
            category="cleanup",
            prompt=(
                "Keep the floor slab and the back wall exactly where they are, and remove the three "
                "colored floating clutter cubes hovering in the middle of the room."
            ),
            input_glb=t2_in,
            target_glb=t2_gt,
            tau=0.09,
        )
    )

    # Task 3: Add a table to an existing room
    t3_in, t3_gt = root / "03_add_table_in.glb", root / "03_add_table_gt.glb"
    b = MeshBuilder()
    b.box(-2.0, -2.0, -0.05, 2.0, 2.0, 0.0, srgb(205, 195, 180))
    b.box(-2.0, 2.0, 0.0, 2.0, 2.15, 2.8, srgb(235, 232, 228))
    b.write_glb(t3_in)
    # Table centered at (0, 0), top 1.6m x 0.8m at height 0.75m (thickness 0.04m) + 4 legs
    top_c, leg_c = srgb(180, 130, 80), srgb(50, 50, 55)
    b.box(-0.8, -0.4, 0.71, 0.8, 0.4, 0.75, top_c)
    for lx in (-0.72, 0.72):
        for ly in (-0.32, 0.32):
            b.box(lx - 0.03, ly - 0.03, 0.0, lx + 0.03, ly + 0.03, 0.71, leg_c)
    b.write_glb(t3_gt)
    tasks.append(
        BenchTask(
            id="add_centered_table",
            category="augment",
            prompt=(
                "Keep the existing floor and back wall, and add a centered rectangular dining table "
                "at the origin (x=0, y=0 in Z-up): tabletop 1.6m wide (X) by 0.8m deep (Y), 0.04m thick, "
                "top surface at height 0.75m in warm wood sRGB(180, 130, 80), supported by four 0.06m square "
                "dark legs sRGB(50, 50, 55) inset near the corners."
            ),
            input_glb=t3_in,
            target_glb=t3_gt,
            tau=0.10,
        )
    )

    # Task 4: Noisy rotated room scan -> clean aligned room (tests RANSAC / fastpass + cleanup)
    t4_in, t4_gt = root / "04_noisy_room_in.glb", root / "04_noisy_room_gt.glb"
    rng = np.random.default_rng(42)
    W, D, H, floor_z, theta_deg = 6.0, 5.0, 2.8, -1.0, 22.0
    frame = RoomFrame((2.0, -1.5), theta_deg, floor_z)

    # Clean ground-truth room built in RoomFrame
    b_gt = MeshBuilder()
    fl_c, cl_c, wl_c = srgb(185, 175, 160), srgb(235, 235, 232), srgb(210, 208, 202)
    b_gt.box(0, 0, -0.05, W, D, 0.0, fl_c)
    b_gt.box(0, 0, H, W, D, H + 0.05, cl_c)
    b_gt.box(0, -0.1, 0, W, 0.0, H, wl_c)
    b_gt.box(0, D, 0, W, D + 0.1, H, wl_c)
    b_gt.box(-0.1, 0, 0, 0.0, D, H, wl_c)
    b_gt.box(W, 0, 0, W + 0.1, D, H, wl_c)
    b_gt.write_glb(t4_gt, frame=frame)

    # Noisy scan input: jittered surface samples + floating outliers
    gt_mesh = read_glb(t4_gt, to_z_up=True)
    pts, cols = sample_surface(gt_mesh, n_samples=15000, seed=7)
    noisy_pts = pts + rng.normal(0.0, 0.025, pts.shape)
    floaters = rng.uniform(-12, 12, (300, 3))
    all_pts = np.vstack([noisy_pts, floaters])
    all_cols = np.vstack([cols, np.full((300, 3), 0.5)])
    n3 = (len(all_pts) // 3) * 3
    tris = np.arange(n3, dtype=np.int32).reshape(-1, 3)
    write_glb(t4_in, all_pts[:n3], tris, all_cols[:n3], from_z_up=True, colors_linear=True)
    tasks.append(
        BenchTask(
            id="clean_rotated_room_scan",
            category="scan_cleanup",
            prompt=(
                "Clean up this noisy, rotated room scan into a crisp, watertight rectangular room "
                "(floor, ceiling, and four walls) aligned to the scan's actual position, heading, and floor height, "
                "removing all floating noise."
            ),
            input_glb=t4_in,
            target_glb=t4_gt,
            tau=0.18,
        )
    )

    # Task 5: Architectural slat feature wall (3DCodeBench-style procedural asset detail)
    t5_in, t5_gt = root / "05_slat_wall_in.glb", root / "05_slat_wall_gt.glb"
    b = MeshBuilder()
    b.box(-1.5, 0.0, 0.0, 1.5, 0.15, 2.4, srgb(45, 48, 52))
    b.write_glb(t5_in)
    b.slats(-1.4, 1.4, at=0.0, z0=0.0, z1=2.4, along="x", facing=-1, pitch=0.08, radius=0.025, color=srgb(184, 120, 60))
    b.write_glb(t5_gt)
    tasks.append(
        BenchTask(
            id="add_acoustic_slat_wall",
            category="3dcodebench",
            prompt=(
                "Keep the dark backing wall (3.0m wide x 2.4m tall at y=0 in Z-up) and add vertical "
                "warm wood acoustic slats across the front face (x=-1.4 to 1.4, z=0 to 2.4, pitch ~0.08m, "
                "wood tone sRGB(184, 120, 60))."
            ),
            input_glb=t5_in,
            target_glb=t5_gt,
            tau=0.06,
        )
    )

    # Task 6: BlenderBench-style compositional scene edit (scale cube -> low table, duplicate symmetrically)
    t6_in, t6_gt = root / "06_blenderbench_tables_in.glb", root / "06_blenderbench_tables_gt.glb"
    b = MeshBuilder()
    b.box(-0.5, -0.5, 0.0, 0.5, 0.5, 1.0, srgb(180, 180, 180))
    b.write_glb(t6_in)
    b = MeshBuilder()
    wood = srgb(185, 140, 90)
    # Two matching 1.0m x 1.0m x 0.45m low side tables centered at x = -1.5 and x = +1.5 (3.0m apart)
    b.box(-2.0, -0.5, 0.0, -1.0, 0.5, 0.45, wood)
    b.box(1.0, -0.5, 0.0, 2.0, 0.5, 0.45, wood)
    b.write_glb(t6_gt)
    tasks.append(
        BenchTask(
            id="blenderbench_side_tables",
            category="blenderbench",
            prompt=(
                "Take the 1m cube resting on the ground plane (z=0..1 in Z-up / y=0..1 in Y-up), "
                "scale it down vertically to height 0.45m (keeping its 1.0m x 1.0m footprint) to form a low table, "
                "duplicate it into two matching side tables shifted symmetrically 3.0m apart along the X-axis "
                "(centered at x=-1.5 and x=+1.5, y=0, resting on z=0 in Z-up), and color both warm wood sRGB(185, 140, 90)."
            ),
            input_glb=t6_in,
            target_glb=t6_gt,
            tau=0.05,
        )
    )

    return tasks


def generate_hard_suite(cache_dir: str | Path) -> list[BenchTask]:
    """Generate the harder 6-task ``brush-hard`` suite (MeshCoder, BlenderBench, 3DCodeBench)."""
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks: list[BenchTask] = []

    # Hard 1 (3DCodeBench): Procedural 4-shelf wooden bookcase
    h1_in, h1_gt = root / "h01_bookcase_in.glb", root / "h01_bookcase_gt.glb"
    seed = MeshBuilder()
    seed.box(-0.1, -0.1, 0.0, 0.1, 0.1, 0.1, srgb(128, 128, 128))
    seed.write_glb(h1_in)
    b = MeshBuilder()
    oak = srgb(175, 130, 85)
    back_c = srgb(140, 105, 70)
    # 1.2m wide (x=-0.6..0.6), 0.35m deep (y=0..0.35), 1.8m tall (z=0..1.8), 0.03m panels
    b.box(-0.6, 0.0, 0.0, -0.57, 0.35, 1.8, oak)   # left side
    b.box(0.57, 0.0, 0.0, 0.6, 0.35, 1.8, oak)     # right side
    b.box(-0.6, 0.33, 0.0, 0.6, 0.35, 1.8, back_c) # back panel
    for z in (0.0, 0.44, 0.88, 1.32, 1.77):
        b.box(-0.57, 0.0, z, 0.57, 0.33, z + 0.03, oak)
    b.write_glb(h1_gt)
    tasks.append(
        BenchTask(
            id="3dcodebench_bookcase",
            category="3dcodebench",
            prompt=(
                "Replace the placeholder cube with a freestanding wooden bookcase in Z-up meters: "
                "1.2m wide (x=-0.6 to 0.6), 0.35m deep (y=0.0 to 0.35), 1.8m tall (z=0.0 to 1.8), "
                "using 0.03m thick oak panels sRGB(175, 130, 85) for the left/right side panels, "
                "a 0.02m thick back panel at y=0.33..0.35 in sRGB(140, 105, 70), "
                "and 5 horizontal shelves (bottom, 3 interior shelves, top) at z=0.0, 0.44, 0.88, 1.32, and 1.77 (each 0.03m thick)."
            ),
            input_glb=h1_in,
            target_glb=h1_gt,
            tau=0.06,
        )
    )

    # Hard 2 (3DCodeBench): Multi-part office task chair
    h2_in, h2_gt = root / "h02_chair_in.glb", root / "h02_chair_gt.glb"
    seed.write_glb(h2_in)
    b = MeshBuilder()
    dark = srgb(45, 48, 52)
    seat_c = srgb(60, 65, 75)
    # 5-star base (5 bars radiating from center at z=0.04, radius 0.32m)
    for k in range(5):
        ang = 2.0 * math.pi * k / 5.0
        b.bar((0, 0, 0.04), (0.32 * math.cos(ang), 0.32 * math.sin(ang), 0.04), 0.04, 0.04, dark)
    # Central pneumatic column (z=0.04..0.44, radius 0.035)
    b.cyl((0, 0, 0.04), (0, 0, 0.44), 0.035, dark, seg=20)
    # Seat cushion (0.50m x 0.48m x 0.06m at z=0.44..0.50)
    b.box(-0.25, -0.24, 0.44, 0.25, 0.24, 0.50, seat_c)
    # Backrest (0.46m wide x 0.05m thick x 0.52m tall at y=0.20..0.25, z=0.50..1.02)
    b.box(-0.23, 0.20, 0.50, 0.23, 0.25, 1.02, seat_c)
    # Two armrests (left x=-0.28..-0.24, right x=0.24..0.28, vertical support + top pad at z=0.68..0.71)
    for sx in (-1, 1):
        x0, x1 = (0.24, 0.28) if sx > 0 else (-0.28, -0.24)
        b.box(x0, -0.02, 0.48, x1, 0.04, 0.68, dark)
        b.box(x0 - 0.01, -0.18, 0.68, x1 + 0.01, 0.14, 0.71, dark)
    b.write_glb(h2_gt)
    tasks.append(
        BenchTask(
            id="3dcodebench_office_chair",
            category="3dcodebench",
            prompt=(
                "Replace the placeholder cube with an ergonomic office chair centered at (0, 0) in Z-up meters: "
                "5-star base with 5 radial bars of length 0.32m (0.04m thick) at z=0.04 in dark grey sRGB(45, 48, 52), "
                "a central vertical cylinder column from z=0.04 to 0.44 (radius 0.035m) in dark grey, "
                "a seat cushion box x=-0.25..0.25, y=-0.24..0.24, z=0.44..0.50 in slate sRGB(60, 65, 75), "
                "a backrest box x=-0.23..0.23, y=0.20..0.25, z=0.50..1.02 in slate sRGB(60, 65, 75), "
                "and left/right dark grey armrests at x=-0.28..-0.24 and x=0.24..0.28 rising from z=0.48 to 0.68 with top pads y=-0.18..0.14 at z=0.68..0.71."
            ),
            input_glb=h2_in,
            target_glb=h2_gt,
            tau=0.06,
        )
    )

    # Hard 3 (BlenderBench): Selective multi-object scene edit (move, recolor, delete)
    h3_in, h3_gt = root / "h03_pedestals_in.glb", root / "h03_pedestals_gt.glb"
    b = MeshBuilder()
    b.box(-2.0, -0.4, 0.0, -1.2, 0.4, 1.0, srgb(200, 80, 80))   # left red pedestal
    b.box(-0.4, -0.4, 0.0, 0.4, 0.4, 1.0, srgb(180, 180, 180))  # center grey pedestal
    b.box(1.2, -0.4, 0.0, 2.0, 0.4, 1.0, srgb(80, 200, 80))     # right green pedestal
    b.write_glb(h3_in)
    b_gt = MeshBuilder()
    b_gt.box(-3.0, -0.4, 0.0, -2.2, 0.4, 1.0, srgb(60, 120, 220))  # moved 1m left, recolored blue
    b_gt.box(-0.4, -0.4, 0.0, 0.4, 0.4, 1.0, srgb(180, 180, 180))  # center unchanged
    b_gt.write_glb(h3_gt)
    tasks.append(
        BenchTask(
            id="blenderbench_move_recolor_delete",
            category="blenderbench",
            prompt=(
                "Edit the three pedestals in input.glb: keep the center grey pedestal unchanged, "
                "delete the right green pedestal, and shift the left red pedestal 1.0m further in -X "
                "(to x=-3.0..-2.2, keeping y=-0.4..0.4 and z=0..1.0) while recoloring it blue sRGB(60, 120, 220)."
            ),
            input_glb=h3_in,
            target_glb=h3_gt,
            tau=0.05,
        )
    )

    # Hard 4 (BlenderBench): L-shaped desk + monitor in an existing corner
    h4_in, h4_gt = root / "h04_corner_desk_in.glb", root / "h04_corner_desk_gt.glb"
    b = MeshBuilder()
    b.box(-2.0, -2.0, -0.05, 2.0, 2.0, 0.0, srgb(205, 198, 188))  # floor
    b.box(-2.0, 2.0, 0.0, 2.0, 2.15, 2.6, srgb(235, 232, 228))    # back wall
    b.write_glb(h4_in)
    desk_c, leg_c, mon_c = srgb(170, 125, 80), srgb(45, 45, 50), srgb(35, 38, 44)
    # Main desk along back wall: x=-1.2..0.8, y=1.1..1.9, z=0.71..0.75
    b.box(-1.2, 1.1, 0.71, 0.8, 1.9, 0.75, desk_c)
    # Return wing: x=0.1..0.8, y=0.0..1.1, z=0.71..0.75
    b.box(0.1, 0.0, 0.71, 0.8, 1.1, 0.75, desk_c)
    # Legs
    for lx, ly in [(-1.15, 1.15), (-1.15, 1.85), (0.75, 1.85), (0.15, 0.05), (0.75, 0.05)]:
        b.box(lx - 0.03, ly - 0.03, 0.0, lx + 0.03, ly + 0.03, 0.71, leg_c)
    # Monitor centered at x=-0.2, y=1.65, stand + screen (0.70m x 0.40m)
    b.box(-0.24, 1.63, 0.75, -0.16, 1.69, 0.90, leg_c)
    b.box(-0.55, 1.60, 0.90, 0.15, 1.64, 1.30, mon_c)
    b.write_glb(h4_gt)
    tasks.append(
        BenchTask(
            id="blenderbench_l_desk_and_monitor",
            category="blenderbench",
            prompt=(
                "Keep the existing floor and back wall, and add an L-shaped wooden desk sRGB(170, 125, 80) "
                "at height z=0.71..0.75: main top x=-1.2..0.8, y=1.1..1.9 and return wing x=0.1..0.8, y=0.0..1.1, "
                "supported by five 0.06m square dark legs sRGB(45, 45, 50) under the outer corners from z=0 to 0.71. "
                "Place a dark monitor sRGB(35, 38, 44) on the main desk: stand x=-0.24..-0.16, y=1.63..1.69, z=0.75..0.90 "
                "and screen x=-0.55..0.15, y=1.60..1.64, z=0.90..1.30."
            ),
            input_glb=h4_in,
            target_glb=h4_gt,
            tau=0.10,
        )
    )

    # Hard 5 (3DCodeBench): Architectural ring pendant light fixture
    h5_in, h5_gt = root / "h05_pendant_in.glb", root / "h05_pendant_gt.glb"
    seed.write_glb(h5_in)
    b = MeshBuilder()
    metal = srgb(50, 52, 56)
    glow = srgb(255, 240, 200)
    b.cyl((0, 0, 2.2), (0, 0, 3.0), 0.025, metal, seg=20)
    b.disc((0, 0, 2.98), (0, 0, -1), 0.12, metal, seg=24)
    b.ring((0, 0, 2.15), (0, 0, 1), 0.45, 0.55, 0.08, glow, seg=48)
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        b.bar((0, 0, 2.25), (0.50 * math.cos(ang), 0.50 * math.sin(ang), 2.19), 0.02, 0.02, metal)
    b.write_glb(h5_gt)
    tasks.append(
        BenchTask(
            id="3dcodebench_ring_pendant",
            category="3dcodebench",
            prompt=(
                "Replace the placeholder cube with a ceiling ring pendant light centered at (0, 0) in Z-up meters: "
                "a dark metal vertical stem cylinder from z=2.2 to 3.0 (radius 0.025m) in sRGB(50, 52, 56), "
                "a ceiling canopy disc of radius 0.12m at z=2.98 facing down (0, 0, -1) in the same dark metal, "
                "a warm glowing horizontal ring centered at (0, 0, 2.15) with normal (0, 0, 1), inner radius 0.45m, "
                "outer radius 0.55m, depth 0.08m in sRGB(255, 240, 200), "
                "and 3 thin dark metal radial spoke bars (0.02m x 0.02m) connecting (0, 0, 2.25) to the ring at radius 0.50m, z=2.19 spaced 120 degrees apart."
            ),
            input_glb=h5_in,
            target_glb=h5_gt,
            tau=0.05,
        )
    )

    # Hard 6 (MeshCoder): Noisy rotated room scan WITH table, bench, and column
    h6_in, h6_gt = root / "h06_furnished_scan_in.glb", root / "h06_furnished_scan_gt.glb"
    rng = np.random.default_rng(123)
    W, D, H, floor_z, theta_deg = 8.0, 6.0, 3.0, -1.2, 25.0
    frame = RoomFrame((3.0, -2.0), theta_deg, floor_z)
    b_gt = MeshBuilder()
    b_gt.box(0, 0, -0.05, W, D, 0.0, srgb(180, 170, 155))
    b_gt.box(0, 0, H, W, D, H + 0.05, srgb(235, 235, 235))
    b_gt.box(0, -0.1, 0, W, 0, H, srgb(140, 150, 150))
    b_gt.box(0, D, 0, W, D + 0.1, H, srgb(140, 150, 150))
    b_gt.box(-0.1, 0, 0, 0, D, H, srgb(140, 150, 150))
    b_gt.box(W, 0, 0, W + 0.1, D, H, srgb(140, 150, 150))
    # Table, bench, and cylindrical column inside room
    b_gt.box(2.0, 2.0, 0.70, 3.2, 2.8, 0.75, srgb(150, 105, 65))
    b_gt.box(2.45, 2.25, 0.0, 2.75, 2.55, 0.70, srgb(60, 60, 60))
    b_gt.box(5.0, 4.0, 0.0, 6.5, 4.4, 0.45, srgb(190, 150, 100))
    b_gt.cyl((6.5, 1.5, 0.0), (6.5, 1.5, H), 0.25, srgb(80, 80, 85), seg=24)
    b_gt.write_glb(h6_gt, frame=frame)

    gt_mesh = read_glb(h6_gt, to_z_up=True)
    pts, cols = sample_surface(gt_mesh, n_samples=18000, seed=9)
    noisy_pts = pts + rng.normal(0.0, 0.02, pts.shape)
    floaters = rng.uniform(-15, 15, (350, 3))
    all_pts = np.vstack([noisy_pts, floaters])
    all_cols = np.vstack([cols, np.full((350, 3), 0.5)])
    n3 = (len(all_pts) // 3) * 3
    tris = np.arange(n3, dtype=np.int32).reshape(-1, 3)
    write_glb(h6_in, all_pts[:n3], tris, all_cols[:n3], from_z_up=True, colors_linear=True)
    tasks.append(
        BenchTask(
            id="meshcoder_furnished_room_scan",
            category="meshcoder",
            prompt=(
                "Clean up this noisy, rotated furnished room scan (containing a table, bench, and column) "
                "into a clean aligned architectural room with reconstructed furniture, removing all floating noise."
            ),
            input_glb=h6_in,
            target_glb=h6_gt,
            tau=0.20,
        )
    )

    return tasks


def generate_real_suite(cache_dir: str | Path) -> list[BenchTask]:
    """Generate the 8-task ``brush-real`` suite: natural-language, underspecified, rotated & multi-step tasks."""
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks: list[BenchTask] = []

    seed = MeshBuilder()
    seed.box(-0.1, -0.1, 0.0, 0.1, 0.1, 0.1, srgb(128, 128, 128))

    # Real 1 (BlenderBench - implicit transform): Rotate a rectangular sofa 90 deg around its center and recolor navy
    r1_in, r1_gt = root / "r01_rotate_sofa_in.glb", root / "r01_rotate_sofa_gt.glb"
    b = MeshBuilder()
    b.box(-2.5, -2.5, -0.05, 2.5, 2.5, 0.0, srgb(210, 202, 190))  # floor
    # Sofa centered at (0.5, -0.5), 2.0m along X (-0.5..1.5), 0.9m along Y (-0.95..-0.05), height 0.8m
    b.box(-0.5, -0.95, 0.0, 1.5, -0.05, 0.8, srgb(150, 145, 140))
    b.write_glb(r1_in)
    b_gt = MeshBuilder()
    b_gt.box(-2.5, -2.5, -0.05, 2.5, 2.5, 0.0, srgb(210, 202, 190))
    # Rotated 90 deg around its center (0.5, -0.5): now 0.9m along X (0.05..0.95), 2.0m along Y (-1.5..0.5), navy blue
    b_gt.box(0.05, -1.5, 0.0, 0.95, 0.5, 0.8, srgb(45, 70, 120))
    b_gt.write_glb(r1_gt)
    tasks.append(
        BenchTask(
            id="real_rotate_and_recolor_sofa",
            category="blenderbench",
            prompt=(
                "Keep the floor slab as-is. Rotate the rectangular grey sofa block 90 degrees in the XY plane "
                "around its own center (so its long 2.0m axis runs along Y instead of X, keeping the same center and height) "
                "and recolor it navy blue sRGB(45, 70, 120)."
            ),
            input_glb=r1_in,
            target_glb=r1_gt,
            tau=0.09,
        )
    )

    # Real 2 (BlenderBench - implicit duplicate & array): Create a 3-column colonnade from 1 existing column
    r2_in, r2_gt = root / "r02_colonnade_in.glb", root / "r02_colonnade_gt.glb"
    b = MeshBuilder()
    b.box(-3.5, -1.5, -0.05, 3.5, 1.5, 0.0, srgb(200, 195, 188))  # floor
    b.cyl((-2.0, 0.0, 0.0), (-2.0, 0.0, 3.0), 0.22, srgb(230, 226, 218), seg=24)  # single column at x=-2
    b.write_glb(r2_in)
    b.cyl((0.0, 0.0, 0.0), (0.0, 0.0, 3.0), 0.22, srgb(230, 226, 218), seg=24)
    b.cyl((2.0, 0.0, 0.0), (2.0, 0.0, 3.0), 0.22, srgb(230, 226, 218), seg=24)
    b.write_glb(r2_gt)
    tasks.append(
        BenchTask(
            id="real_duplicate_colonnade",
            category="blenderbench",
            prompt=(
                "Keep the floor and existing white cylindrical column on the left. Duplicate that column twice "
                "along the +X axis with 2.0m center-to-center spacing (so there are 3 identical columns in a row "
                "centered across the floor)."
            ),
            input_glb=r2_in,
            target_glb=r2_gt,
            tau=0.10,
        )
    )

    # Real 3 (3DCodeBench - geometric reasoning): 3-step staircase connecting z=0 to z=0.6m platform
    r3_in, r3_gt = root / "r03_stairs_in.glb", root / "r03_stairs_gt.glb"
    b = MeshBuilder()
    b.box(-1.0, -2.0, -0.05, 1.0, 0.0, 0.0, srgb(195, 190, 182))  # lower floor y=-2..0, z=0
    b.box(-1.0, 0.9, 0.0, 1.0, 2.5, 0.6, srgb(195, 190, 182))     # upper platform y=0.9..2.5, z=0..0.6
    b.write_glb(r3_in)
    step_c = srgb(165, 125, 85)
    # 3 equal steps bridging y=0.0..0.9 (each 0.3m deep) rising from z=0 to z=0.6 (risers 0.2, 0.4, 0.6)
    b.box(-1.0, 0.0, 0.0, 1.0, 0.3, 0.2, step_c)
    b.box(-1.0, 0.3, 0.0, 1.0, 0.6, 0.4, step_c)
    b.box(-1.0, 0.6, 0.0, 1.0, 0.9, 0.6, step_c)
    b.write_glb(r3_gt)
    tasks.append(
        BenchTask(
            id="real_connect_staircase",
            category="3dcodebench",
            prompt=(
                "Keep the lower floor and upper platform. Build a solid 3-step wooden staircase sRGB(165, 125, 85) "
                "spanning the full width of the gap between them (3 equal treads rising evenly from the lower floor "
                "to the top of the upper platform)."
            ),
            input_glb=r3_in,
            target_glb=r3_gt,
            tau=0.08,
        )
    )

    # Real 4 (3DCodeBench - architectural wall opening / mullions): Framed glowing window on back wall
    r4_in, r4_gt = root / "r04_window_wall_in.glb", root / "r04_window_wall_gt.glb"
    b = MeshBuilder()
    b.box(-2.5, 0.0, 0.0, 2.5, 0.2, 3.0, srgb(225, 222, 216))  # plain wall 5m x 3m
    b.write_glb(r4_in)
    frame_c, glass_c = srgb(45, 48, 52), srgb(215, 235, 250)
    # Centered 2.0m wide x 1.4m tall window (x=-1..1, z=0.9..2.3) mounted proud on front face y=-0.04..0.0
    b.box(-1.0, -0.02, 0.9, 1.0, 0.0, 2.3, glass_c)          # glass pane
    b.box(-1.06, -0.06, 0.84, 1.06, 0.0, 0.90, frame_c)      # bottom sill
    b.box(-1.06, -0.06, 2.30, 1.06, 0.0, 2.36, frame_c)      # top header
    b.box(-1.06, -0.06, 0.90, -1.00, 0.0, 2.30, frame_c)     # left jamb
    b.box(1.00, -0.06, 0.90, 1.06, 0.0, 2.30, frame_c)       # right jamb
    b.box(-0.025, -0.05, 0.90, 0.025, 0.0, 2.30, frame_c)    # vertical center mullion
    b.box(-1.00, -0.05, 1.575, 1.00, 0.0, 1.625, frame_c)    # horizontal center mullion
    b.write_glb(r4_gt)
    tasks.append(
        BenchTask(
            id="real_framed_window_mullions",
            category="3dcodebench",
            prompt=(
                "Keep the existing 5m x 3m back wall and mount a centered 2.0m wide by 1.4m tall framed 2x2 mullioned "
                "window on its front (-Y) face, spanning z=0.9m to z=2.3m: bright sky-blue glass pane sRGB(215, 235, 250) "
                "flush against the wall, surrounded by a 0.06m thick dark charcoal frame sRGB(45, 48, 52) protruding 0.06m "
                "in front of the wall, plus one vertical and one horizontal 0.05m center mullion."
            ),
            input_glb=r4_in,
            target_glb=r4_gt,
            tau=0.08,
        )
    )

    # Real 5 (3DCodeBench - tiered cylindrical planter): 3 concentric stacked cylindrical tiers
    r5_in, r5_gt = root / "r05_planter_in.glb", root / "r05_planter_gt.glb"
    seed.write_glb(r5_in)
    b = MeshBuilder()
    b.cyl((0, 0, 0.0), (0, 0, 0.4), 1.0, srgb(185, 178, 168), seg=32)
    b.cyl((0, 0, 0.4), (0, 0, 0.8), 0.7, srgb(165, 158, 148), seg=32)
    b.cyl((0, 0, 0.8), (0, 0, 1.2), 0.4, srgb(145, 138, 128), seg=32)
    b.disc((0, 0, 1.205), (0, 0, 1), 0.36, srgb(75, 130, 65), seg=32)
    b.write_glb(r5_gt)
    tasks.append(
        BenchTask(
            id="real_tiered_cylindrical_planter",
            category="3dcodebench",
            prompt=(
                "Replace the placeholder cube with a 3-tier concentric cylindrical stone planter centered at (0, 0) "
                "resting on z=0: bottom tier radius 1.0m (z=0..0.4, sRGB(185, 178, 168)), middle tier radius 0.7m "
                "(z=0.4..0.8, sRGB(165, 158, 148)), top tier radius 0.4m (z=0.8..1.2, sRGB(145, 138, 128)), "
                "topped with a green foliage disc of radius 0.36m in sRGB(75, 130, 65)."
            ),
            input_glb=r5_in,
            target_glb=r5_gt,
            tau=0.06,
        )
    )

    # Real 6 (BlenderBench - selective scale + ground): Shrink tall monolith by 50% in Z and place a sphere/cylinder topper
    r6_in, r6_gt = root / "r06_scale_and_top_in.glb", root / "r06_scale_and_top_gt.glb"
    b = MeshBuilder()
    b.box(-2.0, -2.0, -0.05, 2.0, 2.0, 0.0, srgb(210, 205, 198))  # floor
    b.box(-0.4, -0.4, 0.0, 0.4, 0.4, 2.4, srgb(120, 125, 130))    # 2.4m tall plinth
    b.write_glb(r6_in)
    b_gt = MeshBuilder()
    b_gt.box(-2.0, -2.0, -0.05, 2.0, 2.0, 0.0, srgb(210, 205, 198))
    b_gt.box(-0.4, -0.4, 0.0, 0.4, 0.4, 1.2, srgb(120, 125, 130))  # scaled to 50% height (1.2m)
    b_gt.cyl((0.0, 0.0, 1.2), (0.0, 0.0, 1.6), 0.25, srgb(215, 175, 65), seg=24)  # gold cylinder topper
    b_gt.write_glb(r6_gt)
    tasks.append(
        BenchTask(
            id="real_halve_plinth_and_add_topper",
            category="blenderbench",
            prompt=(
                "Keep the floor. Cut the height of the central grey rectangular plinth in half (so it stays resting "
                "on the floor with the same footprint, now half as tall), and place a vertical gold cylinder "
                "sRGB(215, 175, 65) of radius 0.25m and height 0.4m centered directly on top of it."
            ),
            input_glb=r6_in,
            target_glb=r6_gt,
            tau=0.09,
        )
    )

    # Real 7 (MeshCoder - partial walls noisy scan): Rotated noisy scan with ONLY 2 walls (open corner room!)
    r7_in, r7_gt = root / "r07_open_corner_scan_in.glb", root / "r07_open_corner_scan_gt.glb"
    rng = np.random.default_rng(77)
    W, D, H, floor_z, theta_deg = 6.0, 5.0, 2.9, -0.8, 37.0
    frame = RoomFrame((-1.5, 2.5), theta_deg, floor_z)
    b_gt = MeshBuilder()
    b_gt.box(0, 0, -0.05, W, D, 0.0, srgb(190, 180, 165))
    b_gt.box(0, 0, H, W, D, H + 0.05, srgb(235, 235, 232))
    b_gt.box(0, D, 0, W, D + 0.1, H, srgb(160, 165, 160))  # only y1 wall
    b_gt.box(-0.1, 0, 0, 0, D, H, srgb(160, 165, 160))     # only x0 wall
    b_gt.write_glb(r7_gt, frame=frame)

    gt_mesh = read_glb(r7_gt, to_z_up=True)
    pts, cols = sample_surface(gt_mesh, n_samples=15000, seed=11)
    noisy_pts = pts + rng.normal(0.0, 0.02, pts.shape)
    floaters = rng.uniform(-14, 14, (300, 3))
    all_pts = np.vstack([noisy_pts, floaters])
    all_cols = np.vstack([cols, np.full((300, 3), 0.5)])
    n3 = (len(all_pts) // 3) * 3
    tris = np.arange(n3, dtype=np.int32).reshape(-1, 3)
    write_glb(r7_in, all_pts[:n3], tris, all_cols[:n3], from_z_up=True, colors_linear=True)
    tasks.append(
        BenchTask(
            id="real_open_corner_room_scan",
            category="meshcoder",
            prompt=(
                "Clean up this noisy, 37-degree rotated partial room scan (only two walls were captured) "
                "into clean aligned architectural surfaces preserving only the walls present in the scan and removing floaters."
            ),
            input_glb=r7_in,
            target_glb=r7_gt,
            tau=0.20,
        )
    )

    # Real 8 (MeshCoder + Augment): Clean up a noisy rotated empty room scan AND place a wooden coffee table in its center!
    r8_in, r8_gt = root / "r08_scan_plus_table_in.glb", root / "r08_scan_plus_table_gt.glb"
    rng8 = np.random.default_rng(88)
    W8, D8, H8, fz8, th8 = 6.0, 4.5, 2.8, -1.0, 18.0
    frame8 = RoomFrame((1.0, -1.0), th8, fz8)
    b_scan = MeshBuilder()
    b_scan.box(0, 0, -0.05, W8, D8, 0.0, srgb(190, 182, 170))
    b_scan.box(0, 0, H8, W8, D8, H8 + 0.05, srgb(235, 235, 232))
    b_scan.box(0, -0.1, 0, W8, 0, H8, srgb(205, 202, 196))
    b_scan.box(0, D8, 0, W8, D8 + 0.1, H8, srgb(205, 202, 196))
    b_scan.box(-0.1, 0, 0, 0, D8, H8, srgb(205, 202, 196))
    b_scan.box(W8, 0, 0, W8 + 0.1, D8, H8, srgb(205, 202, 196))
    # Build noisy input from empty room
    scan_tmp = root / "_r8_empty.glb"
    b_scan.write_glb(scan_tmp, frame=frame8)
    em = read_glb(scan_tmp, to_z_up=True)
    pts8, cols8 = sample_surface(em, n_samples=15000, seed=13)
    all_pts8 = np.vstack([pts8 + rng8.normal(0.0, 0.02, pts8.shape), rng8.uniform(-12, 12, (250, 3))])
    all_cols8 = np.vstack([cols8, np.full((250, 3), 0.5)])
    n8 = (len(all_pts8) // 3) * 3
    write_glb(r8_in, all_pts8[:n8], np.arange(n8, dtype=np.int32).reshape(-1, 3), all_cols8[:n8], from_z_up=True, colors_linear=True)
    scan_tmp.unlink(missing_ok=True)
    # Target: clean room + centered 1.4m x 0.8m x 0.45m dark walnut coffee table aligned to the room!
    b_scan.box(W8 / 2 - 0.7, D8 / 2 - 0.4, 0.40, W8 / 2 + 0.7, D8 / 2 + 0.4, 0.45, srgb(110, 72, 42))
    b_scan.box(W8 / 2 - 0.5, D8 / 2 - 0.25, 0.0, W8 / 2 + 0.5, D8 / 2 + 0.25, 0.40, srgb(55, 45, 38))
    b_scan.write_glb(r8_gt, frame=frame8)
    tasks.append(
        BenchTask(
            id="real_clean_scan_and_add_table",
            category="meshcoder+augment",
            prompt=(
                "Clean up this noisy rotated empty room scan into a clean aligned room, AND place a dark walnut "
                "coffee table (1.4m x 0.8m top at height 0.40..0.45m in sRGB(110, 72, 42), base 1.0m x 0.5m from "
                "z=0..0.40m in sRGB(55, 45, 38)) centered in the room and aligned with the room's walls."
            ),
            input_glb=r8_in,
            target_glb=r8_gt,
            tau=0.20,
        )
    )

    return tasks


def load_suite(suite: str | Path, cache_dir: str | Path) -> tuple[str, list[BenchTask]]:
    """Load a built-in suite ('brush-core', 'brush-hard', 'brush-real') or a custom ``suite.json`` manifest."""
    if str(suite) == "brush-core":
        return "brush-core", generate_builtin_suite(cache_dir)
    if str(suite) == "brush-hard":
        return "brush-hard", generate_hard_suite(cache_dir)
    if str(suite) == "brush-real":
        return "brush-real", generate_real_suite(cache_dir)

    manifest_path = Path(suite).resolve()
    if manifest_path.is_dir():
        manifest_path = manifest_path / "suite.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Benchmark suite manifest not found: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    entries = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
    name = str(raw.get("name") or manifest_path.parent.name) if isinstance(raw, dict) else manifest_path.parent.name

    tasks: list[BenchTask] = []
    for item in entries:
        tasks.append(
            BenchTask(
                id=str(item["id"]),
                prompt=str(item["prompt"]),
                input_glb=(base / item["input_glb"]).resolve(),
                target_glb=(base / item["target_glb"]).resolve(),
                tau=float(item.get("tau", 0.08)),
                category=str(item.get("category", "custom")),
                description=str(item.get("description", "")),
            )
        )
    return name, tasks


# --------------------------------------------------------------------------- runner
def run_benchmark(
    suite: str | Path = "brush-core",
    *,
    provider: BenchProvider = "ollama",
    model: str | None = None,
    openrouter_api_key: str | None = None,
    openrouter_base_url: str | None = None,
    ollama_base_url: str | None = None,
    opencode_bin: str = "opencode",
    timeout_seconds: int = 300,
    reasoning_effort: str | None = None,
    backend: Literal["opencode", "native"] = "opencode",
    vision: bool = False,
    max_turns: int = 5,
    temperature: float = 0.1,
    task_filter: set[str] | None = None,
    work_root: str | Path | None = None,
) -> BenchReport:
    """Run all tasks in ``suite`` and return a scored :class:`BenchReport`."""
    root = Path(work_root).resolve() if work_root else Path(".brush-bench-cache").resolve()
    suite_name, tasks = load_suite(suite, root / "suite")
    if task_filter:
        tasks = [t for t in tasks if t.id in task_filter]

    out_dir = root / "outputs" / f"{provider}_{(model or 'default').replace('/', '_').replace(':', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores: list[TaskScore] = []
    t_all = time.perf_counter()

    resolved_model = model or ("deterministic" if provider == "fastpass" else HarnessConfig(provider=provider).resolved_model)

    for task in tasks:
        pred_glb = out_dir / f"{task.id}.glb"
        if pred_glb.exists():
            pred_glb.unlink()
        t0 = time.perf_counter()
        err: str | None = None

        try:
            if provider == "fastpass":
                fastpass_run_glb(task.input_glb, pred_glb, cfg=FastPassConfig(use_photos=False))
            else:
                cfg = HarnessConfig(
                    provider=provider,
                    model=model,
                    openrouter_api_key=openrouter_api_key,
                    openrouter_base_url=openrouter_base_url or HarnessConfig.openrouter_base_url,
                    ollama_base_url=ollama_base_url,
                    opencode_bin=opencode_bin,
                    timeout_seconds=timeout_seconds,
                    python_executable=sys.executable,
                    reasoning_effort=reasoning_effort,
                    backend=backend,
                    vision=vision,
                    max_turns=max_turns,
                    temperature=temperature,
                )
                res = run_glb_agent(task.input_glb, pred_glb, task.prompt, config=cfg)
                if not res.success and not pred_glb.is_file():
                    err = res.error
        except Exception as exc:
            err = str(exc)

        elapsed = time.perf_counter() - t0
        if err and not pred_glb.is_file():
            scores.append(
                TaskScore(
                    task_id=task.id,
                    category=task.category,
                    valid=False,
                    score=0.0,
                    surface_f1=0.0,
                    precision=0.0,
                    recall=0.0,
                    chamfer_m=float("inf"),
                    bbox_iou=0.0,
                    color_score=0.0,
                    elapsed_s=round(elapsed, 2),
                    error=err,
                )
            )
        else:
            scores.append(
                score_glb(
                    pred_glb,
                    task.target_glb,
                    task_id=task.id,
                    category=task.category,
                    tau=task.tau,
                    elapsed_s=elapsed,
                )
            )

    total_elapsed = time.perf_counter() - t_all
    mean_score = float(np.mean([s.score for s in scores])) if scores else 0.0
    valid_rate = float(np.mean([1.0 if s.valid else 0.0 for s in scores])) if scores else 0.0
    pass_rate = float(np.mean([1.0 if (s.valid and s.score >= 70.0) else 0.0 for s in scores])) if scores else 0.0

    return BenchReport(
        suite=suite_name,
        provider=provider,
        model=resolved_model,
        mean_score=round(mean_score, 2),
        pass_rate=round(pass_rate, 4),
        valid_rate=round(valid_rate, 4),
        total_elapsed_s=round(total_elapsed, 2),
        tasks=scores,
    )
