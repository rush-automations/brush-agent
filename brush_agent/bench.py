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
            tau=0.05,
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
            tau=0.06,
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


def load_suite(suite: str | Path, cache_dir: str | Path) -> tuple[str, list[BenchTask]]:
    """Load either the built-in ``brush-core`` suite or a custom ``suite.json`` manifest."""
    if str(suite) == "brush-core":
        return "brush-core", generate_builtin_suite(cache_dir)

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
