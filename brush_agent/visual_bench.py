"""Open-ended visual 3D benchmark (T3Bench-style prompts + GPTEval3D VLM judge).

Unlike coordinate-specified geometric benchmarks (where coarse bounding-box F1 can
reward crude box stacks), this benchmark evaluates real-world open-ended prompts
like *"Generate a realistic oak tree..."* using:

1. A 6-view shaded + surface-normal render sheet (front, right, back, left,
   3/4 isometric RGB, and 3/4 isometric normal map — inspired by GPTEval3D).
2. A multimodal VLM rubric judge (OpenRouter or local Ollama vision model)
   scoring four 0–10 dimensions (MATE-3D / GPTEval3D):
   - ``shape_realism`` (explicitly caps crude primitive stacks at <= 3/10)
   - ``prompt_alignment``
   - ``geometry_quality``
   - ``color_and_detail``
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .builder import MeshBuilder, srgb
from .gen3d import Gen3DConfig, generate_3d_asset, unload_ollama_models
from .glb import inspect_glb, is_valid_glb, linear_to_srgb_u8, read_glb
from .harness import DEFAULT_OLLAMA_MODEL, DEFAULT_OPENROUTER_BASE_URL, HarnessConfig, run_glb_agent
from .native_harness import _chat_completion


@dataclass
class VisualBenchTask:
    id: str
    category: str  # "single_organic" | "single_prop" | "multi_object"
    prompt: str
    target_height_m: float | None = None


T3BENCH_MINI_TASKS: list[VisualBenchTask] = [
    VisualBenchTask(
        id="t3_oak_tree",
        category="single_organic",
        prompt="Generate a realistic oak tree with a sturdy textured trunk, spreading branches, and a full irregular leafy green canopy.",
        target_height_m=3.2,
    ),
    VisualBenchTask(
        id="t3_ceramic_vase",
        category="single_prop",
        prompt="Generate a handcrafted glazed terracotta amphora vase with a flared lip and two curved side handles.",
        target_height_m=0.45,
    ),
    VisualBenchTask(
        id="t3_armchair",
        category="single_prop",
        prompt="Generate a mid-century modern curved lounge armchair with tapered walnut legs and a tufted olive-green cushion.",
        target_height_m=0.85,
    ),
    VisualBenchTask(
        id="t3_golden_retriever",
        category="single_organic",
        prompt="Generate a sitting golden retriever dog with floppy ears, a snout, paws, and a curved tail.",
        target_height_m=0.80,
    ),
    VisualBenchTask(
        id="t3_desk_lamp",
        category="single_prop",
        prompt="Generate a brass swan-neck desk lamp with a heavy circular base and a tapered dome shade.",
        target_height_m=0.50,
    ),
    VisualBenchTask(
        id="t3_bicycle",
        category="single_prop",
        prompt="Generate a vintage city bicycle with two spoked wheels, curved handlebars, a leather saddle, and a tubular frame.",
        target_height_m=1.05,
    ),
    VisualBenchTask(
        id="t3_park_bench_tree",
        category="multi_object",
        prompt="Generate a wooden slatted park bench placed beside a leafy shade tree on a small grassy mound.",
        target_height_m=3.0,
    ),
    VisualBenchTask(
        id="t3_cafe_table_set",
        category="multi_object",
        prompt="Generate a round bistro cafe table with two bentwood chairs and a small ceramic coffee cup on top.",
        target_height_m=0.90,
    ),
]


@dataclass
class VisualJudgeScore:
    task_id: str
    category: str
    prompt: str
    valid: bool
    overall_score: float  # 0..100
    shape_realism: float  # 0..10
    prompt_alignment: float  # 0..10
    geometry_quality: float  # 0..10
    color_and_detail: float  # 0..10
    primitive_stack_detected: bool = False
    critique: str = ""
    elapsed_s: float = 0.0
    vertices: int = 0
    faces: int = 0
    render_path: str | None = None
    error: str | None = None


@dataclass
class VisualBenchReport:
    suite: str
    generator: str
    judge: str
    mean_score: float
    mean_shape_realism: float
    pass_rate: float  # fraction with overall_score >= 60 and not primitive_stack_detected
    total_elapsed_s: float
    tasks: list[VisualJudgeScore] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_markdown(self) -> str:
        lines = [
            f"### Visual Benchmark: `{self.suite}` — `{self.generator}` (Judge: `{self.judge}`)",
            "",
            f"- **Mean visual score**: **{self.mean_score:.1f} / 100**",
            f"- **Mean shape realism**: **{self.mean_shape_realism:.1f} / 10**",
            f"- **Pass rate (≥60 & non-blocky)**: {self.pass_rate * 100:.1f}%",
            f"- **Total time**: {self.total_elapsed_s:.1f}s",
            "",
            "| Task | Category | Score | Shape | Align | Geom | Color | Blocky? | Time (s) | Critique |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for t in self.tasks:
            blk = "YES" if t.primitive_stack_detected else "no"
            crit = (t.critique or t.error or "").replace("|", "/").replace("\n", " ")[:90]
            lines.append(
                f"| `{t.task_id}` | {t.category} | **{t.overall_score:.1f}** | "
                f"{t.shape_realism:.1f} | {t.prompt_alignment:.1f} | {t.geometry_quality:.1f} | "
                f"{t.color_and_detail:.1f} | {blk} | {t.elapsed_s:.1f} | {crit} |"
            )
        return "\n".join(lines)


def _rasterize_view(
    verts: np.ndarray,
    faces: np.ndarray,
    colors_srgb: np.ndarray,
    azim_deg: float,
    elev_deg: float,
    size: int = 320,
    *,
    normal_map: bool = False,
) -> Image.Image:
    """Fast pure-NumPy orthographic shaded triangle renderer (painter's algorithm)."""
    bg = (242, 244, 247) if not normal_map else (28, 30, 36)
    img = Image.new("RGB", (size, size), bg)
    if len(verts) == 0 or len(faces) == 0:
        return img

    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    v = verts - center
    extent = float(np.linalg.norm(v, axis=1).max())
    if extent < 1e-6:
        return img

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Camera basis in Z-up world
    forward = np.array([-math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), -math.sin(el)], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, forward)

    # Project vertices
    px_cam = v @ right
    py_cam = v @ up
    pz_cam = v @ forward  # larger = further away

    scale = (size * 0.42) / extent
    sx = px_cam * scale + size * 0.5
    sy = -py_cam * scale + size * 0.5

    # Subsample faces only if mesh is genuinely huge (>120K tris) so detailed venue meshes render 100% solid
    f = faces
    if len(f) > 120000:
        idx = np.linspace(0, len(f) - 1, 120000, dtype=np.int32)
        f = f[idx]

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fn_len[:, 0] > 1e-12
    f = f[valid]
    fn = fn[valid] / fn_len[valid]

    depths = (pz_cam[f[:, 0]] + pz_cam[f[:, 1]] + pz_cam[f[:, 2]]) / 3.0
    order = np.argsort(-depths)  # back-to-front

    light_dir = np.array([0.35, -0.55, 0.76], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    draw = ImageDraw.Draw(img)
    for idx in order:
        i0, i1, i2 = int(f[idx, 0]), int(f[idx, 1]), int(f[idx, 2])
        n = fn[idx]
        if normal_map:
            # World normal mapped to RGB (GPTEval3D style)
            col = tuple(int(np.clip((0.5 * (c + 1.0)) * 255.0, 0, 255)) for c in n)
        else:
            base = (colors_srgb[i0].astype(np.float64) + colors_srgb[i1] + colors_srgb[i2]) / 3.0
            ndotl = abs(float(np.dot(n, light_dir)))
            shade = 0.42 + 0.58 * ndotl
            col = tuple(int(np.clip(c * shade, 0, 255)) for c in base)
        poly = [(float(sx[i0]), float(sy[i0])), (float(sx[i1]), float(sy[i1])), (float(sx[i2]), float(sy[i2]))]
        draw.polygon(poly, fill=col)

    return img


def render_multiview_sheet(glb_path: str | Path, out_png: str | Path, *, tile_size: int = 320) -> Path:
    """Render a 3x2 GPTEval3D-style multi-view sheet (5 RGB angles + 1 surface normal map)."""
    mesh = read_glb(glb_path, to_z_up=True)
    colors_srgb = linear_to_srgb_u8(mesh.colors)

    views = [
        ("Front", 0.0, 12.0, False),
        ("Right", 90.0, 12.0, False),
        ("Back", 180.0, 12.0, False),
        ("Left", 270.0, 12.0, False),
        ("3/4 Iso", 40.0, 26.0, False),
        ("Normals", 40.0, 26.0, True),
    ]
    sheet = Image.new("RGB", (tile_size * 3, tile_size * 2), (242, 244, 247))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, az, el, is_norm) in enumerate(views):
        tile = _rasterize_view(mesh.vertices, mesh.faces, colors_srgb, az, el, size=tile_size, normal_map=is_norm)
        col = idx % 3
        row = idx // 3
        x0, y0 = col * tile_size, row * tile_size
        sheet.paste(tile, (x0, y0))
        draw.rectangle([x0 + 6, y0 + 6, x0 + 78, y0 + 24], fill=(15, 15, 18))
        draw.text((x0 + 12, y0 + 9), label, fill=(245, 245, 245))

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def _encode_resized_image_data_url(path: Path, max_side: int = 768) -> str:
    """Load an image, downscale preserving aspect ratio if needed, and encode as a JPEG data URL."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _clip_polygon_near(pts_cam: list[np.ndarray], z_near: float = 0.15) -> list[np.ndarray]:
    """Sutherland-Hodgman clip of 3D camera-space polygon against depth >= z_near."""
    if not pts_cam:
        return []
    out: list[np.ndarray] = []
    n = len(pts_cam)
    for i in range(n):
        a = pts_cam[i]
        b = pts_cam[(i + 1) % n]
        a_in = a[2] >= z_near
        b_in = b[2] >= z_near
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            t = (z_near - a[2]) / (b[2] - a[2] - 1e-12)
            out.append(a + t * (b - a))
        elif not a_in and b_in:
            t = (z_near - a[2]) / (b[2] - a[2] - 1e-12)
            out.append(a + t * (b - a))
            out.append(b)
    return out


def _subdivide_large_triangles(
    verts: np.ndarray,
    faces: np.ndarray,
    colors_srgb: np.ndarray,
    max_edge_m: float = 2.0,
    max_rounds: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split oversized architectural triangles (floors/walls/ceilings) so depth sorting stays accurate."""
    v = verts
    f = faces
    c = colors_srgb.astype(np.float32)
    for _ in range(max_rounds):
        if len(f) == 0 or len(f) > 110000:
            break
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        e01 = np.linalg.norm(v1 - v0, axis=1)
        e12 = np.linalg.norm(v2 - v1, axis=1)
        e20 = np.linalg.norm(v0 - v2, axis=1)
        big = np.maximum(np.maximum(e01, e12), e20) > max_edge_m
        if not np.any(big):
            break
        bf = f[big]
        sf = f[~big]
        i0, i1, i2 = bf[:, 0], bf[:, 1], bf[:, 2]
        m01_v = 0.5 * (v[i0] + v[i1])
        m12_v = 0.5 * (v[i1] + v[i2])
        m20_v = 0.5 * (v[i2] + v[i0])
        m01_c = 0.5 * (c[i0] + c[i1])
        m12_c = 0.5 * (c[i1] + c[i2])
        m20_c = 0.5 * (c[i2] + c[i0])
        base = len(v)
        n_b = len(bf)
        v = np.vstack([v, m01_v, m12_v, m20_v])
        c = np.vstack([c, m01_c, m12_c, m20_c])
        j01 = base + np.arange(n_b, dtype=f.dtype)
        j12 = base + n_b + np.arange(n_b, dtype=f.dtype)
        j20 = base + 2 * n_b + np.arange(n_b, dtype=f.dtype)
        new_f = np.vstack(
            [
                np.stack([i0, j01, j20], axis=1),
                np.stack([j01, i1, j12], axis=1),
                np.stack([j20, j12, i2], axis=1),
                np.stack([j01, j12, j20], axis=1),
            ]
        )
        f = np.vstack([sf, new_f]) if len(sf) else new_f
    return v, f, np.clip(c, 0, 255).astype(np.uint8)


def _rasterize_perspective_view(
    verts: np.ndarray,
    faces: np.ndarray,
    colors_srgb: np.ndarray,
    eye: np.ndarray,
    target: np.ndarray,
    fov_deg: float = 68.0,
    size: int = 320,
    *,
    normal_map: bool = False,
) -> Image.Image:
    """Pure-NumPy + PIL Z-up perspective renderer with near-plane clipping."""
    bg = (242, 244, 247) if not normal_map else (28, 30, 36)
    img = Image.new("RGB", (size, size), bg)
    if len(verts) == 0 or len(faces) == 0:
        return img

    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    forward = tgt_v - eye_v
    fn_norm = float(np.linalg.norm(forward))
    if fn_norm < 1e-6:
        return img
    forward /= fn_norm
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, forward)

    z_near = 0.15
    cz_init = (verts - eye_v) @ forward
    in_front_init = (
        (cz_init[faces[:, 0]] >= z_near)
        | (cz_init[faces[:, 1]] >= z_near)
        | (cz_init[faces[:, 2]] >= z_near)
    )
    f_vis = faces[in_front_init]
    if len(f_vis) == 0:
        return img

    v, f, c_srgb = _subdivide_large_triangles(verts, f_vis, colors_srgb, max_edge_m=2.0, max_rounds=3)
    if len(f) > 120000:
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        areas = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        top_n = min(24000, len(f) // 4)
        top_idx = np.argpartition(areas, -top_n)[-top_n:]
        keep = np.zeros(len(f), dtype=bool)
        keep[top_idx] = True
        rem_idx = np.flatnonzero(~keep)
        sample_idx = rem_idx[np.linspace(0, len(rem_idx) - 1, 120000 - len(top_idx), dtype=np.int32)]
        f = f[np.concatenate([top_idx, sample_idx])]

    rel = v - eye_v
    cx = rel @ right
    cy = rel @ up
    cz = rel @ forward  # depth in front of camera
    cam = np.stack([cx, cy, cz], axis=1)

    c0z, c1z, c2z = cz[f[:, 0]], cz[f[:, 1]], cz[f[:, 2]]
    in_front = (c0z >= z_near) | (c1z >= z_near) | (c2z >= z_near)
    f = f[in_front]
    if len(f) == 0:
        return img

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fn_len[:, 0] > 1e-12
    f = f[valid]
    fn = fn[valid] / fn_len[valid]
    if len(f) == 0:
        return img

    depths = (cz[f[:, 0]] + cz[f[:, 1]] + cz[f[:, 2]]) / 3.0
    order = np.argsort(-depths)

    focal = (size * 0.5) / math.tan(math.radians(fov_deg) / 2.0)
    half = size * 0.5
    light_a = np.array([0.25, -0.35, 0.90], dtype=np.float64)
    light_a /= np.linalg.norm(light_a)
    light_b = np.array([-0.40, 0.45, 0.40], dtype=np.float64)
    light_b /= np.linalg.norm(light_b)

    draw = ImageDraw.Draw(img)
    for idx in order:
        i0, i1, i2 = int(f[idx, 0]), int(f[idx, 1]), int(f[idx, 2])
        p0, p1, p2 = cam[i0], cam[i1], cam[i2]
        if p0[2] >= z_near and p1[2] >= z_near and p2[2] >= z_near:
            poly_cam = (p0, p1, p2)
        else:
            clipped = _clip_polygon_near([p0, p1, p2], z_near=z_near)
            if len(clipped) < 3:
                continue
            poly_cam = tuple(clipped)

        pts_2d: list[tuple[float, float]] = []
        any_on_screen = False
        for pt in poly_cam:
            sx = focal * (pt[0] / pt[2]) + half
            sy = -focal * (pt[1] / pt[2]) + half
            if -size * 0.25 <= sx <= size * 1.25 and -size * 0.25 <= sy <= size * 1.25:
                any_on_screen = True
            pts_2d.append((float(sx), float(sy)))
        if not any_on_screen:
            continue

        n = fn[idx]
        if normal_map:
            col = tuple(int(np.clip((0.5 * (val + 1.0)) * 255.0, 0, 255)) for val in n)
        else:
            base = (c_srgb[i0].astype(np.float64) + c_srgb[i1] + c_srgb[i2]) / 3.0
            ndotl = 0.7 * abs(float(np.dot(n, light_a))) + 0.3 * abs(float(np.dot(n, light_b)))
            shade = 0.48 + 0.52 * ndotl
            col = tuple(int(np.clip(val * shade, 0, 255)) for val in base)
        draw.polygon(pts_2d, fill=col)
    return img


def render_interior_sheet(glb_path: str | Path, out_png: str | Path, *, tile_size: int = 320) -> Path:
    """Render a 3x2 interior-perspective + cutaway-plan sheet for architectural rooms/venues."""
    mesh = read_glb(glb_path, to_z_up=True)
    v = mesh.vertices
    f = mesh.faces
    colors_srgb = linear_to_srgb_u8(mesh.colors)
    if len(v) == 0:
        out = Path(out_png)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (tile_size * 3, tile_size * 2), (242, 244, 247)).save(out)
        return out

    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    W = max(1.0, x1 - x0)
    D = max(1.0, y1 - y0)
    H = max(1.0, z1 - z0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    eye_z = z0 + min(1.65, 0.35 * H)
    tgt_z = z0 + min(1.75, 0.38 * H)
    corner_a = (np.array([x0 + 0.15 * W, y0 + 0.15 * D, eye_z]), np.array([cx, cy, tgt_z]))
    corner_b = (np.array([x1 - 0.15 * W, y1 - 0.15 * D, eye_z]), np.array([cx, cy, tgt_z]))
    wide_axis = (
        np.array([cx, y0 + 0.14 * D, z0 + min(1.60, 0.34 * H)]),
        np.array([cx, y0 + 0.72 * D, z0 + min(1.85, 0.42 * H)]),
    )
    high_iso = (
        np.array([x1 - 0.15 * W, y0 + 0.15 * D, z0 + min(3.4, 0.48 * H)]),
        np.array([cx, cy, z0 + min(1.1, 0.25 * H)]),
    )

    cut_z = z0 + min(2.8, 0.60 * H)
    cut_mask = v[f[:, 0], 2] < cut_z
    cut_mask &= v[f[:, 1], 2] < cut_z
    cut_mask &= v[f[:, 2], 2] < cut_z
    cut_faces = f[cut_mask] if int(cut_mask.sum()) >= 10 else f

    tiles: list[tuple[str, Image.Image]] = [
        ("Corner A", _rasterize_perspective_view(v, f, colors_srgb, *corner_a, fov_deg=68.0, size=tile_size)),
        ("Corner B", _rasterize_perspective_view(v, f, colors_srgb, *corner_b, fov_deg=68.0, size=tile_size)),
        ("Wide Axis", _rasterize_perspective_view(v, f, colors_srgb, *wide_axis, fov_deg=72.0, size=tile_size)),
        ("High 3/4", _rasterize_perspective_view(v, f, colors_srgb, *high_iso, fov_deg=66.0, size=tile_size)),
        ("Cutaway Plan", _rasterize_view(v, cut_faces, colors_srgb, 0.0, 88.0, size=tile_size)),
        ("Normals", _rasterize_perspective_view(v, f, colors_srgb, *corner_a, fov_deg=68.0, size=tile_size, normal_map=True)),
    ]

    sheet = Image.new("RGB", (tile_size * 3, tile_size * 2), (242, 244, 247))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, tile) in enumerate(tiles):
        col = idx % 3
        row = idx // 3
        px0, py0 = col * tile_size, row * tile_size
        sheet.paste(tile, (px0, py0))
        draw.rectangle([px0 + 6, py0 + 6, px0 + 96, py0 + 24], fill=(15, 15, 18))
        draw.text((px0 + 12, py0 + 9), label, fill=(245, 245, 245))

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


_JUDGE_SYSTEM_PROMPT = """You are a strict, human-aligned 3D asset evaluator following GPTEval3D and MATE-3D standards.
You are shown a 6-view render sheet (Front, Right, Back, Left, 3/4 Iso RGB, and 3/4 Iso Surface Normals) of a generated 3D mesh, along with the target text prompt.

Score the 3D mesh strictly on four 0–10 scales:
1. `shape_realism` (0–10): Does the silhouette and 3D form genuinely resemble a realistic version of the requested object?
   CRITICAL RULE: If the asset looks like crude kindergarten stacked primitives (e.g. a cylinder topped by a sphere for a tree, or plain boxes for a dog/chair/car), set `primitive_stack_detected: true` and cap `shape_realism` at <= 3.0.
2. `prompt_alignment` (0–10): Are all requested parts/details present and coherent from all angles?
3. `geometry_quality` (0–10): Smooth organic curvature or crisp intentional bevels, clean joins, no floating fragments or severe artifacts in the Normal map.
4. `color_and_detail` (0–10): Believable multi-tone vertex coloring and recognizable secondary detail.

Reply ONLY with valid JSON matching this schema:
{
  "shape_realism": 0.0,
  "prompt_alignment": 0.0,
  "geometry_quality": 0.0,
  "color_and_detail": 0.0,
  "primitive_stack_detected": false,
  "critique": "1-2 concise sentences explaining the visual quality and main flaw."
}
"""


_REF_JUDGE_SYSTEM_PROMPT = """You are a strict, human-aligned 3D architectural and scene evaluator.
You are shown the target reference photo(s) followed by a 6-view render sheet of the generated 3D scene (Corner A, Corner B, Wide Axis, High 3/4, Cutaway Plan, and Interior Normals), plus the target prompt.

IMPORTANT RENDER CONTEXT: The 3D model is a flat-shaded, vertex-colored GLB (`COLOR_0`, no image textures, no raytraced lighting/shadows, and NO alpha transparency — glass curtain walls are modeled as open mullion frames). Judge architectural geometry, proportions, spatial layout, furniture craft, and vertex-color palette fairly for a vertex-colored 3D mesh rather than expecting photorealistic textures or raytracing.

Compare the generated 3D scene directly against the reference photo(s):
1. `shape_realism` (0–10): Do the room scale, ceiling height, architectural framing (windows/mullions, coffered/beamed ceilings, arches, columns, chandeliers, drapery), and furniture silhouettes realistically match the reference photos? Heavily penalize solid opaque walls/boxes obstructing the interior views. Set `primitive_stack_detected: true` (and cap `shape_realism <= 3.0`) ONLY when the room/furniture is literally bare boxes lacking recognizable architectural features (arches/beams/coffers/windows/chandeliers/tables/chairs).
2. `prompt_alignment` (0–10): Are the key venue features, furniture layout (round banquet tables, open-frame chairs, linens, floral centerpieces, dance floor / head table / stage), and spatial proportions faithful to the photos?
3. `geometry_quality` (0–10): Clean architectural joins, smooth rounded/lathed/tubular furniture and chandeliers, no z-fighting, obstructing interior slabs, floating fragments, or broken geometry.
4. `color_and_detail` (0–10): Do the vertex colors, material contrast (walls, ceiling, flooring, wood, linens, warm gold/floral accents), and lighting mood match the reference photos?

Reply ONLY with valid JSON matching this schema:
{
  "shape_realism": 0.0,
  "prompt_alignment": 0.0,
  "geometry_quality": 0.0,
  "color_and_detail": 0.0,
  "primitive_stack_detected": false,
  "critique": "2-3 concrete sentences naming what matches the reference photos and the most important missing details or color/proportion mismatches to fix next."
}
"""


def _extract_json_obj(text: str) -> dict[str, Any]:
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError(f"Judge did not return JSON: {text[:200]}")
    return json.loads(m.group(0))


def judge_glb_visual(
    glb_path: str | Path,
    prompt: str,
    *,
    task_id: str = "custom",
    category: str = "single",
    judge_provider: str = "openrouter",
    judge_model: str = "google/gemini-2.5-flash",
    api_key: str | None = None,
    ollama_base_url: str | None = None,
    render_out: str | Path | None = None,
    elapsed_s: float = 0.0,
    reference_images: Sequence[str | Path] | None = None,
    interior: bool = False,
    skip_render: bool = False,
) -> VisualJudgeScore:
    """Render a 6-view sheet of ``glb_path`` and grade it with a multimodal VLM judge."""
    p = Path(glb_path)
    if not p.is_file() or not is_valid_glb(p):
        return VisualJudgeScore(
            task_id=task_id,
            category=category,
            prompt=prompt,
            valid=False,
            overall_score=0.0,
            shape_realism=0.0,
            prompt_alignment=0.0,
            geometry_quality=0.0,
            color_and_detail=0.0,
            elapsed_s=elapsed_s,
            error="Invalid or missing GLB",
        )

    stats = inspect_glb(p)
    ref_paths = [Path(r) for r in (reference_images or []) if Path(r).is_file()]
    with tempfile.TemporaryDirectory(prefix="brush-vjudge-") as tmp:
        sheet_path = Path(render_out) if render_out else (Path(tmp) / f"{task_id}_sheet.png")
        if not (skip_render and sheet_path.is_file()):
            if interior:
                render_interior_sheet(p, sheet_path, tile_size=320)
            else:
                render_multiview_sheet(p, sheet_path, tile_size=320)
        b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        data_url = f"data:image/png;base64,{b64}"

        if judge_provider == "openrouter":
            key = (api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
            if not key:
                raise ValueError("OPENROUTER_API_KEY is required when judge_provider='openrouter'")
            base_url = DEFAULT_OPENROUTER_BASE_URL
        elif judge_provider == "ollama":
            key = "ollama"
            host = (ollama_base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
            if not host.startswith(("http://", "https://")):
                host = f"http://{host}"
            base_url = host if host.endswith("/v1") else f"{host}/v1"
        else:
            raise ValueError(f"Unsupported judge_provider: {judge_provider}")

        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Target prompt: {prompt}\n\n"
                    + (
                        "First image(s): target reference photo(s). Final image: 6-view render sheet of the generated 3D GLB. Compare them strictly."
                        if ref_paths
                        else "Evaluate the 6-view render sheet strictly."
                    )
                ),
            }
        ]
        for rp in ref_paths:
            user_parts.append({"type": "image_url", "image_url": {"url": _encode_resized_image_data_url(rp, max_side=512)}})
        user_parts.append({"type": "image_url", "image_url": {"url": data_url}})

        messages = [
            {"role": "system", "content": _REF_JUDGE_SYSTEM_PROMPT if ref_paths else _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_parts},
        ]
        resp = _chat_completion(
            base_url,
            key,
            judge_model,
            messages,
            temperature=0.0,
            max_tokens=512,
            reasoning_effort="none" if judge_provider == "ollama" else None,
            timeout=120,
        )
        content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        parsed = _extract_json_obj(content)

        sr = float(np.clip(float(parsed.get("shape_realism", 0.0)), 0.0, 10.0))
        pa = float(np.clip(float(parsed.get("prompt_alignment", 0.0)), 0.0, 10.0))
        gq = float(np.clip(float(parsed.get("geometry_quality", 0.0)), 0.0, 10.0))
        cd = float(np.clip(float(parsed.get("color_and_detail", 0.0)), 0.0, 10.0))
        blocky = bool(parsed.get("primitive_stack_detected", False))
        if blocky:
            sr = min(sr, 3.0)
        overall = round((0.40 * sr + 0.25 * pa + 0.20 * gq + 0.15 * cd) * 10.0, 1)

        return VisualJudgeScore(
            task_id=task_id,
            category=category,
            prompt=prompt,
            valid=True,
            overall_score=overall,
            shape_realism=round(sr, 1),
            prompt_alignment=round(pa, 1),
            geometry_quality=round(gq, 1),
            color_and_detail=round(cd, 1),
            primitive_stack_detected=blocky,
            critique=str(parsed.get("critique") or "").strip(),
            elapsed_s=round(elapsed_s, 2),
            vertices=int(stats["vertices"]),
            faces=int(stats["faces"]),
            render_path=str(render_out) if render_out else None,
        )


def write_starter_cube(path: Path) -> None:
    """Write the neutral 1 m input used for text-to-GLB tasks."""
    b = MeshBuilder()
    b.box(-0.5, -0.5, 0.0, 0.5, 0.5, 1.0, srgb(185, 185, 185))
    b.write_glb(path)


def run_visual_benchmark(
    *,
    mode: str = "ollama",  # "ollama" | "openrouter" | "gen3d"
    model: str | None = None,
    enabled_tools: list[str] | None = None,
    judge_provider: str = "ollama",
    judge_model: str = DEFAULT_OLLAMA_MODEL,
    api_key: str | None = None,
    task_filter: list[str] | None = None,
    out_dir: str | Path | None = None,
    reasoning_effort: str | None = "none",
) -> VisualBenchReport:
    """Run the T3Bench-mini open-ended visual shape benchmark and grade with a VLM judge."""
    tasks = list(T3BENCH_MINI_TASKS)
    if task_filter:
        wanted = set(task_filter)
        tasks = [t for t in tasks if t.id in wanted]

    work_root = Path(out_dir).resolve() if out_dir else Path(tempfile.mkdtemp(prefix="brush-vbench-"))
    work_root.mkdir(parents=True, exist_ok=True)

    # Starter neutral 1m cube input for LLM agent tasks
    starter_glb = work_root / "_starter.glb"
    write_starter_cube(starter_glb)

    results: list[VisualJudgeScore] = []
    t_all = time.perf_counter()

    # Generate all meshes first (especially important when mode='gen3d' + local judge so VRAM swaps once, not per task!)
    generated_paths: list[tuple[VisualBenchTask, Path, float, str | None]] = []
    for task in tasks:
        out_glb = work_root / f"{task.id}.glb"
        t0 = time.perf_counter()
        err: str | None = None
        try:
            if mode == "gen3d":
                generate_3d_asset(task.prompt, out_glb, height_m=task.target_height_m, config=Gen3DConfig())
            else:
                cfg = HarnessConfig(
                    provider=mode,  # type: ignore[arg-type]
                    model=model,
                    openrouter_api_key=api_key,
                    backend="native",
                    reasoning_effort=reasoning_effort,
                    temperature=0.0,
                    max_turns=3,
                    timeout_seconds=240,
                    enabled_tools=enabled_tools,
                )
                res = run_glb_agent(starter_glb, out_glb, task.prompt, config=cfg)
                if not res.success:
                    err = res.error or "Agent failed"
        except Exception as exc:
            err = str(exc)
        generated_paths.append((task, out_glb, time.perf_counter() - t0, err))

    # If we used a local 3D generator, VRAM is already 100% free; now run VLM judge over all renders
    for task, out_glb, dt, err in generated_paths:
        if err or not out_glb.is_file():
            results.append(
                VisualJudgeScore(
                    task_id=task.id,
                    category=task.category,
                    prompt=task.prompt,
                    valid=False,
                    overall_score=0.0,
                    shape_realism=0.0,
                    prompt_alignment=0.0,
                    geometry_quality=0.0,
                    color_and_detail=0.0,
                    elapsed_s=round(dt, 2),
                    error=err or "Output GLB missing",
                )
            )
            continue
        render_png = work_root / f"{task.id}_sheet.png"
        score = judge_glb_visual(
            out_glb,
            task.prompt,
            task_id=task.id,
            category=task.category,
            judge_provider=judge_provider,
            judge_model=judge_model,
            api_key=api_key,
            render_out=render_png,
            elapsed_s=dt,
        )
        results.append(score)

    if mode == "gen3d" and judge_provider == "ollama":
        unload_ollama_models()

    total_s = time.perf_counter() - t_all
    n = max(1, len(results))
    mean_score = sum(r.overall_score for r in results) / n
    mean_sr = sum(r.shape_realism for r in results) / n
    pass_rate = sum(1 for r in results if r.valid and r.overall_score >= 60.0 and not r.primitive_stack_detected) / n
    gen_label = "local/hunyuan3d-2mini" if mode == "gen3d" else f"{mode}/{model or 'default'}"

    return VisualBenchReport(
        suite="t3bench-mini",
        generator=gen_label,
        judge=f"{judge_provider}/{judge_model}",
        mean_score=round(mean_score, 2),
        mean_shape_realism=round(mean_sr, 2),
        pass_rate=round(pass_rate, 3),
        total_elapsed_s=round(total_s, 2),
        tasks=results,
    )
