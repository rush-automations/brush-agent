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
from pathlib import Path
from typing import Any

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

    # Subsample faces only if mesh is genuinely huge (>45K tris) so 22K-face meshes render 100% solid with zero holes
    f = faces
    if len(f) > 45000:
        idx = np.linspace(0, len(f) - 1, 45000, dtype=np.int32)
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
    with tempfile.TemporaryDirectory(prefix="brush-vjudge-") as tmp:
        sheet_path = Path(render_out) if render_out else (Path(tmp) / f"{task_id}_sheet.png")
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

        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Target prompt: {prompt}\n\nEvaluate the 6-view render sheet strictly."},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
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
    b = MeshBuilder()
    b.box(-0.5, -0.5, 0.0, 0.5, 0.5, 1.0, srgb(185, 185, 185))
    b.write_glb(starter_glb)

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
