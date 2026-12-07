"""Lean, multimodal, self-verifying native Python GLB -> GLB agent harness.

Designed specifically for local Ollama models (such as Prism ML's ``bonsai-2``) as well as
OpenRouter models:
  - ~750-token high-signal system prompt (vs ~13K tokens in general coding CLIs)
  - Direct control over Ollama serving parameters (``reasoning_effort``, ``temperature``,
    ``num_ctx``) and localhost proxy bypass
  - Pre-computed scene & connected-component analysis injected on Turn 1
  - Fenced ```python``` code-as-action execution with automatic traceback repair
  - Automatic post-run GLB verification (exact bounds, component breakdown, and optional
    2x2 orthographic preview PNG fed back to vision-capable models like ``bonsai-2``)
"""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .glb import inspect_components, inspect_glb, inspect_point_cloud, is_valid_glb, render_preview

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_UNCLOSED_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)
_PEP723_RE = re.compile(r"^#\s*///\s*script\b", re.MULTILINE)

AVAILABLE_TOOLS: list[dict[str, Any]] = [
    {
        "id": "mesh_builder",
        "name": "MeshBuilder",
        "description": "Curved & architectural primitives (rounded_box, lathe, tube, loft, sphere, capsule, torus, box, cyl, slats) with automatic +Z-up to +Y-up GLB export.",
        "default": True,
    },
    {
        "id": "edit_ops",
        "name": "Edit Ops",
        "description": "MeshBuilder.from_glb, delete_box, transform_box, duplicate_box, and delete_where for surgical in-place edits.",
        "default": True,
    },
    {
        "id": "modifiers",
        "name": "Geometry Modifiers & SDF",
        "description": "Proportional soft-deform (deform_region), bend, taper, twist, subdivide_smooth (Taubin), recolor_region, mirror, and smooth-blended SDF sculpting.",
        "default": True,
    },
    {
        "id": "scene_inspect",
        "name": "Scene Inspector",
        "description": "Pre-computed component & height-slice JSON report plus slice_clusters, inspect_components, ransac_lines, and RoomFrame.",
        "default": True,
    },
    {
        "id": "fastpass",
        "name": "Fast Pass",
        "description": "Deterministic <1s room scan reconstruction (fastpass.run_glb & fastpass.build_room_builder).",
        "default": True,
    },
    {
        "id": "gen3d",
        "name": "3D Asset Gen",
        "description": "Local Hunyuan3D-2mini sculpted asset generation (automatically unloads Ollama VRAM first so both never run simultaneously).",
        "default": False,
    },
    {
        "id": "vision",
        "name": "Visual Verifier & Rollback",
        "description": "Closed-loop 6-view RGB + Surface Normal rendering, VLM critique, visual memory, and automatic rollback to the highest-scoring checkpoint.",
        "default": False,
    },
]

DEFAULT_ENABLED_TOOLS: tuple[str, ...] = ("mesh_builder", "edit_ops", "modifiers", "scene_inspect", "fastpass")


def build_native_system_prompt(enabled_tools: set[str]) -> str:
    """Assemble the system prompt from the base Python + uv container plus selected custom tools."""
    has_ba = bool(enabled_tools & {"mesh_builder", "edit_ops", "modifiers", "scene_inspect", "fastpass", "gen3d"})
    has_builder = "mesh_builder" in enabled_tools
    has_edit = "edit_ops" in enabled_tools
    has_modifiers = "modifiers" in enabled_tools
    has_inspect = "scene_inspect" in enabled_tools
    has_fastpass = "fastpass" in enabled_tools
    has_gen3d = "gen3d" in enabled_tools

    if not has_ba:
        return """You are a precise 3D geometry coding agent running in a base Python + `uv` environment.
Your job is to read `./input.glb` and write `./output.glb`.

## Brush GLB Format Contract
- Input `./input.glb` and output `./output.glb` are binary glTF 2.0 (`.glb`) triangulated meshes in right-handed **+Y up** coordinates (`x` = right, `y` = height above floor, `z` = depth), units in meters.
- **Vertex colors ONLY** (no UV image textures — Brush discards UV textures and renders per-vertex sRGB `COLOR_0` only).
- Make sure `./output.glb` has valid triangle faces and vertex colors (`visual.vertex_colors` in `trimesh`, or `COLOR_0` attribute in glTF).

## Python & `uv` Environment
- `numpy`, `trimesh`, and `PIL` (`Pillow`) are pre-installed.
- You can use **any third-party Python library on PyPI** via `uv` by adding PEP 723 inline script metadata at the top of your script (the harness automatically runs scripts with `# /// script` via `uv run`):
```python
# /// script
# dependencies = ["trimesh", "numpy", "scipy"]
# ///
```
- You can inspect `./input.glb` directly in Python (e.g. `trimesh.load("input.glb", force="mesh")`) and write `./output.glb` via `mesh.export("output.glb")`.

## Visual Craft & Realism
- Unless the user explicitly asks for simple cubes/boxes, avoid blocky primitive stacks: build smooth curved silhouettes, revolved/lathed profiles, swept tubes, beveled edges, and layered multi-tone vertex colors across distinct parts.

## How to respond
- Always output a single complete, self-contained ```python``` code block that writes `./output.glb`.
- After execution, you will receive basic verification stats of `./output.glb` (vertex/face counts and +Y-up bounds).
- If everything matches the user request, reply with `DONE` followed by a 1-sentence summary (with NO code block).
- If anything fails or looks off, output a corrected ```python``` block.
"""

    sections: list[str] = [
        "You are a precise 3D geometry coding agent. You read `./input.glb` and write `./output.glb` using Python and `brush_agent`.",
        """## Coordinate & Color Contract
- `brush_agent` (`import brush_agent as ba`) is already installed in this Python environment and operates in right-handed **+Z up** meters (`x` = width/right, `y` = depth, `z` = height above floor).
- `b.write_glb("output.glb")` automatically converts +Z up to Brush's +Y up binary GLB with sRGB vertex colors (`COLOR_0`).
- **Vertex colors ONLY** (no UV textures). Always pass colors via `ba.srgb(r, g, b)` with 0-255 integers.
- `numpy`, `trimesh`, `PIL`, and `brush_agent` are pre-installed — do NOT add `# /// script` headers when using `brush_agent`.""",
    ]

    api_lines: list[str] = ["## Enabled `brush_agent` Tools"]
    if has_builder:
        api_lines.extend(
            [
                "- `b = ba.MeshBuilder()` — start an **empty** mesh (USE THIS when replacing, resizing, or duplicating the input object so the old input geometry is NOT left behind!).",
                "- `b.box(x0, y0, z0, x1, y1, z1, ba.srgb(r, g, b))` — sharp axis-aligned box (best for architectural walls, floors, slabs, or when exact box geometry is requested).",
                "- `b.rounded_box(x0, y0, z0, x1, y1, z1, r=0.03, color=...)` — **smooth beveled/rounded box** (prefer this over `box` for cushions, tabletops, sofa seats, armrests, pillows, electronics, and furniture!).",
                "- `b.sphere(center, r, color, seg=24, rings=16, scale_xyz=(1,1,1))` — smooth sphere / ellipsoid (globes, lamps, foliage, knobs, organic domes).",
                "- `b.capsule(a, b, r, color, seg=20)` — cylinder with hemispherical endcaps (rounded legs, handles, bars, armrests).",
                "- `b.lathe(profile_rz, center=(x,y,z), color=..., seg=32)` — **smooth surface of revolution** from `[(radius, z), ...]` pairs (vases, bowls, mugs, lamp shades, ceramic planters, turned wooden legs, stools, bottles).",
                "- `b.tube(points, radius, color, seg=16, closed=False)` — **smooth swept curved tube** along any 3D polyline `[(x,y,z), ...]` (bent tubular chair frames, swan-neck lamps, faucets, handles, archways, stems, railings).",
                "- `b.loft(sections, color)` — smooth lofted surface connecting 3D cross-section rings (sculpted chair backs, curved shells, organic shapes).",
                "- `b.torus(center, normal, r_major, r_minor, color, seg=32, tube_seg=16)` — smooth torus/ring.",
                "- `b.obox(center, ax, ay, az, hx, hy, hz, color)` — oriented box.",
                "- `b.cyl(a, b, r, color, seg=24, r2=None)` — cylinder or tapered cone frustum from 3D point `a` to `b`.",
                "- `b.bar(a, b, width, depth, color)` — rectangular bar from 3D point `a` to `b`.",
                "- `b.ring(center, normal, r_in, r_out, depth, color)` — flat annulus/ring.",
                "- `b.disc(center, normal, r, color)` — single-sided disc.",
                "- `b.quad(corners, color)` — polygon from 3+ corners.",
                "- `b.tiled_floor(x0, x1, y0, y1, tile=(1.2, 0.6), color=...)` — tiled floor.",
                "- `b.slats(start, end, at, z0, z1, along=\"x\", facing=-1, pitch=0.08, radius=0.025, color=...)` — vertical half-round wood slats.",
                "- `b.add_build123d(part, color, offset=(x, y, z), scale_factor=1.0)` — tessellate a `build123d` B-rep shape if installed.",
                "- `b.write_glb(\"output.glb\")` — export final GLB.",
            ]
        )
    if has_edit:
        api_lines.extend(
            [
                "- `b = ba.MeshBuilder.from_glb(\"input.glb\")` — load existing `input.glb` in Z-up meters (USE THIS ONLY when asked to **keep** existing geometry like a floor/wall while removing clutter or adding furniture).",
                "- `b.delete_box(x0, y0, z0, x1, y1, z1, pad=0.01)` — delete only vertices inside a specific Z-up bounding box.",
                "- `b.transform_box(x0, y0, z0, x1, y1, z1, translate=(dx,dy,dz), rotate_z_deg=0, scale_xyz=(sx,sy,sz), color=None)` — move, rotate around XY center, scale around bottom-center, and/or recolor an existing sub-object in place.",
                "- `b.duplicate_box(x0, y0, z0, x1, y1, z1, translate=(dx,dy,dz), rotate_z_deg=0, scale_xyz=(1,1,1), color=None)` — duplicate an existing sub-object with offset/rotation/color.",
                "- `b.delete_where(lambda x, y, z: ...)` — delete vertices matching a Z-up predicate.",
            ]
        )
        if not has_builder:
            api_lines.append("- `b.write_glb(\"output.glb\")` — export final GLB.")
    if has_modifiers:
        api_lines.extend(
            [
                "- `b.deform_region(center, radius, translate=(dx,dy,dz), scale_xyz=(sx,sy,sz), rotate_deg=(rx,ry,rz), falloff=\"smooth\")` — **Blender-style proportional soft-deformation**: smoothly reshape parts of any fused/generated/scanned mesh (widen a canopy, tilt a backrest, pull a handle) without tearing seams!",
                "- `b.bend(angle_deg, axis=\"z\", bend_dir=\"x\", z_range=None)`, `b.taper(scale_bottom, scale_top, axis=\"z\", z_range=None)`, `b.twist(angle_deg, axis=\"z\", z_range=None)` — smooth global or height-banded bending, tapering, and twisting modifiers.",
                "- `b.subdivide_smooth(iterations=1, taubin_steps=3)` — triangle subdivision + volume-preserving Taubin smoothing.",
                "- `b.recolor_region(color, center=None, radius=None, z_range=None, box=None, strength=1.0)` — smoothly recolor or tint a region of any mesh.",
                "- `b.mirror(axis=\"x\", merge=True)` — mirror symmetric geometry across an axis plane.",
                "- `b.sdf_sculpt(sdf_fn, bounds_min, bounds_max, color, resolution=44)` + `ba.sdf_sphere`, `ba.sdf_box`, `ba.sdf_capsule`, `ba.sdf_torus`, `ba.sdf_smooth_union`, `ba.sdf_smooth_subtract` — **smooth-blended organic CSG sculpting** with zero primitive seams!",
            ]
        )
    if has_inspect:
        api_lines.append(
            "- `ba.slice_clusters(xyz, z0, z1)` — returns connected XY bounding-box clusters (`x0, x1, y0, y1, z0, z1, count`) within any height band `[z0, z1]` of a point cloud (`xyz, rgb = ba.load_glb_points(\"input.glb\")`). Use this (or the pre-computed `height_slices` in the input JSON) to reconstruct ANY 3D object from a point cloud with exact measured bounds."
        )
    if has_fastpass:
        api_lines.extend(
            [
                "- `ba.fastpass.run_glb(\"input.glb\", \"output.glb\", report_path=\"scene.json\")` — room reconstruction **ONLY** when `is_room_scale: true` AND the user asks to clean up a room scan.",
                "- `scene, b = ba.fastpass.build_room_builder(\"input.glb\")` — use **ONLY** when `is_room_scale: true` AND the user wants to clean up a room scan AND add furniture aligned to the walls (`scene.extent` gives `(x0, x1, y0, y1)` in room coords, export via `b.write_glb(\"output.glb\", frame=scene.room_frame)`). **NEVER** call `fastpass` on single objects or clean edits.",
            ]
        )
    if has_gen3d:
        api_lines.extend(
            [
                "- **`ba.generate_3d_asset(prompt, out_path=\"asset.glb\", height_m=...)`** — **PRIMARY TOOL for realistic 3D objects** (runs local `Hunyuan3D-2mini` and auto-manages GPU VRAM). **MANDATORY**: Whenever the request includes ANY organic, sculpted, or complex hero object (trees, plants, animals, chairs, benches, sofas, vases, lamps, vehicles, props), you **MUST** generate each hero object with `ba.generate_3d_asset(...)` and place it via `b.add_glb(...)` — **NEVER** approximate trees, animals, benches, or sculpted furniture with `sphere`/`cyl`/`box` stacks!",
                "- `b.add_glb(\"asset.glb\", offset=(x, y, z), rotate_z_deg=0, scale_xyz=1.0, ground_z=0.0)` — place, rotate, scale, and ground a generated GLB inside your scene. Example:\n  ```python\n  ba.generate_3d_asset(\"realistic leafy oak tree with sturdy trunk\", \"tree.glb\", height_m=2.8)\n  ba.generate_3d_asset(\"wooden slatted park bench with cast iron legs\", \"bench.glb\", height_m=0.85)\n  b = ba.MeshBuilder()\n  b.sphere((0, 0, -0.35), 2.4, ba.srgb(88, 132, 68), scale_xyz=(1.0, 1.0, 0.22))\n  b.add_glb(\"tree.glb\", offset=(-0.9, 0.2, 0.0), ground_z=0.05)\n  b.add_glb(\"bench.glb\", offset=(0.95, -0.1, 0.0), rotate_z_deg=-15, ground_z=0.05)\n  b.write_glb(\"output.glb\")\n  ```",
            ]
        )
        if not has_builder and not has_edit:
            api_lines.append("- `b = ba.MeshBuilder()` and `b.write_glb(\"output.glb\")` — compose and export final GLB.")
    sections.append("\n".join(api_lines))

    sections.append(
        """## Visual craft & realism
- Unless the user explicitly asks for simple cubes/boxes or exact box coordinates, **avoid blocky primitive stacks** when creating objects or furniture: use smooth curves, beveled edges, revolved silhouettes, swept tubes, high-segment cylinders (`seg=28`), and subtle multi-tone vertex colors across distinct parts."""
    )
    sections.append(
        """## How to respond
- Always output a single complete, self-contained ```python``` code block that writes `./output.glb` right away.
- Keep scripts short, clean, and exact to every requested dimension, coordinate, and RGB color.
- After execution, you will receive the exact verification stats of `./output.glb` (and optionally a 2x2 preview image).
- If every number and requirement matches the user request, reply with `DONE` followed by a 1-sentence summary (with NO code block).
- If anything is off, output a corrected ```python``` block."""
    )
    return "\n\n".join(sections) + "\n"


NATIVE_SYSTEM_PROMPT = build_native_system_prompt(set(DEFAULT_ENABLED_TOOLS))


def _extract_python_code(text: str) -> str | None:
    matches = _PY_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    matches = _ANY_BLOCK_RE.findall(text)
    if matches:
        candidate = matches[-1].strip()
        if "import " in candidate or "write_glb" in candidate or "MeshBuilder" in candidate:
            return candidate
    unclosed = _UNCLOSED_BLOCK_RE.search(text)
    if unclosed:
        candidate = unclosed.group(1).strip()
        if "write_glb" in candidate:
            try:
                ast.parse(candidate)
                return candidate
            except SyntaxError:
                pass
    return None


def _encode_image_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _compact_messages_for_llm(
    messages: list[dict[str, Any]],
    keep_last_images: int = 1,
    keep_last_scripts: int = 2,
) -> list[dict[str, Any]]:
    """Keep system (0) and Turn 1 reference prompt (1); compact older verification images and long scripts."""
    if len(messages) <= 2:
        return messages
    img_user_indices = [
        idx
        for idx in range(2, len(messages))
        if messages[idx].get("role") == "user"
        and isinstance(messages[idx].get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in messages[idx]["content"])
    ]
    drop_images = (
        set(img_user_indices[:-keep_last_images])
        if keep_last_images > 0 and len(img_user_indices) > keep_last_images
        else (set(img_user_indices) if keep_last_images <= 0 else set())
    )
    asst_indices = [
        idx
        for idx in range(2, len(messages))
        if messages[idx].get("role") == "assistant"
        and isinstance(messages[idx].get("content"), str)
        and len(messages[idx]["content"]) > 1200
    ]
    drop_scripts = (
        set(asst_indices[:-keep_last_scripts])
        if keep_last_scripts > 0 and len(asst_indices) > keep_last_scripts
        else (set(asst_indices) if keep_last_scripts <= 0 else set())
    )

    compacted: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if idx in drop_images:
            text_parts = [p for p in msg["content"] if not (isinstance(p, dict) and p.get("type") == "image_url")]
            text_parts.append({"type": "text", "text": "[earlier render omitted]"})
            compacted.append({**msg, "content": text_parts})
        elif idx in drop_scripts:
            compacted.append(
                {
                    **msg,
                    "content": "[Earlier pass script omitted; build upon your latest script and critique below.]",
                }
            )
        else:
            compacted.append(msg)
    return compacted


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
    timeout: int = 120,
    on_delta: Callable[[str, str], None] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if tools:
        if on_delta is not None:
            raise ValueError("Tool calls require a non-streaming completion")
        payload["tools"] = tools
    if on_delta is not None:
        payload["stream"] = True

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if "openrouter.ai" in url:
        headers["HTTP-Referer"] = "https://brush-reality-capture.com"
        headers["X-Title"] = "brush-agent"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

    # Bypass system HTTP_PROXY for localhost/127.0.0.1 (crucial for local Ollama inside sandboxes)
    host = (urlparse(url).hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()

    with opener.open(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if on_delta is None or "text/event-stream" not in ctype:
            data = json.loads(resp.read().decode("utf-8"))
            if on_delta is not None:
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                txt = str(msg.get("content") or "")
                if txt:
                    on_delta("content", txt)
            return data

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: Any = None
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            try:
                chunk = json.loads(chunk_str)
            except ValueError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            r_piece = delta.get("reasoning") or delta.get("reasoning_content")
            if isinstance(r_piece, str) and r_piece:
                reasoning_parts.append(r_piece)
                on_delta("reasoning", r_piece)
            c_piece = delta.get("content")
            if isinstance(c_piece, str) and c_piece:
                content_parts.append(c_piece)
                on_delta("content", c_piece)

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "".join(content_parts),
                        "reasoning": "".join(reasoning_parts) if reasoning_parts else None,
                    }
                }
            ],
            "usage": usage,
        }


def _format_scene_report(glb_path: Path, label: str, *, include_slices: bool = True) -> str:
    stats = inspect_glb(glb_path)
    comps = inspect_components(glb_path, max_components=12)
    payload: dict[str, Any] = {
        "file": label,
        "vertices": stats["vertices"],
        "faces": stats["faces"],
        "bounds_z_up": stats["bounds_z_up"],
        "size_m": stats["size_m"],
        "median_rgb_srgb": stats.get("median_rgb_srgb"),
    }
    if comps:
        payload["components"] = comps
    elif include_slices and stats["vertices"] >= 500:
        pc = inspect_point_cloud(glb_path, n_slices=8)
        payload["point_cloud_profile"] = pc
        if pc.get("is_room_scale"):
            payload["room_scan_hint"] = (
                "Room-scale noisy point cloud detected; if asked to clean up a room scan, use "
                "ba.fastpass.run_glb('input.glb', 'output.glb') or ba.fastpass.build_room_builder('input.glb')."
            )
    return json.dumps(payload, indent=2)


def _format_basic_report(glb_path: Path, label: str, *, y_up: bool = True) -> str:
    stats = inspect_glb(glb_path)
    payload: dict[str, Any] = {
        "file": label,
        "vertices": stats["vertices"],
        "faces": stats["faces"],
        "bytes": glb_path.stat().st_size,
    }
    if y_up:
        bz = stats["bounds_z_up"]
        # Convert Z-up (x, y, z) back to Brush Y-up (x, z, -y)
        payload["bounds_y_up"] = {
            "min": [bz["min"][0], bz["min"][2], -bz["max"][1]],
            "max": [bz["max"][0], bz["max"][2], -bz["min"][1]],
        }
    else:
        payload["bounds_z_up"] = stats["bounds_z_up"]
        payload["size_m"] = stats["size_m"]
    return json.dumps(payload, indent=2)


def run_native_glb_agent(
    input_glb: str | Path,
    output_glb: str | Path,
    prompt: str,
    *,
    config: Any,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> Any:
    """Run the lean native Python GLB -> GLB coding loop against Ollama or OpenRouter."""
    from .harness import RunResult

    src = Path(input_glb).resolve()
    dst = Path(output_glb).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input GLB not found: {src}")
    if not is_valid_glb(src):
        raise ValueError(f"Input file is not a valid binary GLB: {src}")

    if config.provider == "openrouter":
        api_key = config.resolved_openrouter_api_key
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required when provider='openrouter'")
        base_url = config.openrouter_base_url
    elif config.provider == "ollama":
        api_key = "ollama"
        base_url = config.resolved_ollama_base_url
    else:
        raise ValueError(f"Unsupported provider: {config.provider!r}")

    model_id = config.resolved_model
    prefix = f"{config.provider}/"
    if model_id.startswith(prefix):
        model_id = model_id[len(prefix) :]

    owns_workdir = config.workdir is None
    if config.workdir is not None:
        workdir = Path(config.workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="brush-native-"))

    raw_tools = getattr(config, "enabled_tools", None)
    if raw_tools is None:
        enabled_tools = set(DEFAULT_ENABLED_TOOLS)
    else:
        enabled_tools = {str(t).strip() for t in raw_tools if str(t).strip()}
    if getattr(config, "vision", False):
        enabled_tools.add("vision")

    has_ba = bool(enabled_tools & {"mesh_builder", "edit_ops", "modifiers", "scene_inspect", "fastpass", "gen3d"})
    has_modifiers = "modifiers" in enabled_tools
    has_inspect = "scene_inspect" in enabled_tools
    has_gen3d = "gen3d" in enabled_tools
    use_vision = "vision" in enabled_tools
    ref_paths = [Path(p) for p in (getattr(config, "reference_images", None) or []) if Path(p).is_file()]
    interior_views = bool(getattr(config, "interior_views", False))
    target_score = float(getattr(config, "target_score", 82.0))

    py_exe = str(Path(config.python_executable) if config.python_executable else Path(sys.executable))
    uv_bin = shutil.which("uv")
    pkg_root = str(Path(__file__).resolve().parent.parent)
    sub_env = dict(os.environ)
    if has_ba:
        existing_pp = sub_env.get("PYTHONPATH", "")
        sub_env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
    sub_env["MPLBACKEND"] = "Agg"

    events: list[dict[str, Any]] = []
    last_reply = ""
    last_error: str | None = None
    max_turns = max(1, int(getattr(config, "max_turns", 5)))
    temperature = float(getattr(config, "temperature", 0.1))

    try:
        ws_input = workdir / "input.glb"
        ws_output = workdir / "output.glb"
        shutil.copy2(src, ws_input)
        if ws_output.exists():
            ws_output.unlink()

        if on_event:
            try:
                in_stats = inspect_glb(ws_input)
                on_event(
                    {
                        "type": "inspect",
                        "turn": 0,
                        "vertices": in_stats["vertices"],
                        "faces": in_stats["faces"],
                    }
                )
            except Exception:
                pass
        sys_prompt = build_native_system_prompt(enabled_tools)
        if config.extra_instructions:
            sys_prompt += "\n\n## Additional instructions\n" + config.extra_instructions.strip()

        if has_inspect:
            in_report = _format_scene_report(ws_input, "./input.glb")
            user_text = (
                f"## Input mesh (`./input.glb`)\n```json\n{in_report}\n```\n\n"
                f"## User request\n{prompt.strip()}\n\n"
                "Write a complete ```python``` script that produces `./output.glb`."
            )
        elif has_ba:
            in_report = _format_basic_report(ws_input, "./input.glb", y_up=False)
            user_text = (
                f"## Input mesh (`./input.glb`)\n```json\n{in_report}\n```\n\n"
                f"## User request\n{prompt.strip()}\n\n"
                "Write a complete ```python``` script that produces `./output.glb`."
            )
        else:
            user_text = (
                f"## Input file\n`./input.glb` ({ws_input.stat().st_size:,} bytes, binary glTF 2.0, +Y up, vertex colors).\n\n"
                f"## User request\n{prompt.strip()}\n\n"
                "Write a complete ```python``` script that produces `./output.glb`."
            )
        first_user_content: Any = user_text
        if ref_paths:
            from .photogrammetry import analyze_photos
            from .visual_bench import _encode_resized_image_data_url

            photo_report = analyze_photos(ref_paths)
            photo_summary = {
                k: photo_report[k]
                for k in (
                    "photo_count",
                    "estimated_ceiling_height_m",
                    "median_horizon_y_frac",
                    "lighting_notes",
                    "material_palette",
                )
                if k in photo_report
            }
            user_text = (
                f"## Reference photogrammetry & palette analysis\n"
                f"```json\n{json.dumps(photo_summary, indent=2)}\n```\n\n"
                "Use the photogrammetry measurements (estimated ceiling height, horizon, proportions, sampled sRGB palettes) "
                "together with your visual inspection of the attached reference photo(s) and architectural reasoning. "
                "Organize your Python build script with clean helper functions for room enclosure (walls, windows/mullions, "
                "coffered/beamed ceiling, flooring), lighting fixtures (chandeliers, sconces), and furnished props "
                "(round tables, chairs, linens, centerpieces, columns, drapery). "
                "Build realistic open-frame furniture (e.g. chairs with 4 thin legs, seat cushion, and open backrest rails — never solid boxes), "
                "crisp architectural trims/arches/mullions, and detailed chandeliers. "
                "Offset layered surfaces (tablecloth overlays, window glass, wall panels) by 0.01–0.02 m to avoid z-fighting, "
                "and list quad corners in convex counter-clockwise order. "
                "NO OPAQUE GLASS OR BLOCKING WALLS: Brush GLBs have opaque vertex colors only (no alpha transparency). "
                "Model glass curtain walls and windows as OPEN structural mullion/transom frame grids with NO opaque glass fill, "
                "leave the viewer-side (-Y) front wall open or low-framed so cameras and Brush's 3D preview look cleanly inside, "
                "and never place solid boxes obstructing the center of the room. "
                "Keep segment counts moderate on repeated small props (seg=10..16) so the total mesh stays detailed yet crisp (~15K–55K triangles). "
                "CRITICAL: Keep the entire Python script concise (under ~220 lines) by using Python for-loops and compact "
                "helper functions for repeated elements (arches, window mullions, chandeliers, tables, chairs, columns) — "
                "never unroll repeated objects line-by-line, and always end with `b.write_glb('output.glb')` followed by closing ```.\n\n"
                + user_text
            )
            parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for rp in ref_paths:
                parts.append({"type": "image_url", "image_url": {"url": _encode_resized_image_data_url(rp, max_side=512)}})
            first_user_content = parts
        elif use_vision:
            from .visual_bench import render_multiview_sheet

            in_prev = workdir / "input_sheet.png"
            render_multiview_sheet(ws_input, in_prev, tile_size=220)
            first_user_content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": _encode_image_data_url(in_prev)}},
            ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": first_user_content},
        ]

        checkpoints: list[dict[str, Any]] = []
        best_ckpt: dict[str, Any] | None = None

        for turn in range(1, max_turns + 1):
            if on_event:
                on_event({"type": "turn_start", "turn": turn})

            def _emit_delta(kind: str, text: str, _turn: int = turn) -> None:
                if on_event:
                    on_event({"type": "delta", "turn": _turn, "kind": kind, "text": text})

            req_messages = _compact_messages_for_llm(messages, keep_last_images=1, keep_last_scripts=1)
            gen_max_tokens = 8192 if ref_paths else 4096
            turn_temp = (temperature if turn == 1 else max(temperature, 0.25)) if ref_paths else temperature
            try:
                if config.provider == "ollama":
                    from .gen3d import _GPU_MUTEX

                    with _GPU_MUTEX:
                        resp = _chat_completion(
                            base_url,
                            api_key,
                            model_id,
                            req_messages,
                            temperature=turn_temp,
                            max_tokens=gen_max_tokens,
                            reasoning_effort=config.reasoning_effort,
                            timeout=min(config.timeout_seconds, 180),
                            on_delta=_emit_delta if on_event is not None else None,
                        )
                else:
                    resp = _chat_completion(
                        base_url,
                        api_key,
                        model_id,
                        req_messages,
                        temperature=turn_temp,
                        max_tokens=gen_max_tokens,
                        reasoning_effort=config.reasoning_effort,
                        timeout=min(config.timeout_seconds, 180),
                        on_delta=_emit_delta if on_event is not None else None,
                    )
            except Exception as exc:
                last_error = f"LLM request failed on turn {turn}: {exc}"
                ev = {"type": "error", "turn": turn, "error": last_error}
                events.append(ev)
                if on_event:
                    on_event(ev)
                break

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "").strip()
            last_reply = content
            messages.append({"role": "assistant", "content": content})

            code = _extract_python_code(content)
            ev = {
                "type": "assistant",
                "turn": turn,
                "content": content[:500],
                "code": code,
                "usage": resp.get("usage"),
            }
            events.append(ev)
            if on_event:
                on_event(ev)

            if code is None:
                if on_event:
                    on_event(
                        {
                            "type": "no_code",
                            "turn": turn,
                            "truncated": "```" in content,
                            "chars": len(content),
                        }
                    )
                last_score = checkpoints[-1].get("score") if checkpoints else None
                if ws_output.is_file() and is_valid_glb(ws_output) and (last_score is None or float(last_score) >= target_score):
                    break
                messages[-1] = {"role": "assistant", "content": "[Previous truncated response omitted]"}
                if "```" in content:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous Python script was truncated before the closing ``` fence. "
                                "Make the script much more compact (under 200 lines) using Python for-loops and helper functions "
                                "instead of listing objects one by one, and output a complete ```python``` block ending with b.write_glb('output.glb')."
                            ),
                        }
                    )
                elif ws_output.is_file() and is_valid_glb(ws_output) and last_score is not None:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Score is {float(last_score):.1f}/100 (target >= {target_score:.0f}). "
                                "Reply ONLY with a single complete ```python``` script (no prose, no DONE) "
                                "that fixes every flaw in the critique and writes ./output.glb."
                            ),
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": "No ```python``` code block was found and `./output.glb` does not exist yet. Output a complete ```python``` script that writes `./output.glb`.",
                        }
                    )
                continue

            if on_event:
                on_event({"type": "exec_start", "turn": turn, "code": code})

            script_path = workdir / f"step_{turn}.py"
            script_path.write_text(code + "\n", encoding="utf-8")
            uses_pep723 = bool(_PEP723_RE.search(code)) and ("brush-agent" not in code and "brush_agent" not in code)
            if uses_pep723 and uv_bin:
                cmd = [uv_bin, "run", "--script", str(script_path)]
                exec_timeout = min(420 if has_gen3d else 150, max(config.timeout_seconds, 420 if has_gen3d else 150))
            else:
                cmd = [py_exe, str(script_path)]
                exec_timeout = min(420, max(config.timeout_seconds, 420)) if has_gen3d else min(60, config.timeout_seconds)
            proc = subprocess.run(
                cmd,
                cwd=str(workdir),
                env=sub_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=exec_timeout,
            )

            exec_ev = {
                "type": "exec",
                "turn": turn,
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip()[:600],
                "stderr": proc.stderr.strip()[:600],
            }
            events.append(exec_ev)
            if on_event:
                on_event(exec_ev)

            if proc.returncode != 0:
                last_error = proc.stderr.strip()[-600:] or f"Script exited with code {proc.returncode}"
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your script failed (exit {proc.returncode}):\n```\n{last_error}\n```\n"
                            "Fix the error and output the corrected complete ```python``` script."
                        ),
                    }
                )
                continue

            if not ws_output.is_file() or not is_valid_glb(ws_output):
                last_error = "Script ran with exit 0 but did not write a valid ./output.glb"
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your script succeeded (stdout: {proc.stdout.strip()[:300]}), but `./output.glb` was not created or is invalid. "
                            "Make sure to call `b.write_glb('output.glb')` and output the corrected ```python``` script."
                        ),
                    }
                )
                continue

            # Valid output.glb written! Save checkpoint and run closed-loop verification (+ visual rollback).
            last_error = None
            ckpt_glb = workdir / f"checkpoint_{turn}.glb"
            shutil.copy2(ws_output, ckpt_glb)
            out_s = inspect_glb(ws_output)
            out_report = (
                _format_scene_report(ws_output, "./output.glb")
                if has_inspect
                else _format_basic_report(ws_output, "./output.glb", y_up=not has_ba)
            )
            if on_event:
                on_event(
                    {
                        "type": "mesh_ready",
                        "turn": turn,
                        "vertices": out_s["vertices"],
                        "faces": out_s["faces"],
                    }
                )

            v_score: float | None = None
            v_critique = ""
            v_blocky = False
            out_prev: Path | None = None
            rolled_back_note = ""

            if use_vision:
                from .visual_bench import judge_glb_visual, render_interior_sheet, render_multiview_sheet

                out_prev = workdir / f"output_sheet_{turn}.png"
                if interior_views:
                    render_interior_sheet(ws_output, out_prev, tile_size=220)
                else:
                    render_multiview_sheet(ws_output, out_prev, tile_size=220)
                if on_event:
                    on_event(
                        {
                            "type": "preview",
                            "turn": turn,
                            "image_b64": base64.b64encode(out_prev.read_bytes()).decode("ascii"),
                        }
                    )
                try:
                    if config.provider == "ollama":
                        from .gen3d import _GPU_MUTEX

                        with _GPU_MUTEX:
                            jres = judge_glb_visual(
                                ws_output,
                                prompt,
                                task_id=f"turn_{turn}",
                                judge_provider="ollama",
                                judge_model=model_id,
                                ollama_base_url=base_url,
                                render_out=out_prev,
                                reference_images=ref_paths,
                                interior=interior_views,
                                skip_render=True,
                            )
                    else:
                        jres = judge_glb_visual(
                            ws_output,
                            prompt,
                            task_id=f"turn_{turn}",
                            judge_provider="openrouter",
                            judge_model=model_id,
                            api_key=api_key,
                            render_out=out_prev,
                            reference_images=ref_paths,
                            interior=interior_views,
                            skip_render=True,
                        )
                    v_score = float(jres.overall_score)
                    v_critique = jres.critique
                    v_blocky = bool(jres.primitive_stack_detected)
                except Exception:
                    v_score = None

            ckpt_rec = {
                "turn": turn,
                "path": ckpt_glb,
                "vertices": out_s["vertices"],
                "faces": out_s["faces"],
                "score": v_score,
                "critique": v_critique,
                "sheet": out_prev,
            }
            checkpoints.append(ckpt_rec)

            if best_ckpt is None:
                best_ckpt = ckpt_rec
                if on_event and v_score is not None:
                    on_event({"type": "checkpoint", "turn": turn, "score": v_score, "best": True, "critique": v_critique})
            elif v_score is not None and best_ckpt.get("score") is not None:
                if v_score >= float(best_ckpt["score"]):
                    best_ckpt = ckpt_rec
                    if on_event:
                        on_event({"type": "checkpoint", "turn": turn, "score": v_score, "best": True, "critique": v_critique})
                elif v_score < float(best_ckpt["score"]) - 1.0:
                    # Automatic rollback: this revision regressed visually!
                    shutil.copy2(best_ckpt["path"], ws_output)
                    best_turn = best_ckpt["turn"]
                    rolled_back_note = (
                        f"\n\n## Automatic Rollback\n"
                        f"Turn {turn} scored **{v_score:.1f}/100**, which is worse than your best checkpoint "
                        f"from Turn {best_turn} (**{best_ckpt['score']:.1f}/100**). "
                        f"`./output.glb` has been rolled back to Turn {best_turn}. "
                        f"Critique of Turn {turn}: {v_critique}\n"
                        f"Revise your script to improve on Turn {best_turn} without introducing regressions, "
                        f"or reply `DONE` to keep Turn {best_turn}."
                    )
                    rb_ev = {
                        "type": "rollback",
                        "turn": turn,
                        "score": v_score,
                        "restored_turn": best_turn,
                        "best_score": best_ckpt["score"],
                        "critique": v_critique,
                    }
                    events.append(rb_ev)
                    if on_event:
                        on_event(rb_ev)
                else:
                    if on_event:
                        on_event({"type": "checkpoint", "turn": turn, "score": v_score, "best": False, "critique": v_critique})
            elif v_score is not None:
                best_ckpt = ckpt_rec
                if on_event:
                    on_event({"type": "checkpoint", "turn": turn, "score": v_score, "best": True, "critique": v_critique})
            elif best_ckpt.get("score") is None:
                best_ckpt = ckpt_rec

            if turn >= max_turns:
                break

            coord_label = "Z-up" if has_ba else "Y-up"
            blocky_hint = ""
            if v_blocky and has_gen3d:
                blocky_hint = (
                    "\n**ACTION REQUIRED**: The Visual Verifier flagged this as a crude primitive stack! "
                    "Do NOT keep stacking spheres/boxes — replace the hero object(s) by calling `ba.generate_3d_asset(...)` "
                    "and placing them with `b.add_glb(...)`!"
                )
            elif v_blocky and has_modifiers:
                blocky_hint = (
                    "\n**ACTION REQUIRED**: The Visual Verifier flagged this as a crude primitive stack! "
                    "Use `b.sdf_sculpt(...)`, `b.lathe(...)`, `b.tube(...)`, and `b.subdivide_smooth(...)` for smooth organic forms."
                )
            v_section = (
                f"\n\n## Visual Verifier Score: {v_score:.1f}/100\nCritique: {v_critique}{blocky_hint}"
                if v_score is not None
                else ""
            )
            if v_score is not None and v_score < target_score:
                next_action = (
                    f"Score is {v_score:.1f}/100 (target >= {target_score:.0f}). "
                    "Do NOT stop yet — address every flaw in the critique by updating your script to better match the reference photos."
                )
            else:
                next_action = (
                    "If the visual quality and dimensions match well (score >= 75 or no remaining flaws), reply with `DONE` and a 1-sentence summary (no code block). "
                    "If anything is blocky, floating, clipping, or misaligned, output a corrected ```python``` script."
                )
            verify_text = (
                f"Script succeeded and wrote a valid `./output.glb`.\n\n"
                f"## Output verification (`./output.glb`)\n```json\n{out_report}\n```"
                f"{v_section}{rolled_back_note}\n\n"
                f"Carefully inspect the 6-view render sheet (if attached), every dimension, {coord_label} coordinate, and vertex color against the user request. "
                f"{next_action}"
            )
            verify_content: Any = verify_text
            if use_vision and out_prev is not None and out_prev.is_file():
                verify_content = [
                    {"type": "text", "text": verify_text},
                    {"type": "image_url", "image_url": {"url": _encode_image_data_url(out_prev)}},
                ]
            messages.append({"role": "user", "content": verify_content})

        # Ensure final output is always the highest-scoring valid checkpoint
        if best_ckpt is not None and Path(best_ckpt["path"]).is_file():
            last_ckpt = checkpoints[-1] if checkpoints else None
            should_restore = (
                not ws_output.is_file()
                or not is_valid_glb(ws_output)
                or (
                    last_ckpt is not None
                    and best_ckpt is not last_ckpt
                    and best_ckpt.get("score") is not None
                    and (last_ckpt.get("score") is None or float(best_ckpt["score"]) > float(last_ckpt["score"]))
                )
            )
            if should_restore:
                shutil.copy2(best_ckpt["path"], ws_output)
                if on_event:
                    on_event(
                        {
                            "type": "rollback",
                            "turn": max_turns,
                            "restored_turn": best_ckpt["turn"],
                            "best_score": best_ckpt.get("score"),
                            "critique": "Restored highest-scoring valid checkpoint.",
                        }
                    )

        if ws_output.is_file() and is_valid_glb(ws_output):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(ws_output, tmp_dst)
            tmp_dst.replace(dst)
            out_stats = inspect_glb(dst)
            return RunResult(
                success=True,
                output_glb=dst,
                reply=last_reply,
                stats=out_stats,
                events=events,
                workdir=workdir if (config.keep_workdir or not owns_workdir) else None,
                returncode=0,
                error=None,
            )

        return RunResult(
            success=False,
            output_glb=None,
            reply=last_reply,
            events=events,
            workdir=workdir if (config.keep_workdir or not owns_workdir) else None,
            returncode=1,
            error=last_error or "Agent finished without writing a valid output.glb",
        )
    finally:
        if owns_workdir and not config.keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
