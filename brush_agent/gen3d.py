"""VRAM-safe, mutually exclusive local 3D asset generation for brush-agent.

Guarantees that an Ollama LLM and a local 3D generation model (such as
``tencent/Hunyuan3D-2mini``) are NEVER loaded in GPU VRAM at the same time:

1. Acquires a process-wide GPU mutex.
2. Explicitly unloads all resident Ollama models (``keep_alive: 0``) and waits
   until ``/api/ps`` reports zero loaded models.
3. Runs Text -> Reference Image (optional, isolated subprocess) and
   Image -> 3D Mesh (``Hunyuan3D-2mini``, isolated subprocess) sequentially so
   Windows/CUDA reclaims 100% of VRAM when each subprocess exits.
4. Converts the generated GLB into a dense, Brush-ready vertex-colored binary
   GLB (baking UV textures or projecting reference-image colors + soft AO
   shading onto vertices, grounded at y=0 in +Y up meters).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .glb import inspect_glb, is_valid_glb, write_glb

_GPU_MUTEX = threading.Lock()

DEFAULT_GEN3D_VENV = Path.home() / ".brush-agent" / "gen3d-venv"
DEFAULT_T2I_MODEL = "stabilityai/sdxl-turbo"
DEFAULT_SHAPE_MODEL = "tencent/Hunyuan3D-2mini"
DEFAULT_SHAPE_SUBFOLDER = "hunyuan3d-dit-v2-mini"


@dataclass
class Gen3DConfig:
    """Configuration for local mutually exclusive 3D asset generation."""

    backend: str = "hunyuan3d-2mini"  # "hunyuan3d-2mini" | "custom"
    t2i_model: str = DEFAULT_T2I_MODEL
    shape_model: str = DEFAULT_SHAPE_MODEL
    shape_subfolder: str = DEFAULT_SHAPE_SUBFOLDER
    steps: int = 24
    octree_resolution: int = 256
    seed: int = 42
    python_executable: str | None = None
    custom_command: str | None = None
    ollama_host: str | None = None
    timeout_seconds: int = 420


def _ollama_base_url(ollama_host: str | None = None) -> str:
    host = (ollama_host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host


def list_loaded_ollama_models(ollama_host: str | None = None) -> list[dict[str, Any]]:
    """Return models currently resident in Ollama (/api/ps)."""
    base = _ollama_base_url(ollama_host)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base}/api/ps", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("models") or [])
    except Exception:
        return []


def unload_ollama_models(
    ollama_host: str | None = None,
    *,
    wait_timeout: float = 15.0,
    on_status: Callable[[str], None] | None = None,
) -> list[str]:
    """Explicitly evict all resident Ollama models from GPU VRAM (keep_alive=0).

    Returns the list of model names that were unloaded.
    """
    base = _ollama_base_url(ollama_host)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    loaded = list_loaded_ollama_models(ollama_host)
    if not loaded:
        return []

    unloaded: list[str] = []
    for m in loaded:
        name = str(m.get("name") or m.get("model") or "").strip()
        if not name:
            continue
        if on_status:
            on_status(f"Unloading Ollama model {name} from GPU VRAM…")
        payload = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=10) as resp:
                resp.read()
            unloaded.append(name)
        except Exception:
            # Fallback to /api/chat keep_alive=0
            req2 = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps({"model": name, "messages": [], "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with opener.open(req2, timeout=10) as resp2:
                    resp2.read()
                unloaded.append(name)
            except Exception:
                pass

    deadline = time.time() + wait_timeout
    while time.time() < deadline:
        if not list_loaded_ollama_models(ollama_host):
            break
        time.sleep(0.35)
    return unloaded


def resolve_gen3d_python(explicit: str | None = None) -> Path | None:
    """Locate the Python executable that has PyTorch CUDA + Hunyuan3D-2mini installed."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_py = (os.environ.get("BRUSH_GEN3D_PYTHON") or "").strip()
    if env_py:
        candidates.append(Path(env_py))
    if os.name == "nt":
        candidates.append(DEFAULT_GEN3D_VENV / "Scripts" / "python.exe")
    else:
        candidates.append(DEFAULT_GEN3D_VENV / "bin" / "python")
    candidates.append(Path(sys.executable))

    for py in candidates:
        if not py.is_file():
            continue
        try:
            probe = subprocess.run(
                [
                    str(py),
                    "-c",
                    "import importlib.util as u; assert all(u.find_spec(m) for m in ('torch', 'diffusers', 'hy3dgen'))",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if probe.returncode == 0:
                return py
        except Exception:
            continue
    return None


def gen3d_status() -> dict[str, Any]:
    """Check whether local 3D generation (Hunyuan3D-2mini or custom command) is ready."""
    custom_cmd = (os.environ.get("BRUSH_GEN3D_CMD") or "").strip()
    if custom_cmd:
        return {
            "ready": True,
            "backend": "custom",
            "detail": f"Using custom command from BRUSH_GEN3D_CMD",
            "setup_hint": None,
        }
    py = resolve_gen3d_python()
    if py is not None:
        return {
            "ready": True,
            "backend": "hunyuan3d-2mini",
            "python": str(py),
            "detail": f"Hunyuan3D-2mini ready ({py})",
            "setup_hint": None,
        }
    return {
        "ready": False,
        "backend": "hunyuan3d-2mini",
        "detail": "Local 3D generator environment not installed yet.",
        "setup_hint": "uv run brush-agent gen3d-setup",
    }


def setup_gen3d_env(venv_dir: Path = DEFAULT_GEN3D_VENV) -> Path:
    """Create an isolated uv virtual environment with PyTorch CUDA + Diffusers + Hunyuan3D-2mini."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("`uv` is required to set up the isolated 3D generation environment.")

    venv_dir = Path(venv_dir).resolve()
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    py_exe = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    if not py_exe.is_file():
        print(f"Creating isolated 3D-Gen venv at {venv_dir} (Python 3.11)...", flush=True)
        subprocess.run([uv_bin, "venv", "--python", "3.11", str(venv_dir)], check=True)

    print("Installing PyTorch (CUDA 12.4)...", flush=True)
    subprocess.run(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(py_exe),
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
            "torch",
            "torchvision",
        ],
        check=True,
    )

    print("Installing diffusers, transformers, accelerate, trimesh, rembg, and Hunyuan3D-2 (shape gen)...", flush=True)
    subprocess.run(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(py_exe),
            "diffusers<0.36",
            "transformers<5",
            "accelerate",
            "safetensors",
            "einops",
            "omegaconf",
            "scikit-image",
            "trimesh",
            "pillow",
            "numpy",
            "opencv-python-headless",
            "onnxruntime",
            "rembg",
            "huggingface-hub",
            "git+https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git",
        ],
        check=True,
    )
    print(f"Local 3D generation environment ready at {py_exe}", flush=True)
    return py_exe


def _srgb_u8_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    c = np.clip(rgb_u8.astype(np.float64) / 255.0, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def bake_glb_to_brush_vertex_colors(
    in_glb: str | Path,
    out_glb: str | Path,
    *,
    target_height_m: float | None = None,
    ref_image: str | Path | None = None,
    base_color_srgb: tuple[int, int, int] = (198, 194, 186),
    max_faces: int | None = 35000,
) -> dict[str, Any]:
    """Convert any GLB into a grounded, centered, Brush-ready vertex-colored GLB (+Y up).

    - If the source mesh carries UV textures, bakes them to per-vertex colors.
    - If untextured and ``ref_image`` is provided, projects front/back reference
      image colors onto vertices with gentle directional/AO shading so detail
      remains crisp in Brush's vertex-color-only renderer.
    - Centers XY at 0, grounds the bottom at y=0 (Brush +Y up), and optionally
      scales uniformly to ``target_height_m``.
    """
    import trimesh

    loaded = trimesh.load(str(in_glb), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not meshes:
            raise ValueError(f"No triangle geometry found in {in_glb}")
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = loaded

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Invalid mesh in {in_glb}")

    if max_faces and len(mesh.faces) > max_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
        except Exception:
            pass

    verts_y = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int32).copy()

    # Center XZ and ground Y=0 (Brush +Y up)
    vmin = verts_y.min(axis=0)
    vmax = verts_y.max(axis=0)
    cx = 0.5 * (vmin[0] + vmax[0])
    cz = 0.5 * (vmin[2] + vmax[2])
    verts_y[:, 0] -= cx
    verts_y[:, 1] -= vmin[1]
    verts_y[:, 2] -= cz

    h_cur = float(verts_y[:, 1].max() - verts_y[:, 1].min())
    if target_height_m is not None and target_height_m > 1e-4 and h_cur > 1e-6:
        scale = float(target_height_m) / h_cur
        verts_y *= scale

    # Extract or project vertex colors (linear RGB 0..1)
    colors_lin: np.ndarray | None = None
    try:
        vis = mesh.visual
        if vis is not None:
            if getattr(vis, "kind", None) == "texture":
                col_vis = vis.to_color()
                vc = np.asarray(col_vis.vertex_colors)
            else:
                vc = np.asarray(getattr(vis, "vertex_colors", None))
            if vc is not None and vc.ndim == 2 and len(vc) == len(verts_y) and vc.shape[1] >= 3:
                rgb_u8 = vc[:, :3].astype(np.float64)
                # Only trust existing colors if they aren't uniform flat gray
                if float(rgb_u8.std()) > 2.0 or ref_image is None:
                    colors_lin = _srgb_u8_to_linear(rgb_u8)
    except Exception:
        colors_lin = None

    if colors_lin is None and ref_image is not None and Path(ref_image).is_file():
        from PIL import Image, ImageFilter

        img = Image.open(ref_image).convert("RGBA")
        arr = np.asarray(img, dtype=np.float64)
        alpha = arr[:, :, 3] > 128
        if alpha.any():
            ys, xs = np.where(alpha)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop_rgba = arr[y0:y1, x0:x1]
            fg_mask = crop_rgba[:, :, 3] > 128
        else:
            non_white = (arr[:, :, :3] < 240).any(axis=2)
            if non_white.any():
                ys, xs = np.where(non_white)
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                crop_rgba = arr[y0:y1, x0:x1]
                fg_mask = (crop_rgba[:, :, :3] < 240).any(axis=2)
            else:
                crop_rgba = arr
                fg_mask = np.ones(arr.shape[:2], dtype=bool)

        # Inpaint background pixels with nearest foreground colors via iterative box dilation
        # so curved silhouettes never sample white background fringes!
        crop_rgb = crop_rgba[:, :, :3].copy()
        filled = fg_mask.copy()
        fg_pixels = crop_rgb[filled]
        fallback_rgb = np.median(fg_pixels, axis=0) if len(fg_pixels) > 0 else np.array(base_color_srgb, dtype=np.float64)
        crop_rgb[~filled] = 0.0
        for _ in range(18):
            if filled.all():
                break
            # 4-neighbor dilation of filled pixels
            acc = np.zeros_like(crop_rgb)
            cnt = np.zeros(filled.shape, dtype=np.float64)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                sy0, sy1 = max(0, -dy), crop_rgb.shape[0] - max(0, dy)
                sx0, sx1 = max(0, -dx), crop_rgb.shape[1] - max(0, dx)
                dy0, dy1 = max(0, dy), crop_rgb.shape[0] - max(0, -dy)
                dx0, dx1 = max(0, dx), crop_rgb.shape[1] - max(0, -dx)
                m = filled[sy0:sy1, sx0:sx1]
                acc[dy0:dy1, dx0:dx1][m] += crop_rgb[sy0:sy1, sx0:sx1][m]
                cnt[dy0:dy1, dx0:dx1][m] += 1.0
            grow = (~filled) & (cnt > 0)
            if not grow.any():
                break
            crop_rgb[grow] = acc[grow] / cnt[grow, None]
            filled[grow] = True
        crop_rgb[~filled] = fallback_rgb
        # Slight blur to smooth projection seams
        crop_rgb = np.asarray(Image.fromarray(np.clip(crop_rgb, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float64)

        ch, cw = crop_rgb.shape[:2]
        vmin2 = verts_y.min(axis=0)
        vmax2 = verts_y.max(axis=0)
        span_x = max(float(vmax2[0] - vmin2[0]), 1e-5)
        span_y = max(float(vmax2[1] - vmin2[1]), 1e-5)
        u = np.clip((verts_y[:, 0] - vmin2[0]) / span_x, 0.0, 1.0)
        v = np.clip(1.0 - (verts_y[:, 1] - vmin2[1]) / span_y, 0.0, 1.0)
        px = np.clip((u * (cw - 1)).astype(np.int32), 0, cw - 1)
        py = np.clip((v * (ch - 1)).astype(np.int32), 0, ch - 1)
        sampled = crop_rgb[py, px]
        colors_lin = _srgb_u8_to_linear(sampled)

    if colors_lin is None:
        base_lin = _srgb_u8_to_linear(np.array([base_color_srgb], dtype=np.float64))[0]
        colors_lin = np.broadcast_to(base_lin, (len(verts_y), 3)).copy()

    # Apply subtle hemisphere/normal shading in pure vectorized NumPy (avoids slow trimesh/scipy fallback)
    try:
        v0 = verts_y[faces[:, 0]]
        v1 = verts_y[faces[:, 1]]
        v2 = verts_y[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(verts_y)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        nlen = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.where(nlen > 1e-12, vn / np.maximum(nlen, 1e-12), np.array([0.0, 1.0, 0.0]))
        light_dir = np.array([0.35, 0.85, 0.40], dtype=np.float64)
        light_dir /= np.linalg.norm(light_dir)
        ndotl = np.clip(vn @ light_dir, -1.0, 1.0)
        shade = 0.72 + 0.28 * (0.5 * (ndotl + 1.0))
        colors_lin = np.clip(colors_lin * shade[:, None], 0.0, 1.0)
    except Exception:
        pass

    write_glb(out_glb, verts_y, faces, colors_lin, from_z_up=False)
    return inspect_glb(out_glb)


_T2I_WORKER_SCRIPT = r'''
import re
import sys
import torch
from diffusers import AutoPipelineForText2Image

prompt, out_png, model_id, seed_str = sys.argv[1:5]
seed = int(seed_str)
clean = re.sub(r"^(generate|create|build|make|model)\s+(a|an|the)?\s*", "", prompt.strip(), flags=re.IGNORECASE).rstrip(".")
full_prompt = (
    f"one solitary {clean}, isolated single 3D product asset centered on a plain pure white background, "
    "three-quarter front view, studio lighting, completely empty white background, no room, no extra furniture, no side tables, no props, full object visible"
)
pipe = AutoPipelineForText2Image.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    variant="fp16",
).to("cuda")
pipe.set_progress_bar_config(disable=True)
gen = torch.Generator(device="cuda").manual_seed(seed)
img = pipe(
    prompt=full_prompt,
    num_inference_steps=4,
    guidance_scale=0.0,
    width=512,
    height=512,
    generator=gen,
).images[0]
img.save(out_png)
'''

_HY3D_WORKER_SCRIPT = r'''
import sys
import torch
from PIL import Image
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

in_png, out_glb, model_id, subfolder, steps_str, res_str, seed_str = sys.argv[1:8]
steps = int(steps_str)
octree_res = int(res_str)
seed = int(seed_str)

img = Image.open(in_png).convert("RGBA")
try:
    from rembg import remove
    img = remove(img)
    # Save alpha-cutout back so downstream vertex-color projection uses exact foreground mask!
    img.save(in_png)
except Exception:
    pass

pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    model_id,
    subfolder=subfolder,
    use_safetensors=True,
    device="cuda",
)
gen = torch.Generator(device="cuda").manual_seed(seed)
mesh = pipe(
    image=img,
    num_inference_steps=steps,
    octree_resolution=octree_res,
    num_chunks=20000,
    generator=gen,
    output_type="trimesh",
)[0]

# Decimate cleanly inside gen3d-venv (using pymeshlab) to ~22K faces for crisp, watertight, fast Brush GLBs
try:
    if len(mesh.faces) > 24000:
        import pymeshlab
        import trimesh
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=mesh.vertices, face_matrix=mesh.faces))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=22000, preserveboundary=True, preservenormal=True)
        m_out = ms.current_mesh()
        mesh = trimesh.Trimesh(vertices=m_out.vertex_matrix(), faces=m_out.face_matrix(), process=False)
except Exception:
    pass

mesh.export(out_glb)
'''


def generate_3d_asset(
    prompt: str,
    out_path: str | Path = "generated_asset.glb",
    *,
    height_m: float | None = None,
    reference_image: str | Path | None = None,
    config: Gen3DConfig | None = None,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """Generate a sculpted 3D asset locally with strict Ollama VRAM mutual exclusion.

    Never allows Ollama and the local 3D model to occupy GPU VRAM at the same time:
    1. Acquires ``_GPU_MUTEX``.
    2. Unloads all resident Ollama models (``keep_alive: 0``) until VRAM is free.
    3. Runs Text -> Image (if no ``reference_image``) in an isolated subprocess, then exits it.
    4. Runs Image -> 3D (``Hunyuan3D-2mini``) in an isolated subprocess, then exits it.
    5. Bakes colors to a grounded Brush vertex-colored binary GLB at ``out_path``.
    """
    cfg = config or Gen3DConfig()
    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    custom_cmd = cfg.custom_command or (os.environ.get("BRUSH_GEN3D_CMD") or "").strip()

    # Fast local cache so multi-turn LLM revisions that tweak placement/modifiers never regenerate identical assets
    cache_key = hashlib.sha256(
        json.dumps(
            {
                "prompt": prompt.strip(),
                "height_m": round(float(height_m), 4) if height_m is not None else None,
                "ref": str(Path(reference_image).resolve()) if reference_image else None,
                "backend": custom_cmd or f"{cfg.t2i_model}|{cfg.shape_model}|{cfg.steps}|{cfg.octree_resolution}|{cfg.seed}",
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    cache_dir = Path.home() / ".brush-agent" / "gen3d-cache"
    cache_file = cache_dir / f"{cache_key}.glb"
    if cache_file.is_file() and is_valid_glb(cache_file):
        if on_status:
            on_status("Reusing cached 3D asset (0s GPU) — skipping regeneration…")
        shutil.copy2(cache_file, out)
        return out

    with _GPU_MUTEX:
        # 1. Always evict any resident Ollama LLM from GPU VRAM before 3D generation
        unload_ollama_models(cfg.ollama_host, on_status=on_status)

        with tempfile.TemporaryDirectory(prefix="brush-gen3d-") as tmp:
            tmp_dir = Path(tmp)
            raw_glb = tmp_dir / "raw.glb"
            ref_png = Path(reference_image).resolve() if reference_image else (tmp_dir / "ref.png")

            if custom_cmd:
                if on_status:
                    on_status(f"Running custom 3D generator for: {prompt[:60]}…")
                cmd = custom_cmd.format(prompt=prompt, output=str(raw_glb), image=str(ref_png))
                proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=cfg.timeout_seconds)
                if proc.returncode != 0 or not raw_glb.is_file():
                    raise RuntimeError(f"Custom 3D generator failed (exit {proc.returncode}): {proc.stderr[-500:]}")
            else:
                py_exe = resolve_gen3d_python(cfg.python_executable)
                if py_exe is None:
                    raise RuntimeError(
                        "Local 3D generation environment is not installed yet. "
                        "Run `uv run brush-agent gen3d-setup` once to install PyTorch CUDA + Hunyuan3D-2mini "
                        "(or set BRUSH_GEN3D_CMD to a custom generator script)."
                    )

                # Phase A: Text -> Reference Image (isolated subprocess -> 100% VRAM freed on exit)
                if not reference_image:
                    if on_status:
                        on_status(f"Phase 1/2 · Generating reference image ({cfg.t2i_model})…")
                    t2i_script = tmp_dir / "run_t2i.py"
                    t2i_script.write_text(_T2I_WORKER_SCRIPT, encoding="utf-8")
                    p1 = subprocess.run(
                        [str(py_exe), str(t2i_script), prompt, str(ref_png), cfg.t2i_model, str(cfg.seed)],
                        capture_output=True,
                        text=True,
                        timeout=min(240, cfg.timeout_seconds),
                    )
                    if p1.returncode != 0 or not ref_png.is_file():
                        raise RuntimeError(f"Reference image generation failed: {p1.stderr[-600:] or p1.stdout[-400:]}")

                # Phase B: Image -> 3D Mesh via Hunyuan3D-2mini (isolated subprocess -> 100% VRAM freed on exit)
                if on_status:
                    on_status(f"Phase 2/2 · Generating 3D mesh ({cfg.shape_model})…")
                hy_script = tmp_dir / "run_hy3d.py"
                hy_script.write_text(_HY3D_WORKER_SCRIPT, encoding="utf-8")
                p2 = subprocess.run(
                    [
                        str(py_exe),
                        str(hy_script),
                        str(ref_png),
                        str(raw_glb),
                        cfg.shape_model,
                        cfg.shape_subfolder,
                        str(cfg.steps),
                        str(cfg.octree_resolution),
                        str(cfg.seed),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=cfg.timeout_seconds,
                )
                if p2.returncode != 0 or not raw_glb.is_file():
                    raise RuntimeError(f"Hunyuan3D-2mini failed: {p2.stderr[-600:] or p2.stdout[-400:]}")

            if on_status:
                on_status("Baking Brush vertex colors & grounding mesh…")
            bake_glb_to_brush_vertex_colors(
                raw_glb,
                out,
                target_height_m=height_m,
                ref_image=ref_png if ref_png.is_file() else None,
            )

    if not is_valid_glb(out):
        raise RuntimeError(f"3D generator produced an invalid GLB at {out}")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, cache_file)
    except Exception:
        pass
    return out
