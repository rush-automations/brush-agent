"""Evaluate brush-agent's best GLB -> GLB implementation on an official 30-category
stratified slice of 3DCodeBench (YipengGao/3DCode), formatted for direct scoring
with unmodified ``gaoypeng/3dcodebench/metrics/shape_chamfer.py``.

Usage:
    # 1. Download & verify 30 stratified categories from YipengGao/3DCode
    .brush-bench-cache\\venv-cad\\Scripts\\python.exe scripts\\run_3dcb_official.py --prepare-only

    # 2. Run brush-agent (bonsai-2:27b lean native) on all 30 categories
    .brush-bench-cache\\venv-cad\\Scripts\\python.exe scripts\\run_3dcb_official.py --run-only --resume
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import brush_agent as ba
from brush_agent.harness import HarnessConfig, run_glb_agent

EVAL_DIR = REPO_ROOT / ".brush-bench-cache" / "public_evals" / "3dcb_eval"
DATA_ROOT = EVAL_DIR / "data"
RAW_GLB_DIR = EVAL_DIR / "raw_glb"
RESULTS_ROOT = EVAL_DIR / "results" / "text_to_3D"
SLICE_PATH = EVAL_DIR / "slice_30.json"
MODEL_SLUG = "brush-agent-bonsai2-27b"
HF_REPO = "YipengGao/3DCode"


def _verify_trimesh_glb(path: Path, *, n_samples: int = 256) -> bool:
    """Return True iff `path` loads as a non-empty mesh and supports surface sampling."""
    try:
        mesh = trimesh.load(path, force="mesh")
        if mesh is None or getattr(mesh, "is_empty", True):
            return False
        if mesh.faces is None or len(mesh.faces) == 0:
            return False
        pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=0)
        return pts is not None and len(pts) >= n_samples // 4
    except Exception:
        return False


def _select_stratified_slice(n: int = 30) -> list[str]:
    """Deterministically select `n` evenly spaced categories from all 212 in 3DCodeBench."""
    if SLICE_PATH.is_file():
        data = json.loads(SLICE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and len(data) == n:
            return [str(x) for x in data]

    api = HfApi()
    cats = sorted(
        x.path.split("/")[-1]
        for x in api.list_repo_tree(HF_REPO, path_in_repo="3DCodeBench", repo_type="dataset")
    )
    if not cats:
        raise RuntimeError("No categories found under YipengGao/3DCode/3DCodeBench")
    indices = np.linspace(0, len(cats) - 1, n, dtype=int)
    chosen = [cats[int(i)] for i in indices]
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    SLICE_PATH.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    return chosen


def prepare_slice(n: int = 30) -> list[str]:
    """Download prompt_description.txt and reference _geo.glb for `n` stratified categories."""
    chosen = _select_stratified_slice(n)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_GLB_DIR.mkdir(parents=True, exist_ok=True)
    npx = "npx.cmd" if platform.system() == "Windows" else "npx"

    ok_count = 0
    for idx, inst in enumerate(chosen, 1):
        factory = inst.replace("_seed0", "Factory")
        inst_dir = DATA_ROOT / inst
        glb_dir = inst_dir / "glb"
        glb_dir.mkdir(parents=True, exist_ok=True)

        prompt_dst = inst_dir / "prompt_description.txt"
        if not prompt_dst.is_file():
            dl_prompt = Path(
                hf_hub_download(
                    HF_REPO,
                    f"3DCodeBench/{inst}/prompt_description.txt",
                    repo_type="dataset",
                )
            )
            shutil.copy2(dl_prompt, prompt_dst)

        ref_dst = glb_dir / f"{inst}.glb"
        if not (ref_dst.is_file() and _verify_trimesh_glb(ref_dst)):
            raw_dst = RAW_GLB_DIR / f"{inst}.glb"
            if not raw_dst.is_file():
                dl_glb = Path(
                    hf_hub_download(
                        HF_REPO,
                        f"3DCodeData/{factory}/{factory}_geo.glb",
                        repo_type="dataset",
                    )
                )
                shutil.copy2(dl_glb, raw_dst)

            if _verify_trimesh_glb(raw_dst):
                shutil.copy2(raw_dst, ref_dst)
            else:
                subprocess.run(
                    [npx, "--yes", "@gltf-transform/cli", "dequantize", str(raw_dst), str(ref_dst)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                if not _verify_trimesh_glb(ref_dst):
                    raise RuntimeError(f"Reference GLB failed trimesh verification after dequantize: {ref_dst}")

        ok_count += 1
        print(f"[prepare {idx:2d}/{len(chosen)}] {inst}: OK", flush=True)

    print(f"Verified {ok_count}/{len(chosen)} reference GLBs load cleanly in trimesh.", flush=True)
    return chosen


def run_eval(*, resume: bool = True, limit: int | None = None) -> dict[str, Any]:
    """Run brush-agent lean native (bonsai-2:27b) on the prepared 30-category slice."""
    if not SLICE_PATH.is_file():
        raise FileNotFoundError(f"Missing {SLICE_PATH}; run --prepare-only first.")
    chosen = [str(x) for x in json.loads(SLICE_PATH.read_text(encoding="utf-8"))]
    if limit is not None and limit > 0:
        chosen = chosen[:limit]

    seed_glb = EVAL_DIR / "seed_placeholder.glb"
    b = ba.MeshBuilder()
    b.box(-0.1, -0.1, 0.0, 0.1, 0.1, 0.1, ba.srgb(128, 128, 128))
    b.write_glb(seed_glb)

    model_dir = RESULTS_ROOT / MODEL_SLUG
    model_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for idx, inst in enumerate(chosen, 1):
        inst_dir = model_dir / inst
        out_glb = inst_dir / "glb" / f"{inst}.glb"
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        meta_json = inst_dir / "meta.json"

        if resume and meta_json.is_file() and out_glb.is_file() and ba.is_valid_glb(out_glb):
            rec = json.loads(meta_json.read_text(encoding="utf-8"))
            if rec.get("valid"):
                print(
                    f"[{idx:2d}/{len(chosen)}] {inst}: RESUMED valid={rec['valid']} "
                    f"time={rec['elapsed_s']}s verts={rec.get('vertices')} faces={rec.get('faces')}",
                    flush=True,
                )
                records.append(rec)
                continue

        desc_path = DATA_ROOT / inst / "prompt_description.txt"
        if not desc_path.is_file():
            raise FileNotFoundError(f"Missing prompt_description.txt for {inst}; run --prepare-only first.")
        desc = desc_path.read_text(encoding="utf-8").strip()

        prompt = (
            "Replace the placeholder cube with ONLY the described 3D object "
            "(in meters, Z-up, resting on z=0, centered on XY at the origin; "
            "NO ground plane, NO backdrop, NO floor or props). "
            f"Description: {desc}"
        )

        cfg = HarnessConfig(
            provider="ollama",
            model="bonsai-2:27b",
            backend="native",
            reasoning_effort="none",
            temperature=0.0,
            timeout_seconds=120,
            vision=False,
            enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"],
            python_executable=sys.executable,
        )

        t0 = time.perf_counter()
        res = run_glb_agent(seed_glb, out_glb, prompt, config=cfg)
        dt = round(time.perf_counter() - t0, 2)

        valid = bool(out_glb.is_file() and ba.is_valid_glb(out_glb) and _verify_trimesh_glb(out_glb, n_samples=128))
        verts = 0
        faces = 0
        if out_glb.is_file() and ba.is_valid_glb(out_glb):
            try:
                info = ba.inspect_glb(out_glb)
                verts = int(info.get("vertices", 0))
                faces = int(info.get("faces", 0))
            except Exception:
                pass

        rec = {
            "instance": inst,
            "valid": valid,
            "elapsed_s": dt,
            "vertices": verts,
            "faces": faces,
            "error": res.error,
        }
        meta_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        records.append(rec)
        print(
            f"[{idx:2d}/{len(chosen)}] {inst}: valid={valid} time={dt}s verts={verts} faces={faces}",
            flush=True,
        )

    n_valid = sum(1 for r in records if r["valid"])
    total_s = round(sum(float(r["elapsed_s"]) for r in records), 2)
    summary = {
        "model": MODEL_SLUG,
        "ollama_model": "bonsai-2:27b",
        "reasoning_effort": "none",
        "temperature": 0.0,
        "enabled_tools": ["mesh_builder", "edit_ops", "scene_inspect"],
        "n_instances": len(records),
        "n_valid": n_valid,
        "valid_rate": round(n_valid / len(records), 4) if records else 0.0,
        "total_time_s": total_s,
        "mean_time_s": round(total_s / len(records), 2) if records else 0.0,
        "records": records,
    }
    (model_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nRun Summary: {n_valid}/{len(records)} valid ({summary['valid_rate']*100:.1f}%), "
        f"total={total_s}s, mean={summary['mean_time_s']}s/task",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and run official 3DCodeBench 30-category eval.")
    parser.add_argument("--prepare-only", action="store_true", help="Download & verify the 30-category dataset only")
    parser.add_argument("--run-only", action="store_true", help="Run inference only (requires --prepare-only first)")
    parser.add_argument("--resume", action="store_true", help="Skip already-valid instances")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of categories to run")
    parser.add_argument("--n", type=int, default=30, help="Number of stratified categories (default 30)")
    args = parser.parse_args()

    if args.prepare_only and args.run_only:
        raise SystemExit("Pass at most one of --prepare-only and --run-only")

    if args.prepare_only:
        prepare_slice(args.n)
        return 0
    if args.run_only:
        run_eval(resume=args.resume, limit=args.limit)
        return 0

    prepare_slice(args.n)
    run_eval(resume=args.resume, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
