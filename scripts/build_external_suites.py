"""Download 6 official 3DCodeBench tasks from HuggingFace (YipengGao/3DCode),
decode meshopt + quantization via @gltf-transform/cli, and build two industry-standard
evaluation suites in ``.brush-bench-cache/external/``:

  1. suite_3dcodebench.json : Official verbatim text prompt -> dequantized _geo.glb
  2. suite_meshcoder.json   : 8,193-point unstructured surface cloud -> reconstructed GLB

Usage:
    uv run python scripts/build_external_suites.py
"""

from __future__ import annotations

import json
import pathlib
import platform
import subprocess
import urllib.request

import numpy as np

import brush_agent as ba
from brush_agent.bench import sample_surface


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ROOT = REPO_ROOT / ".brush-bench-cache" / "external"
ROOT.mkdir(parents=True, exist_ok=True)

ITEMS = [
    ("ArmChair", "ArmChair_seed0", "ArmChairFactory"),
    ("CoffeeTable", "CoffeeTable_seed0", "CoffeeTableFactory"),
    ("SimpleDesk", "SimpleDesk_seed0", "SimpleDeskFactory"),
    ("DeskLamp", "DeskLamp_seed0", "DeskLampFactory"),
    ("Sofa", "Sofa_seed0", "SofaFactory"),
    ("LargeShelf", "LargeShelf_seed0", "LargeShelfFactory"),
]


def main() -> None:
    npx = "npx.cmd" if platform.system() == "Windows" else "npx"

    seed_glb = ROOT / "seed_placeholder.glb"
    b = ba.MeshBuilder()
    b.box(-0.1, -0.1, 0.0, 0.1, 0.1, 0.1, ba.srgb(128, 128, 128))
    b.write_glb(seed_glb)

    codebench_tasks = []
    meshcoder_tasks = []

    for short_name, bench_dir, data_dir in ITEMS:
        base_bench = f"https://huggingface.co/datasets/YipengGao/3DCode/resolve/main/3DCodeBench/{bench_dir}"
        base_data = f"https://huggingface.co/datasets/YipengGao/3DCode/resolve/main/3DCodeData/{data_dir}"
        out_dir = ROOT / short_name
        out_dir.mkdir(parents=True, exist_ok=True)

        desc = urllib.request.urlopen(f"{base_bench}/prompt_description.txt", timeout=20).read().decode("utf-8").strip()
        instr = urllib.request.urlopen(f"{base_bench}/prompt_instruction.txt", timeout=20).read().decode("utf-8").strip()

        raw_dl = out_dir / f"{short_name}_dl.glb"
        gt_glb = out_dir / f"{short_name}_gt_clean.glb"
        if not raw_dl.is_file():
            urllib.request.urlretrieve(f"{base_data}/{data_dir}_geo.glb", raw_dl)
        if not gt_glb.is_file():
            subprocess.run(
                [npx, "--yes", "@gltf-transform/cli", "dequantize", str(raw_dl), str(gt_glb)],
                check=True,
                capture_output=True,
                text=True,
            )

        gt_info = ba.inspect_glb(gt_glb)
        print(f"{short_name:12s}: {gt_info['vertices']:6d} verts, {gt_info['faces']:6d} faces, size_m={gt_info['size_m']}")

        codebench_tasks.append({
            "id": f"3dcodebench_{short_name.lower()}",
            "category": "3dcodebench_official",
            "input_glb": str(seed_glb),
            "target_glb": str(gt_glb),
            "tau": 0.10,
            "prompt": (
                "Replace the placeholder cube with the following 3D object (in meters, Z-up, resting on z=0, centered on XY). "
                f"Description: {desc} Instruction: {instr}"
            ),
        })

        pc_glb = out_dir / f"{short_name}_pointcloud.glb"
        mesh = ba.read_glb(gt_glb, to_z_up=True)
        pts, cols = sample_surface(mesh, n_samples=8193, seed=42)
        tris = np.arange(len(pts), dtype=np.int32).reshape(-1, 3)
        ba.write_glb(pc_glb, pts, tris, cols, from_z_up=True, colors_linear=True)

        meshcoder_tasks.append({
            "id": f"meshcoder_{short_name.lower()}",
            "category": "meshcoder_protocol",
            "input_glb": str(pc_glb),
            "target_glb": str(gt_glb),
            "tau": 0.08,
            "prompt": (
                f"input.glb is an unstructured 3D point cloud of a {short_name}. "
                "Analyze the point cloud coordinates in input.glb using ba.load_glb_points('input.glb') and numpy "
                "(slice height bands, bounding boxes, and clusters), then reconstruct it as a clean, structured, "
                "multi-part 3D mesh using ba.MeshBuilder matching its exact dimensions, proportions, parts, and position. "
                "Do NOT use fastpass (this is an object, not a room)."
            ),
        })

    (ROOT / "suite_3dcodebench.json").write_text(
        json.dumps({"name": "3dcodebench-official-6", "tasks": codebench_tasks}, indent=2),
        encoding="utf-8",
    )
    (ROOT / "suite_meshcoder.json").write_text(
        json.dumps({"name": "meshcoder-protocol-6", "tasks": meshcoder_tasks}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote suite_3dcodebench.json and suite_meshcoder.json in {ROOT}")


if __name__ == "__main__":
    main()
