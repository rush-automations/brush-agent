# Benchmark Results — `brush-agent` (GLB → GLB)

Evaluated on an **NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM)** running Prism ML's ternary **`bonsai-2`** models locally via Ollama (`0.40.19`), compared against **`google/gemini-4-neon`** via OpenRouter.

## Suites (20 tasks total)

- **`brush-core` (6 tasks)**: `resize_and_recolor_plinth`, `remove_floating_clutter`, `add_centered_table`, `clean_rotated_room_scan` (MeshCoder), `add_acoustic_slat_wall` (3DCodeBench), `blenderbench_side_tables` (BlenderBench).
- **`brush-hard` (6 tasks)**: `3dcodebench_bookcase`, `3dcodebench_office_chair`, `blenderbench_move_recolor_delete`, `blenderbench_l_desk_and_monitor`, `3dcodebench_ring_pendant`, `meshcoder_furnished_room_scan`.
- **`brush-real` (8 tasks)**: Natural-language, underspecified, rotated & multi-step tasks — `real_rotate_and_recolor_sofa`, `real_duplicate_colonnade`, `real_connect_staircase`, `real_framed_window_mullions`, `real_tiered_cylindrical_planter`, `real_halve_plinth_and_add_topper`, `real_open_corner_room_scan` (37° rotated 2-wall scan), and `real_clean_scan_and_add_table` (clean rotated scan + add aligned coffee table).

Every task is scored out of **100** with a strict binary GLB validity gate: `0.60 × Surface F1 + 0.25 × 3D BBox IoU + 0.15 × Vertex-Color Accuracy`.

## Final 20-Task Summary

| Model (100% GPU on RTX 4070 SUPER) | Harness & Serving Params | `brush-core` (6) | `brush-hard` (6) | `brush-real` (8) | **20-Task Mean** | Pass Rate (≥70) | Avg Time / Task |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`google/gemini-4-neon`** (OpenRouter ref) | `opencode` | 99.7 (`blenderbench_side_tables`) | — | — | ~99–100 ref | — | 47.1 s |
| **`bonsai-2:27b`** (8.9 GB VRAM) | **`native`, `reasoning_effort=none`, `t=0.0`** | **95.3** | **96.4** | **96.9** | **96.3 / 100** | **100% (20/20)** | **19.3 s** |
| **`bonsai-2-32k`** (9B, 3.9 GB VRAM) | `native`, `reasoning_effort=low`, `t=0.0` | **83.4** | **94.7** | **85.9** | **87.8 / 100** | **90% (18/20)** | **41.8 s** |

## Full Experiment Progression & Ablations

| Experiment | Model | Harness | Serving Params | Suite | Mean Score | Valid | Pass (≥70) | Time (s) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Reference | `google/gemini-4-neon` | `opencode` | default | `blenderbench_side_tables` | **99.7** | 100% | 100% | 47.1 |
| Baseline | `bonsai-2-32k` (9B) | `opencode` | default (thinking on) | `blenderbench_side_tables` | 0.0 | 0% | 0% | 180s timeout |
| Exp 1 | `bonsai-2-32k` (9B) | `native` v1 | `reasoning_effort=none`, `t=0.1` | `brush-core` (6) | 48.5 | 83.3% | 50.0% | 100.3 |
| Exp 2 | `bonsai-2-32k` (9B) | `native` v2 (`delete_box` + sharper prompt) | `reasoning_effort=none`, `t=0.1` | `brush-core` (6) | 69.0 | 83.3% | 66.7% | 66.6 |
| Exp 3 | `bonsai-2-32k` (9B) | `native` v2 | `reasoning_effort=low`, `t=0.1` | `brush-core` (6) | 82.4 | 100% | 83.3% | 200.6 |
| Exp 4 | `bonsai-2-32k` (9B) | `native` v3 (triangle-soup scan detection) | `reasoning_effort=low`, `t=0.1` | `brush-core` (6) | 86.3 | 100% | 83.3% | 143.5 |
| Exp 5 | `bonsai-2-32k` (9B) | `native` v3 | `reasoning_effort=low`, `t=0.0` | `brush-hard` (6) | **94.7** | 100% | 100% | 268.2 |
| Exp 6 | `bonsai-2-32k` (9B) | `native` v3 | `reasoning_effort=low`, `t=0.0` | `brush-core` (6) | 83.4 | 100% | 83.3% | 195.9 |
| Exp 7 | `bonsai-2:27b` | `native` v3 | `reasoning_effort=low`, `t=0.0` | `brush-core` (6) | **97.3** | 100% | 100% | 434.8 |
| Exp 8 | `bonsai-2:27b` | `native` v3 (`max_tokens=2048`) | `reasoning_effort=low`, `t=0.0` | `brush-hard` (6) | 65.0 | 66.7% | 66.7% | 743.1 |
| Exp 9 | **`bonsai-2:27b`** | `native` v4 (`max_tokens=4096`) | `reasoning_effort=none`, `t=0.0` | `brush-hard` (6) | **96.4** | **100%** | **100%** | **127.8** |
| Exp 10 | **`bonsai-2:27b`** | `native` v4 | `reasoning_effort=none`, `t=0.0` | `brush-core` (6) | **95.3** | **100%** | **100%** | **74.5** |
| Exp 11 | `bonsai-2:27b` | `native` v4 | `reasoning_effort=none`, `t=0.0` | `brush-real` (8) | 84.3 | 100% | 87.5% | 144.4 |
| Exp 12 | `bonsai-2-32k` (9B) | `native` v4 | `reasoning_effort=low`, `t=0.0` | `brush-real` (8) | 78.3 | 100% | 87.5% | 385.9 |
| Exp 13 | **`bonsai-2:27b`** | **`native` v5 (`build_room_builder`, `transform_box`, `duplicate_box`)** | `reasoning_effort=none`, `t=0.0` | `brush-real` (8) | **96.9** | **100%** | **100%** | **183.7** |
| Exp 14 | `bonsai-2-32k` (9B) | `native` v5 | `reasoning_effort=low`, `t=0.0` | `brush-real` (8) | **85.9** | 100% | 87.5% | 372.9 |
| Exp 15 | `bonsai-2:27b` | `native` v5 + `--vision` ablation | `reasoning_effort=none`, `t=0.0`, `vision=True` | `brush-core` (6) | 95.2 | 100% | 100% | 154.9 |

## Key Engineering Insights

1. **Lean native Python harness (`native_harness.py`)**: Cutting prompt overhead from OpenCode's ~13,000 tokens down to ~850 domain-specific tokens unlocked 100% GPU speed and eliminated context saturation.
2. **Direct Ollama `reasoning_effort` control**: On `bonsai-2:27b`, setting `reasoning_effort="none"` + `temperature=0.0` achieved **96.3 / 100 across all 20 tasks (20/20 passing)** in **19.3 s/task** (nearly 6× faster than `reasoning_effort="low"`). On `bonsai-2:9b` (3.9 GB VRAM), `reasoning_effort="low"` reached **87.8 / 100 across all 20 tasks (18/20 passing)**.
3. **High-level 3D scene-editing & scan-augmentation primitives**:
   - `inspect_components()` + `delete_box()` / `transform_box()` / `duplicate_box()` lifted `real_rotate_and_recolor_sofa` on `bonsai-2:9b` from `71.7 → 97.6` and on `bonsai-2:27b` from `93.1 → 97.6`.
   - `fastpass.build_room_builder()` lifted `real_clean_scan_and_add_table` on `bonsai-2:27b` from `15.2 → 92.2`.
4. **Vision ablation (`--vision`)**: Adding 256×256 preview PNGs doubled latency (`74.5 s → 154.9 s`) with identical accuracy (`95.3 → 95.2`) because exact JSON component bounds/sizes/colors already carry higher spatial precision; `--vision` remains opt-in for subjective visual inspection tasks.

## Reproduce

```bash
# Recommended local GPU config (~19 s/task, 8.9 GB VRAM, 96.3/100 across 20 tasks)
brush-agent bench --suite brush-core --provider ollama --model bonsai-2:27b --backend native --reasoning-effort none --temperature 0.0
brush-agent bench --suite brush-hard --provider ollama --model bonsai-2:27b --backend native --reasoning-effort none --temperature 0.0
brush-agent bench --suite brush-real --provider ollama --model bonsai-2:27b --backend native --reasoning-effort none --temperature 0.0
```

## External Benchmark Validation (`YipengGao/3DCode` & MeshCoder Protocol)

Evaluated 5 local Ollama models on an **NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM, Driver `610.88`, Ollama `0.40.19`–`0.40.21`, Python `3.14.3`)** across 6 unseen official **3DCodeBench** objects (`ArmChair`, `CoffeeTable`, `SimpleDesk`, `DeskLamp`, `Sofa`, `LargeShelf`) with verbatim official prompts and dequantized `_geo.glb` ground truth:

| Model (Ollama, RTX 4070 SUPER) | Weight Size & Quant | MeshCoder (8,193-pt cloud, τ=0.08 m) | 3DCodeBench Official (text → GLB, τ=0.10 m) |
| :--- | :---: | :---: | :---: |
| **`bonsai-2:27b` (lean native, ~850 tok)** | **8.3 GB (1.58-bit)** | **91.5 / 100** (6/6 valid, 26.6 s/task) | **48.8 / 100** (6/6 valid, 31.7 s/task) |
| `bonsai-2:27b` (expanded `+modifiers`, ~1,450 tok) | 8.3 GB (1.58-bit) | 84.8 / 100 (3-obj subset, 45.5 s/task) | 34.6 / 100 (5/6 valid, 91.7 s/task) |
| `bonsai-2:27b` (OpenCode CLI, ~13,000 tok) | 8.3 GB (1.58-bit) | 0.0 / 100 (0/6 valid, 59.3 s/task) | 0.0 / 100 (0/6 valid, 42.6 s/task) |
| `bonsai-2:9b` (`bonsai-2-32k`) | 3.2 GB (1.58-bit) | 61.1 / 100 (6/6 valid, 81.0 s/task) | 20.7 / 100 (4/6 valid, 82.6 s/task) |
| `qwen2.5-coder:7b` | 4.7 GB (Q4_K_M) | 40.1 / 100 (4/6 valid, 30.9 s/task) | 21.5 / 100 (6/6 valid, 12.0 s/task) |
| `qwen2.5-coder:14b` | 9.0 GB (Q4_K_M) | 29.8 / 100 (2/6 valid, 2× HTTP 500 OOM) | 30.0 / 100 (6/6 valid, 51.3 s/task) |
| `mimo-v2.6:latest` | 6.6 GB | 0.0 / 100 (0/6 valid, 179.3 s/task) | 20.9 / 100 (3/6 valid, 113.0 s/task) |

### Fixed-Model 5-Harness Ablation (`bonsai-2:27b`, 3-Object Subsets)

| Harness Configuration | MeshCoder (`DeskLamp`, `LargeShelf`, `Sofa`) | 3DCodeBench (`CoffeeTable`, `SimpleDesk`, `LargeShelf`) |
| :--- | :---: | :---: |
| Bare Python (`trimesh`, 0 tools) | 23.5 / 100 (1/3 valid, 384 s) | 17.8 / 100 (1/3 valid, 841 s) |
| `MeshBuilder` Only (no Turn-1 inspect) | 0.0 / 100 (0/3 valid, 337 s) | **48.3 / 100** (3/3 valid, **64 s**) |
| Lean Native (`+scene_inspect`) | 55.0 / 100 (2/3 valid, 155 s) | 27.7 / 100 (2/3 valid, 159 s) |
| Full + Modifiers (`+modifiers`, `+fastpass`) | 84.8 / 100 (3/3 valid, **137 s**) | 47.8 / 100 (3/3 valid, 231 s) |
| Lean + Vision (256×256 PNG loop) | **85.3 / 100** (3/3 valid, 574 s) | 36.8 / 100 (3/3 valid, 270 s) |

### Official 3DCodeBench `text_to_3D` (30-Category Stratified Slice, Unmodified `shape_chamfer.py`)

Evaluated `brush-agent`'s default **Lean Native** preset (`bonsai-2:27b`, `enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"]`, `reasoning_effort=none`, `temperature=0.0`, `vision=False`) across **30 evenly stratified categories** out of all 212 in [`YipengGao/3DCode`](https://huggingface.co/datasets/YipengGao/3DCode) (`prompt_description.txt` → GLB), and scored directly with unmodified [`gaoypeng/3dcodebench/metrics/shape_chamfer.py`](https://github.com/gaoypeng/3dcodebench/blob/main/metrics/shape_chamfer.py) (8,192 unit-sphere-normalized surface points and 4-yaw alignment; lower L2 Chamfer is better):

| Metric (`brush-agent-bonsai2-27b`, 30 categories) | Value |
| :--- | :---: |
| **Valid GLBs** | **28 / 30 (93.3%)** (`Boulder` & `GlobularBaseCactus` failed) |
| **`CD yaw-min` (conditional mean / penalized mean)** | **0.0353** / **0.0471** |
| **`CD yaw-min` (median / min / max)** | **0.0260** / `0.0007` / `0.1415` |
| **Raw unaligned `CD` (conditional / penalized)** | `0.0438` / `0.0585` |
| **Mean wall-clock time / category (RTX 4070 SUPER)** | `122.1 s` (`3,662.9 s` total) |

- **Best 5 (`cd_yawmin`):** `CabinetDoorIkea` (`0.0007`), `Wineglass` (`0.0097`), `RangeHood` (`0.0108`), `Seaweed` (`0.0121`), `Leaf` (`0.0130`).
- **Worst 5 valid (`cd_yawmin`):** `AgaveMonocot` (`0.0560`), `FruitBlackberry` (`0.0631`), `Dragonfly` (`0.0632`), `CoffeeTable` (`0.0817`), `Blanket` (`0.1415`).
- **Artifacts & interactive visual comparison:** [Visual HTML report (`index.html`)](results/external/3dcodebench_official_30/index.html) · [Raw `shape_chamfer.json`](results/external/3dcodebench_official_30/shape_chamfer.json) · [Category slice (`slice_30.json`)](results/external/3dcodebench_official_30/slice_30.json)

```bash
# Reproduce the official 30-category 3DCodeBench Chamfer evaluation & visual report
uv run python scripts/run_3dcb_official.py --prepare-only
uv run python scripts/run_3dcb_official.py --run-only --resume
uv run python .brush-bench-cache/public_evals/3dcodebench/metrics/shape_chamfer.py \
  --results-root .brush-bench-cache/public_evals/3dcb_eval/results/text_to_3D \
  --data-root .brush-bench-cache/public_evals/3dcb_eval/data \
  --model brush-agent-bonsai2-27b
uv run python scripts/build_3dcb_preview.py --out-dir docs/results/external/3dcodebench_official_30 --img-subdir views --img-format webp --skip-chamfer
```

### Full Replication on Your Own GPU

Raw measurement JSON files for all 46 runs are checked into `docs/results/`.

```bash
# 1. Install dependencies
uv sync

# 2. Pull local models in Ollama (all <= 9.0 GB)
ollama pull bonsai-2:27b
ollama pull bonsai-2:9b
ollama pull qwen2.5-coder:14b
ollama pull qwen2.5-coder:7b

# 3. Download & decode the 6 official YipengGao/3DCode objects (requires Node/npx)
uv run python scripts/build_external_suites.py

# 4. Run the 5-model standard sweep, 5-harness fixed-model sweep, and OpenCode baseline
uv run python scripts/run_standard_evals.py
uv run python scripts/run_harness_ablation_visuals.py
uv run python scripts/run_opencode_bonsai27b.py

# 5. Regenerate all SVG/PNG figures, 3D comparison renders, and the 14-slide poster deck
uv run --with matplotlib --with pillow python scripts/generate_figures.py --out-dir docs/figures
uv run --with matplotlib --with pillow python scripts/render_visual_comparisons.py
uv run --with python-pptx --with pillow python scripts/build_poster_pptx.py
```
