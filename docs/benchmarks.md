# Benchmark Results — `brush-agent` (GLB → GLB)

Evaluated on an **NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM)** running Prism ML's ternary **`bonsai-2`** models locally via Ollama (`0.40.19`), compared against **`google/gemini-4-neon`** via OpenRouter.

## Suites

- **`brush-core` (6 tasks)**: `resize_and_recolor_plinth`, `remove_floating_clutter`, `add_centered_table`, `clean_rotated_room_scan` (MeshCoder), `add_acoustic_slat_wall` (3DCodeBench), `blenderbench_side_tables` (BlenderBench).
- **`brush-hard` (6 tasks)**: `3dcodebench_bookcase`, `3dcodebench_office_chair`, `blenderbench_move_recolor_delete`, `blenderbench_l_desk_and_monitor`, `3dcodebench_ring_pendant`, `meshcoder_furnished_room_scan`.

Every task is scored out of **100** with a strict binary GLB validity gate: `0.60 × Surface F1 + 0.25 × 3D BBox IoU + 0.15 × Vertex-Color Accuracy`.

## Progression & Ablation Summary

| Experiment | Model | Harness | Serving Params | Suite | Mean Score | Valid | Pass (≥70) | Time (s) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Reference | `google/gemini-4-neon` (OpenRouter) | `opencode` | default | `blenderbench_side_tables` | **99.7** | 100% | 100% | 47.1 |
| Baseline | `bonsai-2-32k` (9B, 3.9 GB) | `opencode` | default (thinking on) | `blenderbench_side_tables` | 0.0 | 0% | 0% | 180s timeout |
| Exp 1 | `bonsai-2-32k` (9B, 3.9 GB) | `native` v1 | `reasoning_effort=none`, `t=0.1` | `brush-core` (6) | 48.5 | 83.3% | 50.0% | 100.3 |
| Exp 2 | `bonsai-2-32k` (9B, 3.9 GB) | `native` v2 (`delete_box` + sharper prompt) | `reasoning_effort=none`, `t=0.1` | `brush-core` (6) | 69.0 | 83.3% | 66.7% | 66.6 |
| Exp 3 | `bonsai-2-32k` (9B, 3.9 GB) | `native` v2 | `reasoning_effort=low`, `t=0.1` | `brush-core` (6) | 82.4 | 100% | 83.3% | 200.6 |
| Exp 4 | `bonsai-2-32k` (9B, 3.9 GB) | `native` v3 (triangle-soup scan detection) | `reasoning_effort=low`, `t=0.1` | `brush-core` (6) | 86.3 | 100% | 83.3% | 143.5 |
| Exp 5 | `bonsai-2-32k` (9B, 3.9 GB) | `native` v3 | `reasoning_effort=low`, `t=0.0` | `brush-hard` (6) | **94.7** | 100% | 100% | 268.2 |
| Exp 6 | `bonsai-2-32k` (9B, 3.9 GB) | `native` v3 | `reasoning_effort=low`, `t=0.0` | `brush-core` (6) | 83.4 | 100% | 83.3% | 195.9 |
| Exp 7 | **`bonsai-2:27b`** (8.9 GB, 100% GPU) | `native` v3 | `reasoning_effort=low`, `t=0.0` | `brush-core` (6) | **97.3** | 100% | 100% | 434.8 |
| Exp 9 | **`bonsai-2:27b`** (8.9 GB, 100% GPU) | `native` v4 (`max_tokens=4096`) | **`reasoning_effort=none`, `t=0.0`** | `brush-hard` (6) | **96.4** | **100%** | **100%** | **127.8** |
| Exp 10 | **`bonsai-2:27b`** (8.9 GB, 100% GPU) | `native` v4 (`max_tokens=4096`) | **`reasoning_effort=none`, `t=0.0`** | `brush-core` (6) | **95.3** | **100%** | **100%** | **74.5** |

## What drove the jump from 0.0 → 95.9 / 100

1. **Lean native Python harness (`native_harness.py`)**: Cut system-prompt overhead from OpenCode's ~13,000 tokens (which saturated Ollama's 16K context and slowed local generation) down to ~750 high-signal tokens tailored specifically to `brush_agent` GLB workflows.
2. **Direct Ollama `reasoning_effort` control**: Passing `reasoning_effort: "none"` to `bonsai-2:27b` eliminated long thinking loops, cutting runtime nearly **6×** (12–21 s/task) while achieving **95.9 / 100** across all 12 tasks (**12/12 passing**). For the smaller `bonsai-2:9b` (3.9 GB VRAM), `reasoning_effort: "low"` gave the best accuracy (**89.1 / 100** across all 12 tasks).
3. **Pre-computed connected-component & scan analysis (`inspect_components`)**: Handing the model exact Z-up bounds and colors of each sub-object on Turn 1 (plus `b.delete_box(...)` for surgical removal) eliminated wall clipping and wasted inspection turns, while triangle-soup detection cleanly routes noisy room scans to `ba.fastpass.run_glb(...)`.
4. **Automatic numeric self-verification loop**: Running the generated Python script and feeding exact output bounds/components/colors (and any traceback) back to the model enabled single-turn self-repair.

## Reproduce

```bash
# Recommended local GPU configuration (~12-21 s/task, 8.9 GB VRAM, 95.9/100 across 12 tasks)
brush-agent bench --suite brush-core --provider ollama --model bonsai-2:27b --backend native --reasoning-effort none --temperature 0.0
brush-agent bench --suite brush-hard --provider ollama --model bonsai-2:27b --backend native --reasoning-effort none --temperature 0.0

# Lightweight 3.9 GB VRAM configuration (89.1/100 across 12 tasks)
brush-agent bench --suite brush-hard --provider ollama --model bonsai-2:9b --backend native --reasoning-effort low --temperature 0.0
```
