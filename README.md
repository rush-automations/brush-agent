# brush-agent

A **GLB → GLB** 3D coding agent and geometry toolkit for cleaning up, rebuilding, and augmenting [Brush](https://brush-reality-capture.com) meshes.

```
input.glb + prompt ──▶ OpenCode CLI (OpenRouter or Ollama) + brush_agent / build123d ──▶ output.glb
```

No Blender required. Every mesh stays in Brush's native binary GLB format (right-handed `+Y` up, meters, per-vertex sRGB colors in `COLOR_0`), making `brush-agent` a clean plug-and-play drop-in alongside Brush's existing sandbox agent.

## Quick start

### Install

1. Install the [OpenCode CLI](https://opencode.ai) (`opencode` on `PATH`):
   ```bash
   npm install -g opencode-ai
   ```
2. Install `brush-agent` (add `--extra cad` for optional [`build123d`](https://build123d.readthedocs.io/en/latest/) B-rep CAD support on Python 3.11–3.13):
   ```bash
   uv sync
   # or with build123d CAD support:
   uv sync --extra cad
   ```

### Run with OpenRouter

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
brush-agent run input.glb output.glb "clean up the walls and floor and add a conference table" \
  --provider openrouter \
  --model anthropic/claude-sonnet-4
```

You can also point `--openrouter-url` at a custom OpenRouter-compatible proxy (such as Brush's metered runtime proxy).

### Run locally with Ollama

```bash
ollama serve
ollama pull qwen2.5-coder:14b

brush-agent run input.glb output.glb "straighten the walls and remove floating scan noise" \
  --provider ollama \
  --model qwen2.5-coder:14b
```

### Fast pass & inspection (no LLM)

```bash
# Deterministic <1 s room + furniture cleanup (GLB -> GLB)
brush-agent fastpass input.glb output.glb --report scene.json

# Print GLB stats and render a 2x2 multi-view preview PNG
brush-agent inspect input.glb --preview preview.png
```

### Benchmarking local Ollama vs OpenRouter models

```bash
# Score the built-in 5-task GLB -> GLB suite ('brush-core') against a local Ollama model
brush-agent bench --provider ollama --model qwen2.5-coder:14b --out results_qwen14b.json

# Compare against an OpenRouter reference model or the deterministic fastpass baseline
brush-agent bench --provider openrouter --model anthropic/claude-sonnet-4 --out results_sonnet.json
brush-agent bench --provider fastpass

# Or point --suite at your own suite.json manifest (e.g. converted CADGenBench / real Brush scans)
brush-agent bench --suite path/to/suite.json --provider ollama --model qwen2.5-coder:14b
```

## Python API

```python
from brush_agent import HarnessConfig, run_glb_agent

result = run_glb_agent(
    "input.glb",
    "output.glb",
    "rebuild the room cleanly in architectural geometry",
    config=HarnessConfig(provider="openrouter", model="google/gemini-2.5-pro"),
)
print(result.stats)
```

Or use the geometry toolkit directly in scripts:

```python
import brush_agent as ba

xyz, rgb = ba.load_glb_points("input.glb")
frame = ba.RoomFrame.from_wall(p0=(-4.0, 3.0), p1=(4.0, 3.0), viewer_xy=(0.0, 0.0), floor_z=0.0)

b = ba.MeshBuilder()
b.tiled_floor(-4, 4, -5, 0)
b.box(-4, 0, 0, 4, 0.25, 3.0, ba.srgb(225, 222, 215))

# Optional: mix in precision B-rep CAD parts via build123d
# from build123d import Box, fillet
# top = fillet(Box(1.6, 0.8, 0.04).edges(), radius=0.015)
# b.add_build123d(top, ba.srgb(190, 145, 95), offset=(0.0, -2.2, 0.75))

b.write_glb("output.glb", frame)
ba.render_preview("output.glb", "preview.png")
```

## Modules

| Module | Purpose |
| --- | --- |
| `brush_agent/harness.py` | OpenCode CLI runner (`run_glb_agent`, `HarnessConfig`, `build_opencode_config`) for OpenRouter & Ollama |
| `brush_agent/cli.py` | `brush-agent` CLI (`run`, `fastpass`, `inspect`) |
| `brush_agent/glb.py` | Pure-NumPy binary GLB 2.0 I/O, `+Y`-up ⇄ `+Z`-up conversion, `inspect_glb`, `render_preview` |
| `brush_agent/builder.py` | Pure-NumPy `MeshBuilder` (primitives, `from_glb`, `write_glb`, `delete_where`, `add_build123d`) |
| `brush_agent/frame.py` | `RoomFrame`: right-handed room coordinates fitted to a wall |
| `brush_agent/scan.py` | RANSAC wall lines, floater filtering, height bands, plan/elevation rasters |
| `brush_agent/fastpass.py` | Deterministic scan → clean room (`analyze`, `build`, `run_glb`) |
| `brush_agent/photos.py` | Camera projection, pixel rays, wall-plane photo mosaics |

## Development

```bash
uv run --group dev pytest -v
```
