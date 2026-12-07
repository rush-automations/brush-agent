# brush-agent

A terminal coding agent and **GLB → GLB** geometry toolkit for cleaning up, rebuilding, and augmenting [Brush](https://brush-reality-capture.com) meshes.

```
input.glb + prompt ──▶ native Python or OpenCode + brush_agent ──▶ output.glb
```

No Blender required. Every mesh stays in Brush's native binary GLB format (right-handed `+Y` up, meters, per-vertex sRGB colors in `COLOR_0`), making `brush-agent` a clean plug-and-play drop-in alongside Brush's existing sandbox agent.

## Quick start

### Install

1. For the optional OpenCode backend, install the [OpenCode CLI](https://opencode.ai):
   ```bash
   npm install -g opencode-ai
   ```
2. Install `brush-agent` (add `--extra cad` for optional [`build123d`](https://build123d.readthedocs.io/en/latest/) B-rep CAD support on Python 3.11–3.13):
   ```bash
   uv sync
   # or with build123d CAD support:
   uv sync --extra cad
   ```

### Terminal chat with local Ollama and Brush

Start Ollama with `bonsai-2:27b` installed (`ollama pull bonsai-2:27b`). From this checkout, install the terminal command, sign in, and start a conversation:

```sh
uv tool install --editable .
brush-agent setup
brush-agent chat
```

Setup opens Brush in your browser and verifies the connection (`brush-agent setup --reauth` signs in again, and `--logout` clears saved credentials). Chat reuses the OAuth login stored under `~/.brush-agent/oauth/`. The default and only preconfigured MCP server is [hosted Brush](https://brush-reality-capture.com/mcp). You can also set `BRUSH_API_KEY` to use a bearer key. For a different Brush instance, set `BRUSH_MCP_URL` and use credentials for that instance.

You can ask follow-up questions in the same session or give a single request on the command line:

```sh
brush-agent chat "List my Brush scenes"
brush-agent chat "Download my Workshop scene, add a workbench, and save the edit locally as workshop.glb"
brush-agent chat --no-brush "Make a blue ceramic vase and save it as vase.glb"
```

The agent can inspect a Brush scene, view its preview, download its editable surface, and publish a requested revision with the download's ETag. GLB modeling uses the benchmark's **Lean Native + Vision** preset with MeshBuilder, edit operations, scene inspection, multi-view visual feedback, temperature `0.0`, and reasoning effort `none`. [Benchmark results](docs/benchmarks.md)

Start chat in the directory where you want to work. Local coding requests can execute Python with your terminal user's permissions. Type `/help` for commands (`/tools`, `/servers`, `/vision [on|off]`, `/clear`, `/exit`). Use `--no-vision` for text-only operation, `--max-turns` to adjust geometry passes, `--model` for another tool-capable Ollama model, and `--ollama-url` or `OLLAMA_HOST` to select the host.

To supply your own MCP server list, pass `--mcp-config path/to/mcp.json` or save it at `~/.brush-agent/mcp.json`. Each entry under `mcpServers` takes a Streamable HTTP `url` with optional `headers`, or a stdio `command` with optional `args`, `cwd`, and `env`. Header and environment values support `${VARIABLE}` references.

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

### Mini Brush Studio (interactive web demo)

Run a local mini version of Brush Studio powered by `brush-3d` (`brush-wasm` + `@brush/web-editor`) and `brush-agent` without modifying production Brush:

```bash
# Build the frontend once (reads brush-3d from ../brush-3d)
cd studio && npm install && npm run build && cd ..

# Launch the local studio server (http://127.0.0.1:8765)
uv run brush-agent studio

# Or expose on your LAN / Tailscale network (binds 0.0.0.0 and prints your Tailscale & LAN URLs)
uv run brush-agent studio --network --port 8765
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
| `brush_agent/cli.py` | `brush-agent` CLI, including interactive `chat`, `setup`, `run`, `fastpass`, and `inspect` |
| `brush_agent/terminal.py` | Interactive Ollama + MCP terminal coding agent (`bonsai-2:27b`, Lean Native + Vision) |
| `brush_agent/mcp_client.py` | Streamable HTTP + stdio MCP discovery and tool dispatch (`~/.brush-agent/mcp.json`) |
| `brush_agent/brush_auth.py` | Browser OAuth 2.1 + PKCE token store for hosted Brush MCP (`~/.brush-agent/oauth/`) |
| `brush_agent/brush_files.py` | Signed GLB download/upload helpers with ETag concurrency for Brush MCP |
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
