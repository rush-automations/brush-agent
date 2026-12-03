# brush-agent — agent notes

This repo is a **GLB → GLB** 3D coding agent and geometry toolkit powered by the OpenCode CLI (supporting OpenRouter and local Ollama).

- Core interface: `input.glb` + prompt → `output.glb` (binary glTF 2.0, right-handed `+Y` up, meters, per-vertex sRGB colors in `COLOR_0`).
- Keep `brush_agent` pure Python + NumPy so it works anywhere without Blender (`bpy`/`bmesh` imports stay lazy inside legacy Blender helpers only).
- Internal geometry modules (`RoomFrame`, `scan`, `fastpass`, `MeshBuilder`) operate in `+Z` up; `brush_agent/glb.py` handles the `+Y`-up ⇄ `+Z`-up conversion cleanly at the GLB boundary.
- Precision CAD parts can be built with [`build123d`](https://build123d.readthedocs.io/en/latest/) (optional `[cad]` extra) and merged via `MeshBuilder.add_build123d(...)`.
- Run `uv run --group dev pytest -v` after changing code.
- Never commit `.blend` files, `.glb` exports, photos, or renders (see `.gitignore`).
