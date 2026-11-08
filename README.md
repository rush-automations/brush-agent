# brush-agent

Tools and skills that let an AI agent (Claude Code or similar) drive a live Blender over MCP to
**clean up and augment [Brush](https://brush-reality-capture.com) scans** — turning a blocky phone
reconstruction into a clean, demo-ready model that is still grounded in the capture photos, and
handing it back to Brush through the Brush Blender add-on.

```
Brush scan ──pull──▶ BrushMesh in Blender ──agent + brush_agent──▶ clean BrushMesh ──publish──▶ Brush
                         ▲  capture cameras + photos ground every measurement
```

## What's here

| Path | What it is |
|---|---|
| `.claude/skills/blender-brush-setup/` | Skill: connect Blender MCP + Brush add-on, load the toolkit |
| `.claude/skills/brush-scan-cleanup/` | Skill: the end-to-end rebuild workflow, rules and gotchas |
| `brush_agent/` | Python package used *inside* Blender via `execute_blender_code` |
| `scripts/fast_pass.py` | **No-LLM fast pass**: run in Blender against the loaded scan (~2-3 s) |
| `examples/` | Worked recipes for two real scans (retail forum, café + work area) |
| `docs/case-studies.md` | Numbers, mistakes and fixes from those scans |
| `tests/` | Unit tests for the pure-numpy geometry (no Blender needed) |

### `brush_agent` modules

* `frame` — `RoomFrame`: right-handed room coordinates fitted to a wall (`from_wall`), world ⇄ room.
* `scan` — BrushMesh points/colours, RANSAC wall lines, floater filtering, height bands, plan/elevation rasters.
* `photos` — capture camera models, project/unproject pixels, photo mosaic on a wall plane.
* `builder` — `MeshBuilder`: boxes, bars, cylinders, rings, discs, baked-gradient grids, tiled floors,
  slat walls; writes into BrushMesh with per-vertex `Col` + three Col-driven materials; in-place edits.
* `brush` — Brush add-on access: scan state, capture download, BrushMesh backup/restore, guarded publish.
* `verify` — look through capture cameras (save/restore the user's camera), scene report.
* `fastpass` — deterministic scan → clean room: floor/ceiling/walls fitted from points and coloured
  from the capture photos (depth-tested), furniture from a height map. Returns a JSON scene description.

## Fast pass (no LLM)

```bash
# in Blender: Scripting > Open scripts/fast_pass.py > Run Script   — or headless:
blender scene.blend -b --python scripts/fast_pass.py -- --report scene.json   # add --save to keep it
```

Options: `--no-photos`, `--no-occlusion`, `--no-backup`, `--dry-run`, `--res 0.08`. It replaces BrushMesh
(backup kept), never publishes. The same pipeline ships in the Brush Blender extension as the
**Fast pass** / **Restore** buttons (`brush/blender/brush_blender/fastpass*.py`) — that copy is what
end users run; keep the two in step when changing the algorithm. Measured on the two case-study
scans: 0.5-0.6 s analysis, ~1.5 s photo download, ~0.3 s build.

## Setup

1. **Blender** (tested on 5.2 LTS) with the **Brush** add-on signed in and a scan pulled
   (Brush sidebar tab → Connect → pick scan → Pull → Load captures).
2. **Blender MCP**: install `addon.py` from [blender-mcp](https://github.com/ahujasid/blender-mcp)
   in Blender and click *Connect to MCP server*; register the server with your agent:
   `claude mcp add blender -- uvx blender-mcp`, then restart the agent.
3. **Load the toolkit inside Blender** (the agent does this through MCP):

   ```python
   import sys; sys.path.insert(0, r"C:\path\to\brush-agent")
   import brush_agent as ba; ba.reload()
   print(ba.scan_state())
   ```

Details and Windows/Store-app quirks: `.claude/skills/blender-brush-setup/SKILL.md`.

## Minimal example

```python
import brush_agent as ba
frame = ba.RoomFrame.from_wall(p0=(-7.5, 8.46), p1=(-2.08, -12.9), viewer_xy=(-1.4, -1.6), floor_z=-1.44)
ba.backup_brushmesh()
b = ba.MeshBuilder()
b.tiled_floor(-6, 6, -8, 0, tile=(1.2, 0.6))
b.box(-6, 0, 0, 6, 0.3, 5.6, ba.srgb(40, 52, 54))         # feature wall
b.write(frame)                                             # replaces BrushMesh geometry
```

Publishing back to Brush replaces the scan on the user's account:
`ba.publish(confirm=True)` — only with the user's explicit go-ahead.

## Development

```bash
uv run --group dev pytest        # geometry tests, no Blender required
```

Blender-side smoke test (headless, never touches your files): build both recipes into a throwaway
object with `blender -b --factory-startup --python <script>` — verified on Blender 5.2.3 LTS
(Python 3.13). On the Microsoft Store build use the `blender-launcher.exe` app alias; it detaches
from the console, so have the script write its output to a file.

Blender files, scan exports, photos and renders are git-ignored — keep the repo to code, skills and docs.
