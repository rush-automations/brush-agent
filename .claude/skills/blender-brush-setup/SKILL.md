---
name: blender-brush-setup
description: Connect an agent to the user's live Blender over MCP and to the Brush add-on, and load the brush_agent toolkit. Use when Blender tools (mcp__blender__*) are missing, return "Not connected to Blender", or before any Brush scan work in a new session.
---

# Connecting to Blender + Brush

Goal: `mcp__blender__*` tools work, the Brush add-on is signed in with a scan pulled, and
`brush_agent` imports inside Blender.

## 1. Check what's there (don't guess)

```powershell
claude mcp list                                  # is a "blender" server registered / connected?
Get-Process blender                              # is Blender running?
Get-NetTCPConnection -LocalPort 9876 -State Listen   # is the Blender-side MCP addon listening?
```

If the `mcp__blender__*` tools are already listed as available, skip to step 4.

## 2. Blender side: MCP add-on (port 9876)

The server is the open-source **blender-mcp** (PyPI `blender-mcp`, repo ahujasid/blender-mcp).
The Blender half is a single `addon.py`.

* Download — the user runs it (`!` prefixes run in **bash**, so use `$USERPROFILE`, not `$env:...`):
  `! curl -L -o "$USERPROFILE/Downloads/addon.py" https://raw.githubusercontent.com/ahujasid/blender-mcp/main/addon.py`
  Verify it is Python (starts with a comment + `import bpy`), ~300 KB — not an HTML error page.
* Install: Edit > Preferences > Add-ons > ▾ > *Install from Disk…* > enable **Blender MCP**.
* Start: 3D viewport > `N` sidebar > **BlenderMCP** tab > *Connect to MCP server*.
  Confirm with the port check above.

## 3. Agent side: register the server, then restart Claude Code

`claude mcp add blender -- uvx blender-mcp` — registering a third-party server may be blocked by
auto-mode; if so, ask the user to run it with `!`. New MCP tools only appear after restarting
Claude Code. `/mcp` shows connection state.

## 4. Verify

1. `mcp__blender__get_addon_status` — Blender version, addon/server protocol match.
2. Brush add-on present and signed in:

```python
import bpy, addon_utils
print([m.__name__ for m in addon_utils.modules() if "brush" in m.__name__.lower()])
p = bpy.context.scene.brush; print(p.email, p.scan_id, p.status, len(p.scan_items), len(p.capture_items))
```

If not signed in / no scan: ask the user to use the Brush sidebar tab (Connect, pick scan,
Pull, Load captures). Never type their password yourself.

## 5. Load the toolkit inside Blender

```python
import sys; REPO = r"C:\Users\<user>\...\brush-agent"   # this repo's path
sys.path.insert(0, REPO)
import brush_agent as ba; ba.reload()
print(ba.scan_state())
```

`ba.reload()` re-imports after you edit the package. Recipes: `from examples import macys_cafe`.

## Environment gotchas (Windows)

* **Microsoft Store Blender** (`C:\Program Files\WindowsApps\BlenderFoundation...`) redirects
  AppData: add-ons live under
  `%LOCALAPPDATA%\Packages\BlenderFoundation.Blender_<id>\LocalCache\Roaming\Blender Foundation\Blender\<ver>\`.
  From Blender's own Python the normal `%APPDATA%` path works; from your shell use the redirected one.
* Blender's Python can read/write your scratchpad and this repo — exchange files (photos, PNG
  plots, .npy) through the scratchpad instead of printing large arrays.
* "Not connected to Blender" mid-session = Blender was closed or the addon stopped. Ask the
  user to reopen and click *Connect to MCP server*; unsaved work in that Blender is gone.
* Blender 5.x: EEVEE engine id is `BLENDER_EEVEE` (not `_NEXT`); read enums, assign in try/except.
