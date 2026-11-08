# brush-agent — agent notes

This repo is a toolkit for agents editing Brush scans in a live Blender over MCP.

- Start with the skills: `.claude/skills/blender-brush-setup/SKILL.md` (connect, load toolkit),
  then `.claude/skills/brush-scan-cleanup/SKILL.md` (the rebuild workflow).
- Inside Blender: `sys.path.insert(0, <this repo>)`, `import brush_agent as ba; ba.reload()`.
- Rules that came from the user:
  - Modify **BrushMesh** only; leave no new objects (helpers, lights, cameras) in the scene.
  - Back up BrushMesh before replacing it; never publish to Brush or save the .blend without asking.
  - Ground the model in the capture photos and verify by looking through capture cameras.
- Keep `brush_agent` importable outside Blender: import `bpy`/`bmesh`/`mathutils` inside functions.
  Run `uv run --group dev pytest` after changing pure-numpy code.
- When a new scan teaches something, add a recipe under `examples/` and a section in
  `docs/case-studies.md`, and fold general lessons into the cleanup skill.
- Never commit `.blend` files, photos, renders or scan exports (see `.gitignore`).
