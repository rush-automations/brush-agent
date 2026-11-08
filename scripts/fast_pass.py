"""Fast pass on the Brush scan loaded in Blender — no LLM, ~seconds.

Ways to run
-----------
* Blender UI: Scripting workspace > Text > Open > this file > Run Script (Alt+P).
  Edit the CONFIG block below to change settings.
* Command line on a saved .blend (writes nothing to disk unless --save):
    blender scene.blend -b --python scripts/fast_pass.py -- --save
* From an agent over MCP: exec(open(r"<repo>/scripts/fast_pass.py").read())

Options after `--`:  --no-photos  --no-occlusion  --no-backup  --dry-run  --save
                     --res 0.08   --report path.json
What it does: fits a rectangular room + furniture to the scan, paints floor/walls/ceiling
from the capture photos, and REPLACES BrushMesh geometry (a backup datablock is kept).
It never publishes to Brush.
"""

import os
import sys

# ---------------- CONFIG (used when run from Blender's text editor) ----------------
USE_PHOTOS = True
OCCLUSION = True
BACKUP = True
SURFACE_RES = 0.08  # metres between vertices on photo-coloured surfaces
DRY_RUN = False  # analyse + report only, don't touch BrushMesh
REPORT = None  # e.g. r"C:\temp\fast_pass_scene.json"
# ------------------------------------------------------------------------------------


def _repo_root() -> str:
    candidates = [os.environ.get("BRUSH_AGENT_REPO", "")]
    try:
        candidates.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    except NameError:
        pass
    try:
        import bpy

        for t in bpy.data.texts:
            if t.filepath and os.path.basename(t.filepath) == "fast_pass.py":
                candidates.append(os.path.dirname(os.path.dirname(bpy.path.abspath(t.filepath))))
    except ImportError:
        pass
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "brush_agent")):
            return c
    raise RuntimeError("Can't find the brush-agent repo; set BRUSH_AGENT_REPO to its path")


def main(argv=None):
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)
    import brush_agent as ba

    ba.reload()
    from brush_agent import fastpass

    args = argv if argv is not None else (sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    cfg = fastpass.FastPassConfig(
        use_photos=USE_PHOTOS and "--no-photos" not in args,
        occlusion=OCCLUSION and "--no-occlusion" not in args,
        surface_res=float(args[args.index("--res") + 1]) if "--res" in args else SURFACE_RES,
    )
    report = args[args.index("--report") + 1] if "--report" in args else REPORT
    scene = fastpass.run(
        cfg,
        backup=BACKUP and "--no-backup" not in args,
        report_path=report,
        dry_run=DRY_RUN or "--dry-run" in args,
    )
    x0, x1, y0, y1 = scene.extent
    kinds = {}
    for o in scene.objects:
        kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    print(f"[fast_pass] room {x1 - x0:.1f} x {y1 - y0:.1f} x {scene.height:.1f} m, heading {scene.frame['x_axis_deg']:.1f} deg")
    print(f"[fast_pass] walls built: {[w['side'] for w in scene.walls if w['present']]}  objects: {kinds}")
    for n in scene.notes:
        print(f"[fast_pass] {n}")
    if "--save" in args:
        import bpy

        bpy.ops.wm.save_mainfile()
        print(f"[fast_pass] saved {bpy.data.filepath}")
    return scene


if __name__ == "__main__" or "bpy" in sys.modules:
    main()
