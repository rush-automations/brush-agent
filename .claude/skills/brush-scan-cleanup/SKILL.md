---
name: brush-scan-cleanup
description: Turn a blocky Brush phone scan (BrushMesh in Blender) into a clean, demo-ready interior that stays grounded in the capture photos, writing the result into BrushMesh itself. Use when asked to clean up, rebuild, beautify, or augment a Brush scan/mesh, or to model a scanned room from its captures.
---

# Brush scan -> clean, grounded interior

Prereq: the `blender-brush-setup` skill (MCP connected, Brush signed in, scan pulled, captures
loaded, `import brush_agent as ba`). Worked examples: `examples/apple_forum.py`,
`examples/macys_cafe.py`; numbers and mistakes in `docs/case-studies.md`.

## Non-negotiables

1. **Write into `BrushMesh` only.** No new objects in the final scene — not helper meshes, not
   lights, not cameras, not empties. Build with `ba.MeshBuilder` and `write()` into BrushMesh.
   (A user rejected a first pass that built 141 separate objects.) Material datablocks are fine.
2. **Back up first:** `ba.backup_brushmesh()` (fake-user mesh datablock, not an object).
3. **Never publish without explicit approval.** Publish replaces the scan on the user's Brush
   account. `ba.publish(confirm=True)` only after they say so. Don't save the .blend unasked.
4. **Ground every element in the photos**; say in your summary what is measured vs estimated.
5. **No brand marks.** Generic screen graphics/signage; don't recreate logos.

## What survives a publish (design for it)

The add-on uploads the *evaluated* BrushMesh as fan-triangulated PLY with **one sRGB colour per
vertex** from the active colour attribute. Lost: materials, textures, UVs, lights, other objects.
So: bake every colour into `Col` (builder does this), give each primitive its own vertices,
and model detail as geometry (tiles over a grout bed, mullions, slats, clock numerals).
Use `ba.MeshBuilder.grid_quad(..., color_fn)` to bake gradients/graphics into vertex colours.
Emissive look in Blender = material slot 2 (`MX_Glow`); in Brush it's just a bright colour.

## Workflow

### 0. Optional: start from the fast pass
`fastpass.run(dry_run=True)` (or the extension's **Fast pass** button) gives a fitted room frame,
floor/ceiling heights, which walls exist and furniture boxes in ~1 s — a good starting point and
sanity check (`scene.frame` → `ba.RoomFrame(**...)`). Known weak spots: sheared scans bias the
heading a few degrees; clutter near walls and people at the capture spot can still become
objects; anything beyond the phone's depth is only photo colour. Hand-built recipes beat it on detail.

### 1. Inspect (2-3 calls)
- `ba.scan_state()`; BrushMesh vert/face counts; camera list (`ba.capture_cameras()`).
- `ba.download_captures(<scratchpad>/captures)` and **Read every photo**. Identify the space type,
  materials, repeated elements, furniture, light fixtures. Note what the user told you
  ("work area with desks near a coffee spot") — that sets priorities.
- Look at the scan: `ba.viewport_shading("SOLID", "VERTEX")` then `look` with `mode="angles"`.

### 2. Fit a room frame from points (not faces)
```python
xyz, rgb = ba.mesh_points()
band = (xyz[:,2] > floor+0.5) & (xyz[:,2] < floor+2.5)          # wall-height band
lines = ba.ransac_lines(xyz[band,:2], n_lines=5, tol=0.1)       # also try colour-filtered subsets
frame = ba.RoomFrame.from_wall(p0, p1, viewer_xy=cam_xy, floor_z=floor)
```
- Voxel scans make histogram/normal orientation searches return 0 deg — ignore those.
- Parallel RANSAC lines a few cm apart = one wall's staircase. Filter by colour (dark wall vs
  bright windows) and pick the line whose colour matches the photo's wall.
- Scans can be **sheared** (corners at 97/76 deg). Square up to the longest, best-sampled wall.
- Floor: 1-3rd percentile of Z near the capture spot; check phone height = cam z − floor ≈ 1.3-1.6 m.
- Ceiling: `ba.band_percentiles(z, distance_from_wall, edges)` on points above ~3 m.
- Save plan/elevation rasters with `ba.raster` + `ba.save_png` to the scratchpad and **Read them** —
  far better than reading numbers.

### 3. Measure what the scan can't see: photo mosaic on the wall plane
Phone depth reaches ~4-5 m; tall walls, ceilings and anything far are missing. Project photos:
```python
pts, shape = ba.wall_plane_points(frame, (-12,12), (0,8), res=0.04, plane_y=0.0)
cams = [ba.camera_dict(bpy.data.objects[c["camera"]], c["path"]) for c in caps if c["camera"]]
img, cov = ba.plane_mosaic(cams, pts, shape); ba.save_png(img, ".../mosaic.png")
```
- Text reads mirrored -> your +X is flipped (use `RoomFrame.from_wall`, which fixes handedness).
- Tune the wall depth: if the floor line sits above z = 0 in the mosaic, the wall is farther.
  (Macy's: fitted dark line 3.45 m, true wall 4.1 m.) Objects in front of the plane project
  displaced — measure only things on the wall from the mosaic.
- Read positions straight off the grid (1 m lines): window bays, panel spans, clock centre/size,
  wall-to-ceiling junction, pendant heights.

### 4. Locate free-standing things from photo pixels
`o, d = ba.pixel_ray(cam["matrix"], cam["fov_deg"], 1024, 768, x, y_top)` then
`ba.ray_at_height(o, d, z_guess)` → world point → `frame.to_room(...)`. Photos are usually
portrait (camera up is horizontal, image looks rotated 90 deg): always reason from the camera
matrix, never from how the JPEG looks.

### 5. Build in room coordinates
- `b = ba.MeshBuilder()`; primitives: `box, obox, bar, cyl, ring, disc, quad, grid_quad,
  tiled_floor, slats`. Colours via `ba.srgb(r,g,b)` eyeballed from photos.
- Order: floor → walls/feature wall → ceiling/soffits/fixtures → fixed joinery → furniture.
- Make lighting readable without lights: emissive (glow) colours for windows, coves,
  downlights, screens, lamp interiors.
- Visible design choices: LED coves must face the viewer (tiers rise away from the main view);
  keep walkways/aisles; repeat furniture on a grid that matches photo spacing.
- `stats = b.write(frame)`.

### 6. Verify against captures (do this — it finds real errors)
```python
ba.look_through("BrushCam.frames.pf0005")   # then mcp look mode="camera", shading="material"
...
ba.restore_camera()
```
Compare 2-3 captures with different headings side by side with the photos. In both case studies
this caught a wrong size/position (video wall 5.6 -> 8 m; marble block misplaced; tables too far).
Fix by editing in place:
```python
b = ba.MeshBuilder.from_brushmesh(frame)
b.delete_where(lambda x,y,z: -4.75<x<4.55 and -2.8<y<-0.85 and z>0.001)
... add corrected pieces ...; b.write(frame)
```

### 7. Hand back
`ba.scene_objects_report()` must show no objects you created. Restore viewport/camera. Report:
what's measured vs estimated, backup datablock name, unsaved file, not published — and offer
to publish.

## Gotchas
- `scene.camera` changes under you when the user steps through captures in the Brush panel.
- Hidden objects don't evaluate modifiers (an Array modifier collapsed to one slat once) —
  the builder avoids modifiers entirely.
- Point-domain colours blend across shared vertices; give each colour region its own verts.
- `look` images stay in context — use `max_size` 700-1000 and few views.
- Namespaces don't persist reliably between `execute_blender_code` calls; re-import `ba` each call.
