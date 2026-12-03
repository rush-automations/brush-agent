"""Deterministic fast pass: Brush scan -> clean, photo-coloured room in seconds, no LLM.

Pipeline
--------
1. ``analyze``  (pure numpy, testable): drop floaters, floor/ceiling heights (checked against the
   capture cameras' height), dominant wall direction (RANSAC, right-angled room assumption), wall positions,
   which walls the scan actually saw, surface colours, and furniture clusters classified by
   height/footprint (seat, table, tall, column).
2. ``photo_colors`` (Blender): bake the capture photos onto the clean floor / walls / ceiling,
   best-centred camera per sample, with a coarse depth test against the scan so furniture is not
   smeared onto the floor and walls.
3. ``build`` + ``run``: write everything into BrushMesh (backup first) and return a JSON-able
   scene description (the "scene program" a learned model could later predict).

Limits (by design): one rectangular room; walls only where the scan saw them; furniture as
parametric boxes/tables/cylinders; things only visible in photos (beyond scan depth) appear as
photo colour on the planes, not as geometry. Use the brush-scan-cleanup skill for a full rebuild.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from .frame import RoomFrame
from .scan import dense_mask, min_area_rect_angle, ransac_lines


# --------------------------------------------------------------------------- config / result
@dataclass
class FastPassConfig:
    cell: float = 0.15  # furniture occupancy grid (m); ~scan voxel size
    wall_band: tuple[float, float] = (0.4, 2.2)  # heights above floor used to find walls
    wall_tol: float = 0.12
    wall_min_coverage: float = 0.25  # fraction of a wall's length with evidence to build it
    furniture_z: tuple[float, float] = (0.08, 2.1)
    min_top: float = 0.3  # a cell counts as furniture when its top surface is this far above the floor
    height_step: float = 0.2  # neighbouring cells join only if their tops differ by less
    wall_clearance: float = 0.3
    min_obj_points: int = 10
    min_obj_area: float = 0.06
    max_obj_area: float = 12.0
    max_objects: int = 150
    default_height: float = 2.8
    max_height: float = 8.0
    surface_res: float = 0.08  # vertex spacing of photo-coloured surfaces (m)
    use_photos: bool = True
    photo_size: int = 1024
    photo_weight: float = 0.9  # blend of photo colour vs. surface median
    occlusion: bool = True
    seed: int = 0


@dataclass
class FastPassScene:
    frame: dict
    extent: tuple[float, float, float, float]  # x0, x1, y0, y1 in room coords
    height: float
    walls: list[dict] = field(default_factory=list)
    objects: list[dict] = field(default_factory=list)
    floor_color: tuple[float, float, float] = (0.6, 0.6, 0.6)
    ceiling_color: tuple[float, float, float] = (0.85, 0.85, 0.85)
    notes: list[str] = field(default_factory=list)

    @property
    def room_frame(self) -> RoomFrame:
        return RoomFrame(tuple(self.frame["origin"]), self.frame["x_axis_deg"], self.frame["floor_z"])

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# --------------------------------------------------------------------------- analysis (pure)
def _median_color(rgb: np.ndarray, fallback=(0.6, 0.6, 0.6)) -> tuple[float, float, float]:
    if len(rgb) == 0:
        return tuple(fallback)
    return tuple(float(c) for c in np.median(rgb, axis=0)[:3])


def estimate_floor_ceiling(z: np.ndarray, cam_z: np.ndarray | None, cfg: FastPassConfig, notes: list) -> tuple[float, float]:
    floor = float(np.percentile(z, 1.5))
    if cam_z is not None and len(cam_z):
        eye = float(np.median(cam_z)) - floor
        if not 0.9 <= eye <= 2.2:  # phone should be ~1.2-1.7 m above the floor
            notes.append(f"floor from points gave eye height {eye:.2f} m; using camera height - 1.45 m")
            floor = float(np.median(cam_z)) - 1.45
    top = float(np.percentile(z, 98.5))
    height = top - floor
    if height < 2.3:
        notes.append(f"ceiling not captured (max {height:.2f} m); using default {cfg.default_height} m")
        height = cfg.default_height
    return floor, min(height, cfg.max_height)


def estimate_orientation(xy: np.ndarray, cfg: FastPassConfig, notes: list) -> float:
    """Dominant wall heading (deg, 0-90) from RANSAC lines, merged right-angle-aware (mod 90)."""
    rng = np.random.default_rng(cfg.seed)
    if len(xy) > 6000:
        xy = xy[rng.choice(len(xy), 6000, replace=False)]
    lines = ransac_lines(xy, n_lines=5, tol=cfg.wall_tol, min_len=1.0, iters=1200, seed=cfg.seed) if len(xy) > 50 else []
    if not lines:
        notes.append("no wall lines found; using min-area rectangle")
        return min_area_rect_angle(xy)[0] if len(xy) > 10 else 0.0
    ref = lines[0]["angle_deg"] % 90
    angles, weights = [], []
    for ln in lines:
        a = ln["angle_deg"] % 90
        d = (a - ref + 45) % 90 - 45
        if abs(d) < 4:
            angles.append(ref + d)
            weights.append(len(ln["inliers"]))
    return float(np.average(angles, weights=weights)) % 90


def _wall_positions(vals: np.ndarray) -> tuple[float, float]:
    a, b = np.percentile(vals, [1, 99])
    span = max(b - a, 0.5)
    bins = np.arange(a - 0.3, b + 0.35, 0.05)
    h, e = np.histogram(vals, bins)
    c = (e[:-1] + e[1:]) / 2
    lo = (c >= a - 0.3) & (c <= a + 0.25 * span)
    hi = (c >= b - 0.25 * span) & (c <= b + 0.3)
    w0 = float(c[lo][np.argmax(h[lo])]) if lo.any() else float(a)
    w1 = float(c[hi][np.argmax(h[hi])]) if hi.any() else float(b)
    return (w0, w1) if w0 < w1 else (float(a), float(b))


def _coverage(along: np.ndarray, start: float, end: float, step: float = 0.25) -> tuple[float, float]:
    """(fraction of the span with evidence, longest continuous covered run in metres)."""
    if end - start < step or len(along) == 0:
        return 0.0, 0.0
    h, _ = np.histogram(along, np.arange(start, end + step, step))
    hit = h >= 2
    run = best = 0
    for v in hit:
        run = run + 1 if v else 0
        best = max(best, run)
    return float(hit.mean()), best * step


def wall_evidence(pts_room: np.ndarray, axis: int, pos: float, span: tuple[float, float], tol: float) -> dict:
    """How convincingly the points show a vertical wall at room[axis] == pos."""
    near = np.abs(pts_room[:, axis] - pos) < tol
    cov, run = _coverage(pts_room[near, 1 - axis], span[0], span[1])
    zs = pts_room[near, 2]
    zspread = float(np.percentile(zs, 90) - np.percentile(zs, 10)) if near.sum() > 10 else 0.0
    return dict(coverage=round(cov, 3), run=round(run, 2), zspread=round(zspread, 2), near=near)


def label_grid(occ: np.ndarray, heights: np.ndarray | None = None, max_step: float = 0.2) -> tuple[np.ndarray, int]:
    """8-connected component labels of a boolean grid (0 = background).

    With ``heights``, neighbours only join when their top heights differ by < ``max_step`` —
    separates a bench from the floor sheet it is fused to in voxel scans.
    """
    lab = np.zeros(occ.shape, np.int32)
    n = 0
    h, w = occ.shape
    for i, j in zip(*np.nonzero(occ)):
        if lab[i, j]:
            continue
        n += 1
        lab[i, j] = n
        q = deque([(i, j)])
        while q:
            a, b = q.popleft()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and occ[x, y] and not lab[x, y]:
                        if heights is not None and abs(heights[x, y] - heights[a, b]) >= max_step:
                            continue
                        lab[x, y] = n
                        q.append((x, y))
    return lab, n


def classify(w: float, d: float, h: float) -> str:
    small = max(w, d) < 0.8
    if h > 1.8 and small and min(w, d) > 0.15:
        return "column"
    if h > 1.25:
        return "tall"
    if 0.55 <= h <= 1.25 and w * d >= 0.15:
        return "table"
    return "seat"


def detect_objects(room: np.ndarray, rgb: np.ndarray, extent, walls: list[dict], cfg: FastPassConfig, cams_room: np.ndarray | None = None, ceiling_h: float | None = None) -> list[dict]:
    x0, x1, y0, y1 = extent
    z = room[:, 2]
    m = (z > cfg.furniture_z[0]) & (z < cfg.furniture_z[1])
    m &= (room[:, 0] > x0) & (room[:, 0] < x1) & (room[:, 1] > y0) & (room[:, 1] < y1)
    for wl in walls:
        if not wl["present"]:
            continue
        axis = 0 if wl["side"] in ("x0", "x1") else 1
        m &= np.abs(room[:, axis] - wl["pos"]) > cfg.wall_clearance
    idx = np.nonzero(m)[0]
    if len(idx) == 0:
        return []
    c = cfg.cell
    gi = ((room[idx, 0] - x0) / c).astype(int)
    gj = ((room[idx, 1] - y0) / c).astype(int)
    shape = (int((x1 - x0) / c) + 1, int((y1 - y0) / c) + 1)
    counts = np.zeros(shape, np.int32)
    np.add.at(counts, (gi, gj), 1)
    tops = np.full(shape, -np.inf)
    np.maximum.at(tops, (gi, gj), room[idx, 2])
    # furniture = cells whose top surface stands clear of the floor; cells join only at similar heights
    occ = (counts >= 2) & (tops >= cfg.min_top)
    lab, n = label_grid(occ, heights=tops, max_step=cfg.height_step)
    pl = lab[gi, gj]
    keep_pt = pl > 0
    idx, gi, gj, pl = idx[keep_pt], gi[keep_pt], gj[keep_pt], pl[keep_pt]
    objs = []
    order = np.argsort(pl)
    pl_sorted = pl[order]
    starts = np.searchsorted(pl_sorted, np.arange(1, n + 1))
    ends = np.searchsorted(pl_sorted, np.arange(1, n + 1), side="right")
    for k in range(n):
        sel = idx[order[starts[k] : ends[k]]]
        if len(sel) < cfg.min_obj_points:
            continue
        p = room[sel]
        cells = lab == (k + 1)
        ci, cj = np.nonzero(cells)
        ax0, ay0 = x0 + ci.min() * c, y0 + cj.min() * c
        ax1, ay1 = x0 + (ci.max() + 1) * c, y0 + (cj.max() + 1) * c
        w, d = max(ax1 - ax0, c), max(ay1 - ay0, c)
        area = w * d
        if cells.sum() < 0.35 * (w / c) * (d / c) and area > 1.0:  # sprawling L/ring shapes = clutter
            continue
        h = float(np.median(tops[cells]))
        if not (cfg.min_obj_area <= area <= cfg.max_obj_area) or h < 0.25:
            continue
        if max(w, d) > 4.0 and h > 0.6:  # long AND tall = merged clutter / wall junk, not furniture
            continue
        if cams_room is not None and len(cams_room):
            m_ = 0.35  # the capture spot is where the operator stood/sat: their body is in the scan
            if np.any((cams_room[:, 0] > ax0 - m_) & (cams_room[:, 0] < ax0 + w + m_) & (cams_room[:, 1] > ay0 - m_) & (cams_room[:, 1] < ay0 + d + m_)):
                continue
        kind = classify(w, d, h)
        if h >= cfg.furniture_z[1] - 0.25:
            # clipped by the furniture band: a real column keeps going up to the ceiling, junk doesn't
            ch = ceiling_h or cfg.default_height
            near_wall = any(
                wl["present"] and min(abs((ax0 if wl["side"][0] == "x" else ay0) - wl["pos"]), abs((ax1 if wl["side"][0] == "x" else ay1) - wl["pos"])) < 0.6
                for wl in walls
            )
            mx, my = 0.25 * w, 0.25 * d  # only the core: tilted (sheared) walls leak into footprint edges
            core = (room[:, 0] > ax0 + mx) & (room[:, 0] < ax1 - mx) & (room[:, 1] > ay0 + my) & (room[:, 1] < ay1 - my)
            above = room[core & (room[:, 2] > cfg.furniture_z[1]) & (room[:, 2] < ch - 0.2), 2]
            span = ch - 0.2 - cfg.furniture_z[1]
            filled = len(np.unique(np.floor(above / 0.25))) * 0.25 / span if span > 0.3 else 1.0
            if near_wall or filled < 0.6 or len(above) < 8 or max(w, d) > 1.2:
                continue
            kind, h = "column", ch
        if kind in ("tall", "column"):
            low_fill = float((p[:, 2] < h * 0.5).mean())
            if area > 2.5 or len(sel) < 30 or low_fill < 0.2:  # tall things must be solid, not floating fragments
                continue
        top = p[:, 2] >= h * 0.75
        if not top.any():
            top = p[:, 2] >= np.percentile(p[:, 2], 75)
        objs.append(
            dict(
                kind=kind,
                x0=float(ax0), y0=float(ay0), x1=float(ax0 + w), y1=float(ay0 + d), height=h,
                top_color=_median_color(rgb[sel][top]),
                body_color=_median_color(rgb[sel][~top] if (~top).any() else rgb[sel][top]),
                points=int(len(sel)),
            )
        )
    objs = merge_similar(merge_columns(objs), cfg)
    objs.sort(key=lambda o: -o["points"])
    return objs[: cfg.max_objects]


def merge_similar(objs: list[dict], cfg: FastPassConfig, gap: float = 0.2, dh: float = 0.12, max_dim: float = 6.0) -> list[dict]:
    """Join touching fragments of the same kind and height (a bench split by scan holes)."""
    changed = True
    objs = list(objs)
    while changed:
        changed = False
        for i in range(len(objs)):
            a = objs[i]
            if a["kind"] == "column":
                continue
            for j in range(i + 1, len(objs)):
                b = objs[j]
                if b["kind"] != a["kind"] or abs(b["height"] - a["height"]) > dh:
                    continue
                if not (a["x0"] - gap < b["x1"] and b["x0"] - gap < a["x1"] and a["y0"] - gap < b["y1"] and b["y0"] - gap < a["y1"]):
                    continue
                x0, x1 = min(a["x0"], b["x0"]), max(a["x1"], b["x1"])
                y0, y1 = min(a["y0"], b["y0"]), max(a["y1"], b["y1"])
                area_ab = (a["x1"] - a["x0"]) * (a["y1"] - a["y0"]) + (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])
                if max(x1 - x0, y1 - y0) > max_dim or (x1 - x0) * (y1 - y0) > max(1.6 * area_ab, area_ab + 0.3) or (x1 - x0) * (y1 - y0) > cfg.max_obj_area:
                    continue  # only merge when the union stays compact
                wa, wb = a["points"], b["points"]
                mix = lambda ca, cb: tuple((wa * p + wb * q) / (wa + wb) for p, q in zip(ca, cb))
                objs[i] = dict(a, x0=x0, x1=x1, y0=y0, y1=y1, height=(wa * a["height"] + wb * b["height"]) / (wa + wb), points=wa + wb,
                               top_color=mix(a["top_color"], b["top_color"]), body_color=mix(a["body_color"], b["body_color"]))
                objs[i]["kind"] = classify(x1 - x0, y1 - y0, objs[i]["height"])
                del objs[j]
                changed = True
                break
            if changed:
                break
    return objs


def merge_columns(objs: list[dict], gap: float = 0.4, max_extent: float = 2.0) -> list[dict]:
    """Scan noise splits one column into fragments; merge nearby ones, drop wall-sized clusters."""
    cols = [o for o in objs if o["kind"] == "column"]
    rest = [o for o in objs if o["kind"] != "column"]
    groups: list[list[dict]] = []
    for o in cols:
        hit = [g for g in groups if any(o["x0"] - gap < q["x1"] and q["x0"] - gap < o["x1"] and o["y0"] - gap < q["y1"] and q["y0"] - gap < o["y1"] for q in g)]
        merged = [o] + [q for g in hit for q in g]
        groups = [g for g in groups if g not in hit] + [merged]
    for g in groups:
        x0, x1 = min(q["x0"] for q in g), max(q["x1"] for q in g)
        y0, y1 = min(q["y0"] for q in g), max(q["y1"] for q in g)
        if max(x1 - x0, y1 - y0) > max_extent:
            continue  # a cluster this wide is a wall corner / partition, not a column
        wts = np.array([q["points"] for q in g], float)
        cx = float(np.average([(q["x0"] + q["x1"]) / 2 for q in g], weights=wts))
        cy = float(np.average([(q["y0"] + q["y1"]) / 2 for q in g], weights=wts))
        r = float(np.median([min(q["x1"] - q["x0"], q["y1"] - q["y0"]) for q in g])) / 2
        r = min(max(r, 0.12), 0.6)
        best = max(g, key=lambda q: q["points"])
        rest.append(dict(best, x0=cx - r, x1=cx + r, y0=cy - r, y1=cy + r, points=int(wts.sum()), fragments=len(g)))
    return rest


def analyze(xyz: np.ndarray, rgb: np.ndarray, cam_positions: np.ndarray | None = None, cfg: FastPassConfig | None = None) -> FastPassScene:
    """Fit a rectangular room + furniture to scan points (world coords). Pure numpy."""
    cfg = cfg or FastPassConfig()
    notes: list[str] = []
    keep = dense_mask(xyz, 0.25, 3)
    if keep.sum() < 200:
        keep[:] = True
    pts, col = xyz[keep], rgb[keep]
    cam_z = cam_positions[:, 2] if cam_positions is not None and len(cam_positions) else None
    floor, height = estimate_floor_ceiling(pts[:, 2], cam_z, cfg, notes)
    band = (pts[:, 2] > floor + cfg.wall_band[0]) & (pts[:, 2] < floor + cfg.wall_band[1])
    theta = estimate_orientation(pts[band, :2], cfg, notes)
    frame = RoomFrame((0.0, 0.0), theta, floor)
    room = frame.to_room(pts)
    rb = room[band]
    floor_pts = room[room[:, 2] < 0.15]
    if len(floor_pts) < 50:
        floor_pts = room
    peaks = [_wall_positions(rb[:, 0]), _wall_positions(rb[:, 1])]
    fext = [tuple(np.percentile(floor_pts[:, a], [1, 99])) for a in (0, 1)]
    prov = [(min(peaks[a][0], fext[a][0]), max(peaks[a][1], fext[a][1])) for a in (0, 1)]
    # decide each side: a real wall at the band peak, or open (use the floor's footprint)
    final = [list(fext[0]), list(fext[1])]
    walls = []
    for side, axis, k in (("y0", 1, 0), ("y1", 1, 1), ("x0", 0, 0), ("x1", 0, 1)):
        ev = wall_evidence(rb, axis, peaks[axis][k], prov[1 - axis], cfg.wall_tol * 1.5)
        present = ev["coverage"] >= cfg.wall_min_coverage and ev["run"] >= 1.0 and ev["zspread"] >= 0.8
        if present:
            final[axis][k] = peaks[axis][k]
        walls.append(dict(side=side, present=bool(present), coverage=ev["coverage"], run=ev["run"], zspread=ev["zspread"], color=_median_color(col[band][ev["near"]])))
    (x0, x1), (y0, y1) = final
    # re-centre the frame origin on the room's min corner for friendlier numbers
    origin = frame.to_world(np.array([[x0, y0, 0.0]]))[0]
    frame = RoomFrame((float(origin[0]), float(origin[1])), theta, floor)
    room = frame.to_room(pts)
    W, D = x1 - x0, y1 - y0
    for wl in walls:
        wl["pos"] = {"y0": 0.0, "y1": D, "x0": 0.0, "x1": W}[wl["side"]]
    # ceiling: only points inside the room footprint count (floaters above/outside inflate it)
    inside = (room[:, 0] > 0) & (room[:, 0] < W) & (room[:, 1] > 0) & (room[:, 1] < D) & (room[:, 2] > 0.5)
    upper = inside & (room[:, 2] > 2.3)
    if upper.sum() > 50:
        # per 0.5 m cell, the highest point is the ceiling/soffit over that cell; take the median
        # over cells so the height covering MOST of the footprint wins (not a small high bay)
        cu = room[upper]
        key = (np.floor(cu[:, 0] / 0.5).astype(np.int64) << 20) + np.floor(cu[:, 1] / 0.5).astype(np.int64)
        order = np.argsort(key)
        ks, zs = key[order], cu[order, 2]
        bounds = np.r_[0, np.nonzero(np.diff(ks))[0] + 1, len(ks)]
        cell_top = np.maximum.reduceat(zs, bounds[:-1])
        top = float(np.median(cell_top))
    elif inside.sum() > 50:
        top = float(np.percentile(room[inside, 2], 98.5))
    else:
        top = height
    if inside.sum() > 50:
        if top >= 2.3:
            height = min(top, cfg.max_height)
        elif not any("ceiling not captured" in n for n in notes):
            notes.append(f"ceiling not captured inside the room; using default {cfg.default_height} m")
            height = cfg.default_height
    floor_col = _median_color(col[room[:, 2] < 0.12])
    ceil_col = _median_color(col[inside & (room[:, 2] > height - 0.3)], fallback=(0.85, 0.85, 0.85))
    extent = (0.0, W, 0.0, D)
    cams_room = frame.to_room(cam_positions) if cam_positions is not None and len(cam_positions) else None
    objects = detect_objects(room, col, extent, walls, cfg, cams_room, ceiling_h=height)
    if not any(wl["present"] for wl in walls):
        notes.append("no wall had enough evidence; building floor/ceiling/objects only")
    return FastPassScene(
        frame=dict(origin=list(frame.origin), x_axis_deg=theta, floor_z=floor),
        extent=extent, height=height, walls=walls, objects=objects,
        floor_color=floor_col, ceiling_color=ceil_col, notes=notes,
    )


# --------------------------------------------------------------------------- photos (Blender)
def load_capture_photos(size: int = 1024) -> list[dict]:
    """Camera dicts with pixels for every BrushCam: from the Brush API (parallel), else attached images."""
    from concurrent.futures import ThreadPoolExecutor

    from .photos import camera_dict, capture_cameras, load_image

    cams = capture_cameras()
    if not cams:
        return []
    out: dict[str, dict] = {}
    try:
        import bpy

        from .brush import client

        c = client()
        sid = bpy.context.scene.brush.scan_id
        tmp = tempfile.mkdtemp(prefix="brush_fastpass_")

        def fetch(cam):
            pid = cam.get("brush_photo_id")
            path = os.path.join(tmp, str(pid).replace("/", "_") + ".jpg")
            with open(path, "wb") as fh:
                fh.write(c.download_capture(sid, pid, size=size))
            return cam, path

        with ThreadPoolExecutor(6) as ex:
            for cam, path in ex.map(fetch, [c_ for c_ in cams if c_.get("brush_photo_id")]):
                out[cam.name] = camera_dict(cam, path)
    except Exception as exc:  # offline / not signed in: fall back to photos already in the file
        print(f"[fastpass] photo download unavailable ({exc}); using photos already attached to cameras")
    for cam in cams:
        if cam.name in out or not cam.data.background_images:
            continue
        img = cam.data.background_images[0].image
        if img is None:
            continue
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        d = camera_dict(cam)
        d["pixels"] = px.reshape(h, w, 4)[:, :, :3]
        out[cam.name] = d
    return list(out.values())


def _depth_buffers(cams: list[dict], scan_xyz: np.ndarray, down: int = 16, grow: int = 2) -> None:
    """Coarse per-camera min-depth maps from scan points (stored in cam['zbuf'])."""
    from .photos import project

    for cam in cams:
        ph, pw = cam["pixels"].shape[:2]
        gh, gw = ph // down + 1, pw // down + 1
        zb = np.full((gh, gw), np.inf, np.float32)
        x, y, ok = project(scan_xyz, cam["matrix"], cam["fov_deg"], pw, ph)
        m = np.asarray(cam["matrix"])
        depth = -((scan_xyz - m[:3, 3]) @ m[:3, :3])[:, 2]
        np.minimum.at(zb, ((y[ok] / down).astype(int), (x[ok] / down).astype(int)), depth[ok].astype(np.float32))
        for _ in range(grow):  # fill holes between sparse voxel points
            p = np.pad(zb, 1, constant_values=np.inf)
            zb = np.minimum.reduce([p[1 + a : 1 + a + gh, 1 + b : 1 + b + gw] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        cam["zbuf"], cam["zdown"] = zb, down


def photo_colors(world_pts: np.ndarray, cams: list[dict], fallback, cfg: FastPassConfig, clamp: float | None = None) -> np.ndarray:
    """Colour for each world point from the best-centred camera that sees it unoccluded.

    ``clamp`` limits how far (linear RGB distance) a sample may stray from ``fallback`` — use it on
    floors, where anything far from the floor colour is almost always furniture or people.
    """
    from .photos import project

    out = np.tile(np.asarray(fallback, np.float32), (len(world_pts), 1))
    best = np.full(len(world_pts), np.inf)
    for cam in cams:
        px = cam["pixels"]
        ph, pw = px.shape[:2]
        x, y, ok = project(world_pts, cam["matrix"], cam["fov_deg"], pw, ph)
        if cfg.occlusion and "zbuf" in cam:
            m = np.asarray(cam["matrix"])
            depth = -((world_pts - m[:3, 3]) @ m[:3, :3])[:, 2]
            zb = cam["zbuf"][(np.clip(y, 0, ph - 1) / cam["zdown"]).astype(int), (np.clip(x, 0, pw - 1) / cam["zdown"]).astype(int)]
            ok &= depth <= zb + 0.15 + 0.04 * depth
        score = np.hypot(x - pw / 2, y - ph / 2)
        upd = ok & (score < best)
        out[upd] = px[y[upd].astype(int), x[upd].astype(int)]
        best[upd] = score[upd]
    seen = np.isfinite(best)
    fb = np.asarray(fallback, np.float32)
    if clamp is None:
        if seen.mean() >= 0.2:
            # what the photos show is a better guess for unseen parts than the (muddy) scan colour
            fb = np.median(out[seen], axis=0).astype(np.float32)
        elif cfg.occlusion and cams and any("zbuf" in c for c in cams):
            # mostly hidden (a ceiling above a soffit): use the colour the photos show there anyway
            loose = photo_colors(world_pts, cams, fallback, FastPassConfig(photo_weight=1.0, occlusion=False))
            fb = np.median(loose, axis=0).astype(np.float32)
        out[~seen] = fb
    out[seen] = cfg.photo_weight * out[seen] + (1 - cfg.photo_weight) * fb
    if clamp is not None:
        dev = out - fb
        dist = np.linalg.norm(dev, axis=1, keepdims=True)
        out = fb + dev * np.minimum(1.0, clamp / np.maximum(dist, 1e-6))
    return out


def object_photo_color(o: dict, cams: list[dict], frame, cfg: FastPassConfig, which: str = "top"):
    """Median photo colour over a few samples on an object's top (or front faces)."""
    x0, y0, x1, y1, h = o["x0"], o["y0"], o["x1"], o["y1"], o["height"]
    s = np.linspace(0.2, 0.8, 4)
    if which == "top":
        pts = np.array([[x0 + a * (x1 - x0), y0 + b * (y1 - y0), h] for a in s for b in s])
        fb = o["top_color"]
    else:
        pts = np.array([[x0 + a * (x1 - x0), yy, z] for a in s for yy in (y0, y1) for z in (0.3 * h, 0.6 * h)])
        fb = o["body_color"]
    cols = photo_colors(frame.to_world(pts), cams, fb, FastPassConfig(photo_weight=1.0, occlusion=False))
    return tuple(float(c) for c in np.median(cols, axis=0))


# --------------------------------------------------------------------------- build (Blender)
def _surface(b, scene, origin, du, dv, base_color, cams, cfg, mat="matte", clamp=None):
    du_len, dv_len = float(np.linalg.norm(du)), float(np.linalg.norm(dv))
    nu = max(1, int(round(du_len / cfg.surface_res)))
    nv = max(1, int(round(dv_len / cfg.surface_res)))
    if cams:
        s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
        room = np.asarray(origin) + s[..., None] * np.asarray(du) + t[..., None] * np.asarray(dv)
        world = scene.room_frame.to_world(room.reshape(-1, 3))
        cols = photo_colors(world, cams, base_color, cfg, clamp=clamp).reshape(nu + 1, nv + 1, 3)
    else:
        cols = None
    fn = (lambda s_, t_: cols[int(round(s_ * nu)), int(round(t_ * nv))]) if cols is not None else (lambda s_, t_: base_color)
    b.grid_quad(origin, du, dv, nu, nv, fn, mat)


def build(scene: FastPassScene, b, cams: list[dict] | None, cfg: FastPassConfig) -> None:
    from .builder import scale

    x0, x1, y0, y1 = scene.extent
    W, D, H = x1 - x0, y1 - y0, scene.height
    cams = cams or []
    # floor (faces up) and ceiling (faces down)
    _surface(b, scene, (x0, y0, 0.0), (W, 0, 0), (0, D, 0), scene.floor_color, cams, cfg, "gloss", clamp=0.15)
    _surface(b, scene, (x0, y1, H), (W, 0, 0), (0, -D, 0), scene.ceiling_color, cams, cfg)
    b.box(x0, y0, -0.1, x1, y1, -0.002, scale(scene.floor_color, 0.8))
    # walls the scan saw, facing into the room, with a backing slab
    for wl in scene.walls:
        if not wl["present"]:
            continue
        c = wl["color"]
        if wl["side"] == "y0":
            _surface(b, scene, (x1, y0, 0), (-W, 0, 0), (0, 0, H), c, cams, cfg)
            b.box(x0, y0 - 0.12, 0, x1, y0 - 0.005, H, scale(c, 0.8))
        elif wl["side"] == "y1":
            _surface(b, scene, (x0, y1, 0), (W, 0, 0), (0, 0, H), c, cams, cfg)
            b.box(x0, y1 + 0.005, 0, x1, y1 + 0.12, H, scale(c, 0.8))
        elif wl["side"] == "x0":
            _surface(b, scene, (x0, y0, 0), (0, D, 0), (0, 0, H), c, cams, cfg)
            b.box(x0 - 0.12, y0, 0, x0 - 0.005, y1, H, scale(c, 0.8))
        else:
            _surface(b, scene, (x1, y1, 0), (0, -D, 0), (0, 0, H), c, cams, cfg)
            b.box(x1 + 0.005, y0, 0, x1 + 0.12, y1, H, scale(c, 0.8))
    # furniture (colours from the photos when available; scan colours are muddy)
    for o in scene.objects:
        if cams:
            o["top_color"] = object_photo_color(o, cams, scene.room_frame, cfg, "top")
            o["body_color"] = object_photo_color(o, cams, scene.room_frame, cfg, "body")
        ox0, oy0, ox1, oy1, h = o["x0"], o["y0"], o["x1"], o["y1"], o["height"]
        top, body = o["top_color"], o["body_color"]
        cx, cy = (ox0 + ox1) / 2, (oy0 + oy1) / 2
        if o["kind"] == "column":
            r = max(ox1 - ox0, oy1 - oy0) / 2
            b.cyl((cx, cy, 0), (cx, cy, H), r, body, "gloss", seg=32)
        elif o["kind"] == "table":
            t = min(0.05, h * 0.06)
            b.box(ox0, oy0, h - t, ox1, oy1, h, top, "gloss")
            bw, bd = max((ox1 - ox0) * 0.3, 0.08), max((oy1 - oy0) * 0.3, 0.08)
            b.box(cx - bw / 2, cy - bd / 2, 0, cx + bw / 2, cy + bd / 2, h - t, scale(body, 0.7))
        else:  # seat / tall: solid block with a distinct top
            t = min(0.04, h * 0.1)
            b.box(ox0, oy0, 0, ox1, oy1, h - t, body)
            b.box(ox0, oy0, h - t, ox1, oy1, h, top, "gloss")


def run(cfg: FastPassConfig | None = None, obj_name: str = "BrushMesh", backup: bool = True, report_path: str | None = None, dry_run: bool = False) -> FastPassScene:
    """Full fast pass on the scan currently loaded in Blender. Returns the detected scene."""
    import bpy

    from .brush import backup_brushmesh
    from .builder import MeshBuilder
    from .photos import capture_cameras
    from .scan import mesh_points

    cfg = cfg or FastPassConfig()
    t0 = time.perf_counter()
    obj = bpy.data.objects[obj_name]
    xyz, rgb = mesh_points(obj)
    cams_obj = capture_cameras()
    cam_pos = np.array([list(c.matrix_world.translation) for c in cams_obj]) if cams_obj else None
    scene = analyze(xyz, rgb, cam_pos, cfg)
    t1 = time.perf_counter()
    cams = []
    if cfg.use_photos and not dry_run:
        cams = load_capture_photos(cfg.photo_size)
        if cams and cfg.occlusion:
            sub = xyz[np.random.default_rng(cfg.seed).choice(len(xyz), min(len(xyz), 80000), replace=False)]
            _depth_buffers(cams, sub)
    t2 = time.perf_counter()
    if not dry_run:
        if backup:
            scene.notes.append(f"backup: {backup_brushmesh()}")
        b = MeshBuilder()
        build(scene, b, cams, cfg)
        stats = b.write(scene.room_frame, obj=obj)
        scene.notes.append(f"wrote {stats['verts']} verts / {stats['faces']} faces into {obj_name}")
    t3 = time.perf_counter()
    scene.notes.append(f"timing: analyze {t1 - t0:.1f}s, photos {t2 - t1:.1f}s ({len(cams)} used), build {t3 - t2:.1f}s")
    if report_path:
        with open(report_path, "w") as fh:
            fh.write(scene.to_json())
    return scene


def build_room_builder(
    input_glb: str | os.PathLike[str],
    cfg: FastPassConfig | None = None,
):
    """Analyze a noisy scan GLB and return ``(scene, builder)`` in ``scene.room_frame`` coordinates.

    Ideal for combined scan-cleanup + augmentation tasks: add new geometry to ``builder`` in
    room coordinates (``x0..x1``, ``y0..y1``, ``z=0`` is the floor), then export with
    ``builder.write_glb("output.glb", frame=scene.room_frame)``.
    """
    from .builder import MeshBuilder
    from .glb import load_glb_points

    cfg = cfg or FastPassConfig(use_photos=False)
    xyz, rgb = load_glb_points(input_glb, to_z_up=True)
    scene = analyze(xyz, rgb, None, cfg)
    b = MeshBuilder()
    build(scene, b, None, cfg)
    return scene, b


def run_glb(
    input_glb: str | os.PathLike[str],
    output_glb: str | os.PathLike[str] | None = None,
    cfg: FastPassConfig | None = None,
    report_path: str | os.PathLike[str] | None = None,
    dry_run: bool = False,
) -> FastPassScene:
    """Pure-Python GLB -> GLB fast pass (no Blender required). Returns the detected scene."""
    from .builder import MeshBuilder
    from .glb import load_glb_points

    cfg = cfg or FastPassConfig(use_photos=False)
    t0 = time.perf_counter()
    xyz, rgb = load_glb_points(input_glb, to_z_up=True)
    scene = analyze(xyz, rgb, None, cfg)
    t1 = time.perf_counter()
    if not dry_run and output_glb is not None:
        b = MeshBuilder()
        build(scene, b, None, cfg)
        stats = b.write_glb(output_glb, frame=scene.room_frame)
        scene.notes.append(f"wrote {stats['vertices']} verts / {stats['faces']} faces to {stats['path']}")
    t2 = time.perf_counter()
    scene.notes.append(f"timing: analyze {t1 - t0:.2f}s, build {t2 - t1:.2f}s")
    if report_path:
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(scene.to_json())
    return scene
