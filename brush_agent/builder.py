"""Pure-NumPy geometry builder for vertex-colored GLB (and optional Blender) output.

Output contract (what Brush carries):
* Everything Brush renders comes from per-vertex colors (``COLOR_0``). Every primitive
  gets its own vertices so color regions stay crisp. Model visual detail as geometry
  (tile + grout, mullions, slats, CAD features) — UV textures do not survive upload.
* Build in room coordinates (meters, +Z up), then export directly to a Y-up binary GLB
  with :meth:`MeshBuilder.write_glb`.

Typical GLB -> GLB use::

    import brush_agent as ba

    frame = ba.RoomFrame((2.83, 8.12), -33.6, -0.96)
    b = ba.MeshBuilder()
    b.tiled_floor(-4, 4, -6, 0)
    b.box(-4, 0, 0, 4, 0.25, 3.2, ba.srgb(220, 218, 212))
    b.write_glb("output.glb", frame)

In-place editing of an existing GLB::

    b = ba.MeshBuilder.from_glb("input.glb", frame)
    b.delete_where(lambda x, y, z: -2.0 < x < 2.0 and -2.0 < y < -0.5 and z > 0.05)
    b.box(...)
    b.write_glb("output.glb", frame)

Mixing with ``build123d`` B-rep CAD shapes (optional ``cad`` extra)::

    from build123d import Box, fillet
    part = fillet(Box(1.2, 0.7, 0.04).edges(), radius=0.015)
    b.add_build123d(part, ba.srgb(190, 150, 105), offset=(0.0, -2.0, 0.75))
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .glb import read_glb, write_glb

MAT = {"matte": 0, "gloss": 1, "glow": 2}
MAT_NAMES = ("MX_Matte", "MX_Gloss", "MX_Glow")

Color = Sequence[float]


def srgb(r: float, g: float, b: float) -> tuple[float, float, float]:
    """0-255 sRGB (eyeballed from a photo) -> linear floats in [0, 1]."""

    def ch(v: float) -> float:
        c = v / 255.0
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92

    return (ch(r), ch(g), ch(b))


def scale(color: Color, k: float) -> tuple[float, float, float]:
    return tuple(min(1.0, max(0.0, float(c) * k)) for c in color[:3])  # type: ignore[return-value]


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Zero-length direction vector")
    return v / n


def _orthogonal(v: np.ndarray) -> np.ndarray:
    """Return a unit vector perpendicular to unit vector ``v``."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return _unit(np.cross(v, ref))


def _triangulate(face: Sequence[int]) -> list[tuple[int, int, int]]:
    """Fan-triangulate a polygon face (3+ vertex indices)."""
    if len(face) < 3:
        return []
    a = int(face[0])
    return [(a, int(face[i]), int(face[i + 1])) for i in range(1, len(face) - 1)]


class MeshBuilder:
    """Pure-NumPy builder producing triangulated, per-vertex-colored meshes."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._mats: list[np.ndarray] = []
        self._n_verts: int = 0

    def _add_chunk(
        self,
        verts: np.ndarray,
        faces: Sequence[Sequence[int]] | np.ndarray,
        colors: np.ndarray | Color,
        mat: str = "matte",
    ) -> int:
        v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        if len(v) == 0:
            return 0
        if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.shape[1] == 3:
            tris = faces.astype(np.int32, copy=False)
        else:
            tri_list: list[tuple[int, int, int]] = []
            for f in faces:
                tri_list.extend(_triangulate(f))
            if not tri_list:
                return 0
            tris = np.asarray(tri_list, dtype=np.int32)

        col_arr = np.asarray(colors, dtype=np.float64)
        if col_arr.ndim == 1:
            c = np.broadcast_to(col_arr[:3], (len(v), 3)).copy()
        else:
            c = col_arr[:, :3].copy()

        base = self._n_verts
        self._verts.append(v)
        self._colors.append(c)
        self._faces.append(tris + base)
        self._mats.append(np.full(len(tris), MAT.get(mat, 0), dtype=np.int32))
        self._n_verts += len(v)
        return len(tris)

    # ------------------------------------------------------------ primitives
    def add_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        color: Color | np.ndarray = (0.6, 0.6, 0.6),
        mat: str = "matte",
        offset: Sequence[float] | None = None,
    ) -> int:
        """Add an arbitrary triangulated mesh (vertices (N,3), faces (M,3))."""
        v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3).copy()
        if offset is not None:
            v += np.asarray(offset, dtype=np.float64).reshape(1, 3)
        return self._add_chunk(v, np.asarray(faces, dtype=np.int32).reshape(-1, 3), color, mat)

    def add_build123d(
        self,
        shape: Any,
        color: Color = (0.6, 0.6, 0.6),
        mat: str = "matte",
        tolerance: float = 0.01,
        angular_tolerance: float = 0.2,
        offset: Sequence[float] | None = None,
        scale_factor: float = 1.0,
    ) -> int:
        """Tessellate a ``build123d`` Shape/Part/Solid/Compound and add it to this builder.

        ``build123d`` uses Z-up coordinates just like ``MeshBuilder``. If your CAD part was
        authored in millimeters, pass ``scale_factor=0.001`` to convert to meters.
        """
        obj = getattr(shape, "part", shape)
        if not hasattr(obj, "tessellate"):
            raise TypeError(f"Expected a build123d Shape/Part with .tessellate(), got {type(shape).__name__}")
        raw_verts, raw_tris = obj.tessellate(tolerance, angular_tolerance)
        if not raw_verts or not raw_tris:
            return 0
        verts = np.asarray([[float(p.X), float(p.Y), float(p.Z)] for p in raw_verts], dtype=np.float64)
        if scale_factor != 1.0:
            verts *= float(scale_factor)
        faces = np.asarray(raw_tris, dtype=np.int32).reshape(-1, 3)
        return self.add_mesh(verts, faces, color=color, mat=mat, offset=offset)

    def box(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, color: Color, mat: str = "matte"):
        """Axis-aligned box from two corners (any order)."""
        x0, x1 = sorted((float(x0), float(x1)))
        y0, y1 = sorted((float(y0), float(y1)))
        z0, z1 = sorted((float(z0), float(z1)))
        p = np.array(
            [
                (x0, y0, z0),
                (x1, y0, z0),
                (x1, y1, z0),
                (x0, y1, z0),
                (x0, y0, z1),
                (x1, y0, z1),
                (x1, y1, z1),
                (x0, y1, z1),
            ],
            dtype=np.float64,
        )
        faces = [
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ]
        return self._add_chunk(p, faces, color, mat)

    def obox(self, center, ax, ay, az, hx: float, hy: float, hz: float, color: Color, mat: str = "matte"):
        """Oriented box: centre, three axis directions (auto-orthogonalised if degenerate), half sizes."""
        c = np.asarray(center, dtype=np.float64)
        ax_v = np.asarray(ax, dtype=np.float64)
        ay_v = np.asarray(ay, dtype=np.float64)
        az_v = np.asarray(az, dtype=np.float64)
        ex = _unit(ax_v) if float(np.linalg.norm(ax_v)) > 1e-9 else np.array([1.0, 0.0, 0.0])
        if float(np.linalg.norm(ay_v)) > 1e-9 and abs(float(np.dot(ex, _unit(ay_v)))) < 0.99:
            ey = _unit(ay_v - np.dot(ay_v, ex) * ex)
        else:
            ey = _orthogonal(ex)
        if float(np.linalg.norm(az_v)) > 1e-9 and abs(float(np.dot(np.cross(ex, ey), _unit(az_v)))) > 0.05:
            ez = _unit(az_v)
        else:
            ez = _unit(np.cross(ex, ey))
        vx, vy, vz = ex * float(hx), ey * float(hy), ez * float(hz)
        p = np.array(
            [c + sx * vx + sy * vy + sz * vz for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)],
            dtype=np.float64,
        )
        faces = [
            (0, 2, 3, 1),
            (4, 5, 7, 6),
            (0, 1, 5, 4),
            (1, 3, 7, 5),
            (3, 2, 6, 7),
            (2, 0, 4, 6),
        ]
        return self._add_chunk(p, faces, color, mat)

    def bar(self, a, b, width: float, depth: float, color: Color, mat: str = "matte", up=(0, 0, 1)):
        """Rectangular bar between two points (mullions, rails, rotated strips)."""
        pa = np.asarray(a, dtype=np.float64)
        pb = np.asarray(b, dtype=np.float64)
        d = pb - pa
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            return 0
        dn = d / length
        u = _unit(np.asarray(up, dtype=np.float64))
        if abs(float(np.dot(dn, u))) > 0.99:
            u = np.array([1.0, 0.0, 0.0])
        side = _unit(np.cross(dn, u))
        return self.obox(0.5 * (pa + pb), dn, side, np.cross(side, dn), length / 2, width / 2, depth / 2, color, mat)

    def cyl(
        self,
        a,
        b,
        r: float,
        color: Color,
        mat: str = "matte",
        seg: int = 24,
        r2: float | None = None,
        caps: bool = True,
        smooth: bool = True,
    ):
        """Cylinder / cone frustum from point a to point b."""
        del smooth  # kept for API compatibility with Blender version
        pa = np.asarray(a, dtype=np.float64)
        pb = np.asarray(b, dtype=np.float64)
        ax = _unit(pb - pa)
        t = _orthogonal(ax)
        s = np.cross(ax, t)
        r2_val = float(r if r2 is None else r2)
        angles = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
        ring = np.outer(np.cos(angles), t) + np.outer(np.sin(angles), s)
        ra = pa + ring * float(r)
        rb = pb + ring * r2_val
        verts = np.vstack([ra, rb])
        faces: list[tuple[int, ...]] = [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)]
        if caps:
            faces.append(tuple(range(seg - 1, -1, -1)))
            faces.append(tuple(range(seg, 2 * seg)))
        return self._add_chunk(verts, faces, color, mat)

    def ring(self, center, normal, r_in: float, r_out: float, depth: float, color: Color, mat: str = "matte", seg: int = 48):
        """Flat annulus with thickness (clock rims, collars, pendant tiers)."""
        c = np.asarray(center, dtype=np.float64)
        n = _unit(normal)
        t = _orthogonal(n)
        s = np.cross(n, t)
        angles = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
        unit_ring = np.outer(np.cos(angles), t) + np.outer(np.sin(angles), s)
        fo = c + n * (depth / 2) + unit_ring * r_out
        fi = c + n * (depth / 2) + unit_ring * r_in
        bo = c - n * (depth / 2) + unit_ring * r_out
        bi = c - n * (depth / 2) + unit_ring * r_in
        verts = np.vstack([fo, fi, bo, bi])
        faces: list[tuple[int, int, int, int]] = []
        for i in range(seg):
            j = (i + 1) % seg
            # offsets: fo=0, fi=seg, bo=2*seg, bi=3*seg
            faces.append((seg + i, seg + j, j, i))
            faces.append((2 * seg + i, 2 * seg + j, 3 * seg + j, 3 * seg + i))
            faces.append((i, j, 2 * seg + j, 2 * seg + i))
            faces.append((3 * seg + i, 3 * seg + j, seg + j, seg + i))
        return self._add_chunk(verts, faces, color, mat)

    def disc(self, center, normal, r: float, color: Color, mat: str = "matte", seg: int = 32):
        """Single-sided disc facing ``normal`` (downlights, table tops seen from above)."""
        c = np.asarray(center, dtype=np.float64)
        n = _unit(normal)
        t = _orthogonal(n)
        s = np.cross(n, t)
        angles = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
        verts = c + (np.outer(np.cos(angles), t) + np.outer(np.sin(angles), s)) * float(r)
        idx = list(range(seg))
        if float(np.dot(np.cross(t, s), n)) < 0:
            idx.reverse()
        return self._add_chunk(verts, [tuple(idx)], color, mat)

    def quad(self, corners: Iterable, color: Color, mat: str = "matte"):
        """Single polygon from 3+ corners in counter-clockwise order (as seen from its front)."""
        verts = np.asarray(list(corners), dtype=np.float64).reshape(-1, 3)
        return self._add_chunk(verts, [tuple(range(len(verts)))], color, mat)

    def grid_quad(self, origin, du, dv, nu: int, nv: int, color_fn: Callable[[float, float], Color], mat: str = "matte"):
        """Subdivided rectangle with a colour per vertex from ``color_fn(s, t)`` (s,t in 0..1)."""
        o = np.asarray(origin, dtype=np.float64)
        u = np.asarray(du, dtype=np.float64)
        v = np.asarray(dv, dtype=np.float64)
        verts = np.empty(((nu + 1) * (nv + 1), 3), dtype=np.float64)
        cols = np.empty(((nu + 1) * (nv + 1), 3), dtype=np.float64)
        for i in range(nu + 1):
            s = i / nu
            for j in range(nv + 1):
                t = j / nv
                k = i * (nv + 1) + j
                verts[k] = o + u * s + v * t
                c = color_fn(s, t)
                cols[k] = (float(c[0]), float(c[1]), float(c[2]))
        faces: list[tuple[int, int, int, int]] = []
        for i in range(nu):
            for j in range(nv):
                a = i * (nv + 1) + j
                b = (i + 1) * (nv + 1) + j
                c_idx = (i + 1) * (nv + 1) + (j + 1)
                d = i * (nv + 1) + (j + 1)
                faces.append((a, b, c_idx, d))
        return self._add_chunk(verts, faces, cols, mat)

    def tiled_floor(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        tile=(1.2, 0.6),
        grout: float = 0.006,
        color: Color = srgb(214, 200, 178),
        grout_color: Color = srgb(170, 158, 140),
        jitter: float = 0.05,
        running_bond: bool = True,
        thickness: float = 0.02,
        seed: int = 1,
        mat: str = "gloss",
    ):
        """Floor of individual tiles over a grout bed — survives upload as real geometry."""
        rnd = random.Random(seed)
        tw, th = tile
        self.box(x0, y0, -thickness - 0.04, x1, y1, -thickness, grout_color)
        y, row = y1, 0
        while y > y0 + 1e-6:
            ya = max(y - th, y0)
            x = x0 - (tw / 2 if running_bond and row % 2 else 0.0)
            while x < x1 - 1e-6:
                xa, xb = max(x, x0), min(x + tw, x1)
                if xb - xa > 0.02:
                    self.box(
                        xa + grout,
                        ya + grout,
                        -thickness,
                        xb - grout,
                        y - grout,
                        0.0,
                        scale(color, 1 + rnd.uniform(-jitter, jitter)),
                        mat,
                    )
                x += tw
            y, row = ya, row + 1

    def slats(
        self,
        start: float | Sequence[float],
        end: float | Sequence[float],
        at: float,
        z0: float,
        z1: float,
        along: str = "x",
        facing: int = -1,
        pitch: float = 0.045,
        radius: float = 0.016,
        color: Color = srgb(184, 120, 60),
        mat: str = "matte",
        vary: float = 0.12,
        seed: int = 2,
        seg: int = 8,
    ):
        """Vertical half-round wood slats (acoustic slat walls)."""
        idx_axis = 0 if along == "x" else 1
        s_val = float(start[idx_axis]) if isinstance(start, (tuple, list, np.ndarray)) else float(start)
        e_val = float(end[idx_axis]) if isinstance(end, (tuple, list, np.ndarray)) else float(end)
        rnd = random.Random(seed)
        n = int(abs(e_val - s_val) / pitch)
        step = pitch if e_val > s_val else -pitch
        for k in range(n):
            c = s_val + (k + 0.5) * step
            pts = []
            for i in range(seg):
                a = math.pi * i / (seg - 1)
                t, d = c + radius * math.cos(a), at + facing * radius * math.sin(a)
                pts.append((t, d) if along == "x" else (d, t))
            vb = [(p[0], p[1], z0) for p in pts]
            vt = [(p[0], p[1], z1) for p in pts]
            verts = np.asarray(vb + vt, dtype=np.float64)
            faces = [(i, i + 1, seg + i + 1, seg + i) for i in range(seg - 1)]
            self._add_chunk(verts, faces, scale(color, 1 + rnd.uniform(-vary, vary)), mat)

    # ------------------------------------------------------------ editing
    def _compact(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self._verts:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.int32),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0,), dtype=np.int32),
            )
        verts = np.concatenate(self._verts, axis=0)
        faces = np.concatenate(self._faces, axis=0)
        cols = np.concatenate(self._colors, axis=0)
        mats = np.concatenate(self._mats, axis=0)
        self._verts = [verts]
        self._faces = [faces]
        self._colors = [cols]
        self._mats = [mats]
        self._n_verts = len(verts)
        return verts, faces, cols, mats

    def delete_where(self, pred: Callable[[float, float, float], bool]) -> int:
        """Delete vertices (and any incident faces) where ``pred(x, y, z)`` is True."""
        verts, faces, cols, mats = self._compact()
        if len(verts) == 0:
            return 0
        dead = np.array([bool(pred(float(v[0]), float(v[1]), float(v[2]))) for v in verts], dtype=bool)
        n_dead = int(dead.sum())
        if n_dead == 0:
            return 0
        keep_v = ~dead
        keep_f = keep_v[faces].all(axis=1)
        new_idx = np.full(len(verts), -1, dtype=np.int32)
        new_idx[keep_v] = np.arange(int(keep_v.sum()), dtype=np.int32)
        kept_verts = verts[keep_v]
        kept_cols = cols[keep_v]
        kept_faces = new_idx[faces[keep_f]]
        kept_mats = mats[keep_f]
        self._verts = [kept_verts] if len(kept_verts) else []
        self._colors = [kept_cols] if len(kept_cols) else []
        self._faces = [kept_faces] if len(kept_faces) else []
        self._mats = [kept_mats] if len(kept_mats) else []
        self._n_verts = len(kept_verts)
        return n_dead

    def delete_box(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, pad: float = 0.01) -> int:
        """Delete vertices inside the axis-aligned Z-up box [x0..x1, y0..y1, z0..z1] (expanded by ``pad``)."""
        xa, xb = sorted((float(x0), float(x1)))
        ya, yb = sorted((float(y0), float(y1)))
        za, zb = sorted((float(z0), float(z1)))
        return self.delete_where(
            lambda x, y, z: (xa - pad <= x <= xb + pad) and (ya - pad <= y <= yb + pad) and (za - pad <= z <= zb + pad)
        )

    def transform_box(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        *,
        translate: Sequence[float] = (0.0, 0.0, 0.0),
        rotate_z_deg: float = 0.0,
        scale_xyz: Sequence[float] = (1.0, 1.0, 1.0),
        color: Color | None = None,
        pad: float = 0.01,
    ) -> int:
        """Transform (scale around bottom-center, rotate around XY center, translate) and optionally recolor vertices in box."""
        verts, faces, cols, mats = self._compact()
        if len(verts) == 0:
            return 0
        xa, xb = sorted((float(x0), float(x1)))
        ya, yb = sorted((float(y0), float(y1)))
        za, zb = sorted((float(z0), float(z1)))
        mask = (
            (verts[:, 0] >= xa - pad)
            & (verts[:, 0] <= xb + pad)
            & (verts[:, 1] >= ya - pad)
            & (verts[:, 1] <= yb + pad)
            & (verts[:, 2] >= za - pad)
            & (verts[:, 2] <= zb + pad)
        )
        n_sel = int(mask.sum())
        if n_sel == 0:
            return 0
        sel = verts[mask].copy()
        pivot = np.array([0.5 * (xa + xb), 0.5 * (ya + yb), za], dtype=np.float64)
        rel = sel - pivot
        rel *= np.asarray(scale_xyz, dtype=np.float64).reshape(1, 3)
        if abs(rotate_z_deg) > 1e-9:
            a = math.radians(rotate_z_deg)
            ca, sa = math.cos(a), math.sin(a)
            rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rel = rel @ rot.T
        verts[mask] = pivot + rel + np.asarray(translate, dtype=np.float64).reshape(1, 3)
        if color is not None:
            cols[mask] = np.asarray(color[:3], dtype=np.float64)
        self._verts = [verts]
        self._faces = [faces]
        self._colors = [cols]
        self._mats = [mats]
        return n_sel

    def duplicate_box(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        *,
        translate: Sequence[float] = (0.0, 0.0, 0.0),
        rotate_z_deg: float = 0.0,
        scale_xyz: Sequence[float] = (1.0, 1.0, 1.0),
        color: Color | None = None,
        pad: float = 0.01,
    ) -> int:
        """Duplicate geometry inside the given Z-up box, applying optional scale/rotation/translation/color."""
        verts, faces, cols, _ = self._compact()
        if len(verts) == 0 or len(faces) == 0:
            return 0
        xa, xb = sorted((float(x0), float(x1)))
        ya, yb = sorted((float(y0), float(y1)))
        za, zb = sorted((float(z0), float(z1)))
        mask = (
            (verts[:, 0] >= xa - pad)
            & (verts[:, 0] <= xb + pad)
            & (verts[:, 1] >= ya - pad)
            & (verts[:, 1] <= yb + pad)
            & (verts[:, 2] >= za - pad)
            & (verts[:, 2] <= zb + pad)
        )
        face_mask = mask[faces].all(axis=1)
        if not face_mask.any():
            return 0
        sel_faces = faces[face_mask]
        used_idx, inv = np.unique(sel_faces.ravel(), return_inverse=True)
        new_verts = verts[used_idx].copy()
        new_cols = cols[used_idx].copy()
        new_faces = inv.reshape(-1, 3).astype(np.int32)

        pivot = np.array([0.5 * (xa + xb), 0.5 * (ya + yb), za], dtype=np.float64)
        rel = new_verts - pivot
        rel *= np.asarray(scale_xyz, dtype=np.float64).reshape(1, 3)
        if abs(rotate_z_deg) > 1e-9:
            a = math.radians(rotate_z_deg)
            ca, sa = math.cos(a), math.sin(a)
            rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rel = rel @ rot.T
        new_verts = pivot + rel + np.asarray(translate, dtype=np.float64).reshape(1, 3)
        if color is not None:
            new_cols[:] = np.asarray(color[:3], dtype=np.float64)
        return self._add_chunk(new_verts, new_faces, new_cols)

    @classmethod
    def from_glb(cls, path: str | Path, frame=None) -> "MeshBuilder":
        """Load a binary GLB file into a builder (transformed into ``frame`` if given)."""
        mesh = read_glb(path, to_z_up=True)
        b = cls()
        if len(mesh.vertices) > 0 and len(mesh.faces) > 0:
            verts = frame.to_room(mesh.vertices) if frame is not None else mesh.vertices
            b._add_chunk(verts, mesh.faces, mesh.colors)
        return b

    # ------------------------------------------------------------ output
    def to_arrays(self, frame=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(vertices_z_up, faces, linear_rgb)`` in world Z-up coordinates."""
        verts, faces, cols, _ = self._compact()
        if frame is not None and len(verts) > 0:
            verts = frame.to_world(verts)
        return verts, faces, cols

    def write_glb(self, path: str | Path, frame=None) -> dict[str, Any]:
        """Write this builder's geometry as a Brush-compatible Y-up binary GLB."""
        verts, faces, cols = self.to_arrays(frame=frame)
        return write_glb(path, verts, faces, cols, from_z_up=True, colors_linear=True)

    # ------------------------------------------------------------ optional Blender bridge
    @classmethod
    def from_brushmesh(cls, frame, obj=None) -> "MeshBuilder":
        """Load Blender's BrushMesh into a builder (Blender-only)."""
        import bpy

        obj = obj or bpy.data.objects["BrushMesh"]
        me = obj.data
        me.calc_loop_triangles()
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)
        m = np.array(obj.matrix_world)
        world = co @ m[:3, :3].T + m[:3, 3]
        room = frame.to_room(world) if frame is not None else world
        tris = np.array([list(t.vertices) for t in me.loop_triangles], dtype=np.int32).reshape(-1, 3)
        attr = me.color_attributes.get("Col")
        if attr is not None and attr.domain == "POINT":
            col = np.empty(n * 4, np.float32)
            attr.data.foreach_get("color", col)
            rgb = col.reshape(-1, 4)[:, :3].astype(np.float64)
        else:
            rgb = np.full((n, 3), 0.5)
        b = cls()
        b._add_chunk(room, tris, rgb)
        return b

    def write(self, frame, obj=None, free: bool = True):
        """Write into Blender's BrushMesh object (Blender-only)."""
        del free
        import bmesh
        import bpy

        obj = obj or bpy.data.objects["BrushMesh"]
        verts, faces, cols = self.to_arrays(frame=frame)
        _, _, _, mats = self._compact()
        inv = np.linalg.inv(np.array(obj.matrix_world))
        local = verts @ inv[:3, :3].T + inv[:3, 3]

        bm = bmesh.new()
        col_layer = bm.verts.layers.float_color.new("Col")
        bm_verts = []
        for p, c in zip(local, cols):
            v = bm.verts.new((float(p[0]), float(p[1]), float(p[2])))
            v[col_layer] = (float(c[0]), float(c[1]), float(c[2]), 1.0)
            bm_verts.append(v)
        for tri, midx in zip(faces, mats):
            try:
                f = bm.faces.new((bm_verts[int(tri[0])], bm_verts[int(tri[1])], bm_verts[int(tri[2])]))
                f.material_index = int(midx)
            except ValueError:
                continue
        me = obj.data
        bm.to_mesh(me)
        bm.free()
        attr = me.color_attributes.get("Col")
        if attr is not None:
            me.color_attributes.active_color = attr
        ensure_materials(me)
        me.update()
        return dict(verts=len(me.vertices), faces=len(me.polygons))


def ensure_materials(me) -> None:
    """Give ``me`` exactly the three Col-driven slots (MX_Matte, MX_Gloss, MX_Glow) (Blender-only)."""
    import bpy

    def make(name: str, kind: str):
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_type = "GEOMETRY"
        attr.attribute_name = "Col"
        if kind == "glow":
            e = nt.nodes.new("ShaderNodeEmission")
            e.inputs["Strength"].default_value = 3.0
            nt.links.new(attr.outputs["Color"], e.inputs["Color"])
            nt.links.new(e.outputs[0], out.inputs[0])
        else:
            b = nt.nodes.new("ShaderNodeBsdfPrincipled")
            b.inputs["Roughness"].default_value = 0.8 if kind == "matte" else 0.25
            nt.links.new(attr.outputs["Color"], b.inputs["Base Color"])
            nt.links.new(b.outputs[0], out.inputs[0])
        return m

    wanted = [make(n, k) for n, k in zip(MAT_NAMES, ("matte", "gloss", "glow"))]
    if [m.name if m else None for m in me.materials] != list(MAT_NAMES):
        me.materials.clear()
        for m in wanted:
            me.materials.append(m)
