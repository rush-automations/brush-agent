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

    def add_glb(
        self,
        path: str | Path,
        *,
        offset: Sequence[float] = (0.0, 0.0, 0.0),
        rotate_z_deg: float = 0.0,
        scale_xyz: float | Sequence[float] = 1.0,
        ground_z: float | None = None,
        mat: str = "matte",
    ) -> int:
        """Merge an external GLB asset (e.g. from ``generate_3d_asset``) into this builder in Z-up meters."""
        from .glb import read_glb

        mesh = read_glb(path, to_z_up=True)
        v = mesh.vertices.copy()
        if len(v) == 0 or len(mesh.faces) == 0:
            return 0
        if isinstance(scale_xyz, (int, float)):
            v *= float(scale_xyz)
        else:
            v *= np.asarray(scale_xyz, dtype=np.float64).reshape(1, 3)
        if abs(rotate_z_deg) > 1e-6:
            th = math.radians(rotate_z_deg)
            c, s = math.cos(th), math.sin(th)
            x, y = v[:, 0].copy(), v[:, 1].copy()
            v[:, 0] = c * x - s * y
            v[:, 1] = s * x + c * y
        if ground_z is not None:
            v[:, 2] += float(ground_z) - float(v[:, 2].min())
        v += np.asarray(offset, dtype=np.float64).reshape(1, 3)
        return self._add_chunk(v, mesh.faces, mesh.colors, mat)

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

    def sphere(
        self,
        center,
        r: float,
        color: Color,
        mat: str = "matte",
        seg: int = 24,
        rings: int = 16,
        scale_xyz: Sequence[float] = (1.0, 1.0, 1.0),
    ):
        """Smooth UV sphere / ellipsoid (globes, cushions, domes, knobs, foliage)."""
        c = np.asarray(center, dtype=np.float64)
        sc = np.asarray(scale_xyz, dtype=np.float64) * float(r)
        verts: list[tuple[float, float, float]] = [(float(c[0]), float(c[1]), float(c[2] - sc[2]))]
        for j in range(1, rings):
            phi = -math.pi / 2 + math.pi * j / rings
            cp, sp = math.cos(phi), math.sin(phi)
            for i in range(seg):
                th = 2.0 * math.pi * i / seg
                verts.append((float(c[0] + sc[0] * cp * math.cos(th)), float(c[1] + sc[1] * cp * math.sin(th)), float(c[2] + sc[2] * sp)))
        top_idx = len(verts)
        verts.append((float(c[0]), float(c[1]), float(c[2] + sc[2])))

        faces: list[tuple[int, ...]] = []
        # bottom cap
        for i in range(seg):
            faces.append((0, 1 + (i + 1) % seg, 1 + i))
        # middle bands
        for j in range(rings - 2):
            r0 = 1 + j * seg
            r1 = 1 + (j + 1) * seg
            for i in range(seg):
                ni = (i + 1) % seg
                faces.append((r0 + i, r0 + ni, r1 + ni, r1 + i))
        # top cap
        last_ring = 1 + (rings - 2) * seg
        for i in range(seg):
            faces.append((last_ring + i, last_ring + (i + 1) % seg, top_idx))
        return self._add_chunk(np.asarray(verts, dtype=np.float64), faces, color, mat)

    def capsule(self, a, b, r: float, color: Color, mat: str = "matte", seg: int = 20, rings: int = 6):
        """Cylinder from ``a`` to ``b`` with smooth hemispherical endcaps (rails, limbs, armrests)."""
        pa = np.asarray(a, dtype=np.float64)
        pb = np.asarray(b, dtype=np.float64)
        d = pb - pa
        if float(np.linalg.norm(d)) < 1e-9:
            return self.sphere(pa, r, color, mat=mat, seg=seg, rings=rings * 2)
        ax = _unit(d)
        t = _orthogonal(ax)
        s = np.cross(ax, t)
        rad = float(r)

        ring_pts: list[np.ndarray] = []
        angles = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
        unit_circ = np.outer(np.cos(angles), t) + np.outer(np.sin(angles), s)

        # Bottom hemisphere (from south pole toward equator at pa)
        south = pa - ax * rad
        for j in range(1, rings + 1):
            phi = -math.pi / 2 + (math.pi / 2) * j / rings
            ring_pts.append(pa + ax * (rad * math.sin(phi)) + unit_circ * (rad * math.cos(phi)))
        # Top hemisphere (from equator at pb toward north pole)
        for j in range(0, rings):
            phi = (math.pi / 2) * j / rings
            ring_pts.append(pb + ax * (rad * math.sin(phi)) + unit_circ * (rad * math.cos(phi)))
        north = pb + ax * rad

        verts = np.vstack([south[None, :], *ring_pts, north[None, :]])
        n_rings = len(ring_pts)
        top_idx = len(verts) - 1
        faces: list[tuple[int, ...]] = []
        for i in range(seg):
            faces.append((0, 1 + (i + 1) % seg, 1 + i))
        for j in range(n_rings - 1):
            r0 = 1 + j * seg
            r1 = 1 + (j + 1) * seg
            for i in range(seg):
                ni = (i + 1) % seg
                faces.append((r0 + i, r0 + ni, r1 + ni, r1 + i))
        last_r = 1 + (n_rings - 1) * seg
        for i in range(seg):
            faces.append((last_r + i, last_r + (i + 1) % seg, top_idx))
        return self._add_chunk(verts, faces, color, mat)

    def rounded_box(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        r: float = 0.03,
        color: Color = (0.7, 0.7, 0.7),
        mat: str = "matte",
        seg: int = 4,
    ):
        """Smooth beveled/rounded box (cushions, tabletops, armrests, appliances, modern furniture)."""
        xa, xb = sorted((float(x0), float(x1)))
        ya, yb = sorted((float(y0), float(y1)))
        za, zb = sorted((float(z0), float(z1)))
        hx, hy, hz = 0.5 * (xb - xa), 0.5 * (yb - ya), 0.5 * (zb - za)
        rad = min(float(r), hx * 0.48, hy * 0.48, hz * 0.48)
        if rad <= 1e-5:
            return self.box(xa, ya, za, xb, yb, zb, color, mat)
        cx, cy, cz = 0.5 * (xa + xb), 0.5 * (ya + yb), 0.5 * (za + zb)
        ix, iy, iz = hx - rad, hy - rad, hz - rad

        # Build a subdivided cube and project each vertex onto the rounded-box surface
        n = max(2, int(seg)) * 2 + 1
        u = np.linspace(-1.0, 1.0, n)

        def _project(pts: np.ndarray) -> np.ndarray:
            # Map unit cube point -> inner core + normalized offset * rad
            core = np.column_stack([pts[:, 0] * hx, pts[:, 1] * hy, pts[:, 2] * hz])
            clamped = np.column_stack([
                np.clip(core[:, 0], -ix, ix),
                np.clip(core[:, 1], -iy, iy),
                np.clip(core[:, 2], -iz, iz),
            ])
            diff = core - clamped
            nrm = np.linalg.norm(diff, axis=1, keepdims=True)
            safe = np.where(nrm > 1e-9, diff / np.maximum(nrm, 1e-9), 0.0)
            return clamped + safe * rad + np.array([cx, cy, cz])

        # 6 faces of the cube
        face_specs = [
            (lambda a, b: np.column_stack([a, b, np.ones_like(a)])),     # +Z
            (lambda a, b: np.column_stack([b, a, -np.ones_like(a)])),    # -Z
            (lambda a, b: np.column_stack([np.ones_like(a), a, b])),     # +X
            (lambda a, b: np.column_stack([-np.ones_like(a), b, a])),    # -X
            (lambda a, b: np.column_stack([b, np.ones_like(a), a])),     # +Y
            (lambda a, b: np.column_stack([a, -np.ones_like(a), b])),    # -Y
        ]
        aa, bb = np.meshgrid(u, u, indexing="ij")
        af, bf = aa.ravel(), bb.ravel()
        total = 0
        grid_faces = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(n - 1) for j in range(n - 1)]
        for fn in face_specs:
            pts = _project(fn(af, bf))
            total += self._add_chunk(pts, grid_faces, color, mat)
        return total

    def lathe(
        self,
        profile_rz: Sequence[tuple[float, float]],
        center=(0.0, 0.0, 0.0),
        color: Color = (0.75, 0.75, 0.75),
        mat: str = "matte",
        seg: int = 32,
        cap_bottom: bool = True,
        cap_top: bool = True,
    ):
        """Surface of revolution around +Z from a list of ``(radius, z)`` pairs (vases, shades, bowls, legs)."""
        if len(profile_rz) < 2:
            return 0
        c = np.asarray(center, dtype=np.float64)
        angles = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        rings = []
        for rad, z in profile_rz:
            r_val = max(0.0, float(rad))
            pts = np.column_stack([c[0] + r_val * ca, c[1] + r_val * sa, np.full(seg, c[2] + float(z))])
            rings.append(pts)
        verts = np.vstack(rings)
        m = len(rings)
        faces: list[tuple[int, ...]] = []
        for j in range(m - 1):
            r0, r1 = j * seg, (j + 1) * seg
            for i in range(seg):
                ni = (i + 1) % seg
                faces.append((r0 + i, r0 + ni, r1 + ni, r1 + i))
        if cap_bottom and profile_rz[0][0] > 1e-5:
            faces.append(tuple(range(seg - 1, -1, -1)))
        if cap_top and profile_rz[-1][0] > 1e-5:
            base = (m - 1) * seg
            faces.append(tuple(range(base, base + seg)))
        return self._add_chunk(verts, faces, color, mat)

    def tube(
        self,
        points: Sequence[Sequence[float]],
        radius: float | Sequence[float],
        color: Color = (0.5, 0.5, 0.5),
        mat: str = "matte",
        seg: int = 16,
        closed: bool = False,
        caps: bool = True,
    ):
        """Smooth swept circular tube along a 3D polyline/curve (bent chair frames, lamp necks, handles, pipes)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        if n < 2:
            return 0
        radii = np.full(n, float(radius)) if isinstance(radius, (int, float)) else np.asarray(radius, dtype=np.float64)
        if len(radii) != n:
            radii = np.resize(radii, n)

        # Compute tangents
        tangents = np.empty_like(pts)
        for i in range(n):
            if i == 0:
                t = pts[1] - pts[0] if not closed else pts[1] - pts[-1]
            elif i == n - 1:
                t = pts[-1] - pts[-2] if not closed else pts[0] - pts[-2]
            else:
                t = pts[i + 1] - pts[i - 1]
            tangents[i] = _unit(t) if float(np.linalg.norm(t)) > 1e-9 else np.array([0.0, 0.0, 1.0])

        # Parallel transport frame (Bishop frame) for twist-free smooth tubes
        normals = np.empty_like(pts)
        normals[0] = _orthogonal(tangents[0])
        for i in range(1, n):
            prev_t, cur_t = tangents[i - 1], tangents[i]
            v = normals[i - 1] - np.dot(normals[i - 1], cur_t) * cur_t
            normals[i] = _unit(v) if float(np.linalg.norm(v)) > 1e-6 else _orthogonal(cur_t)

        angles = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        rings = []
        for i in range(n):
            n_vec = normals[i]
            b_vec = np.cross(tangents[i], n_vec)
            ring = pts[i] + (np.outer(ca, n_vec) + np.outer(sa, b_vec)) * float(radii[i])
            rings.append(ring)

        verts = np.vstack(rings)
        faces: list[tuple[int, ...]] = []
        limit = n if closed else n - 1
        for j in range(limit):
            r0 = j * seg
            r1 = ((j + 1) % n) * seg
            for i in range(seg):
                ni = (i + 1) % seg
                faces.append((r0 + i, r0 + ni, r1 + ni, r1 + i))
        if caps and not closed:
            faces.append(tuple(range(seg - 1, -1, -1)))
            base = (n - 1) * seg
            faces.append(tuple(range(base, base + seg)))
        return self._add_chunk(verts, faces, color, mat)

    def loft(
        self,
        sections: Sequence[Sequence[Sequence[float]]],
        color: Color = (0.7, 0.7, 0.7),
        mat: str = "matte",
        closed: bool = False,
        caps: bool = True,
    ):
        """Smooth lofted surface connecting ordered 3D cross-section rings of equal point count."""
        if len(sections) < 2:
            return 0
        rings = [np.asarray(sec, dtype=np.float64).reshape(-1, 3) for sec in sections]
        seg = len(rings[0])
        if seg < 3 or any(len(r) != seg for r in rings):
            raise ValueError("All loft sections must have the same number of points (>= 3)")
        verts = np.vstack(rings)
        m = len(rings)
        faces: list[tuple[int, ...]] = []
        limit = m if closed else m - 1
        for j in range(limit):
            r0 = j * seg
            r1 = ((j + 1) % m) * seg
            for i in range(seg):
                ni = (i + 1) % seg
                faces.append((r0 + i, r0 + ni, r1 + ni, r1 + i))
        if caps and not closed:
            faces.append(tuple(range(seg - 1, -1, -1)))
            base = (m - 1) * seg
            faces.append(tuple(range(base, base + seg)))
        return self._add_chunk(verts, faces, color, mat)

    def torus(
        self,
        center,
        normal,
        r_major: float,
        r_minor: float,
        color: Color = (0.7, 0.7, 0.7),
        mat: str = "matte",
        seg: int = 32,
        tube_seg: int = 16,
    ):
        """Smooth torus/donut centered at ``center`` with axis ``normal``."""
        c = np.asarray(center, dtype=np.float64)
        n = _unit(normal)
        t = _orthogonal(n)
        s = np.cross(n, t)
        angles = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
        pts = c + (np.outer(np.cos(angles), t) + np.outer(np.sin(angles), s)) * float(r_major)
        return self.tube(pts, float(r_minor), color, mat=mat, seg=tube_seg, closed=True, caps=False)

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

    # ------------------------------------------------------------ geometry modifiers & SDF sculpting
    def _replace_arrays(self, verts: np.ndarray, faces: np.ndarray, cols: np.ndarray, mats: np.ndarray | None = None) -> None:
        self._verts = [verts] if len(verts) else []
        self._faces = [faces] if len(faces) else []
        self._colors = [cols] if len(cols) else []
        if mats is None:
            mats = np.zeros(len(faces), dtype=np.int32)
        self._mats = [mats] if len(faces) else []
        self._n_verts = len(verts)

    def deform_region(
        self,
        center: Sequence[float],
        radius: float,
        *,
        translate: Sequence[float] = (0.0, 0.0, 0.0),
        scale_xyz: Sequence[float] = (1.0, 1.0, 1.0),
        rotate_deg: Sequence[float] = (0.0, 0.0, 0.0),
        falloff: str = "smooth",
    ) -> int:
        """Blender-style proportional soft-deformation around ``center`` within ``radius``."""
        from .modifiers import apply_proportional_deform

        verts, faces, cols, mats = self._compact()
        if len(verts) == 0:
            return 0
        new_v = apply_proportional_deform(
            verts,
            center,
            radius,
            translate=translate,
            scale_xyz=scale_xyz,
            rotate_deg=rotate_deg,
            falloff=falloff,
        )
        self._replace_arrays(new_v, faces, cols, mats)
        return len(new_v)

    def bend(
        self,
        angle_deg: float,
        *,
        axis: str = "z",
        bend_dir: str = "x",
        z_range: tuple[float, float] | None = None,
    ) -> int:
        """Smoothly bend the mesh (or height band) along ``axis`` toward ``bend_dir``."""
        from .modifiers import apply_bend

        verts, faces, cols, mats = self._compact()
        if len(verts) == 0:
            return 0
        self._replace_arrays(apply_bend(verts, angle_deg, axis=axis, bend_dir=bend_dir, z_range=z_range), faces, cols, mats)
        return len(verts)

    def taper(
        self,
        scale_bottom: float = 1.0,
        scale_top: float = 0.6,
        *,
        axis: str = "z",
        z_range: tuple[float, float] | None = None,
    ) -> int:
        """Smoothly taper cross-section width along ``axis``."""
        from .modifiers import apply_taper

        verts, faces, cols, mats = self._compact()
        if len(verts) == 0:
            return 0
        self._replace_arrays(apply_taper(verts, scale_bottom, scale_top, axis=axis, z_range=z_range), faces, cols, mats)
        return len(verts)

    def twist(
        self,
        angle_deg: float,
        *,
        axis: str = "z",
        z_range: tuple[float, float] | None = None,
    ) -> int:
        """Smoothly twist the mesh around ``axis``."""
        from .modifiers import apply_twist

        verts, faces, cols, mats = self._compact()
        if len(verts) == 0:
            return 0
        self._replace_arrays(apply_twist(verts, angle_deg, axis=axis, z_range=z_range), faces, cols, mats)
        return len(verts)

    def subdivide_smooth(
        self,
        *,
        iterations: int = 1,
        taubin_steps: int = 3,
        lam: float = 0.45,
        mu: float = -0.48,
    ) -> int:
        """Subdivide triangles and apply volume-preserving Taubin smoothing."""
        from .modifiers import subdivide_midpoint, taubin_smooth

        verts, faces, cols, _ = self._compact()
        if len(verts) == 0 or len(faces) == 0:
            return 0
        if iterations > 0:
            verts, faces, cols = subdivide_midpoint(verts, faces, cols, iterations=iterations)
        if taubin_steps > 0:
            verts = taubin_smooth(verts, faces, steps=taubin_steps, lam=lam, mu=mu)
        self._replace_arrays(verts, faces, cols)
        return len(faces)

    def recolor_region(
        self,
        color: Color,
        *,
        center: Sequence[float] | None = None,
        radius: float | None = None,
        z_range: tuple[float, float] | None = None,
        box: Sequence[float] | None = None,
        strength: float = 1.0,
        falloff: str = "smooth",
    ) -> int:
        """Smoothly recolor or tint vertices inside a radial sphere, height band, or box."""
        from .modifiers import _falloff_weights

        verts, faces, cols, mats = self._compact()
        if len(verts) == 0:
            return 0
        target = np.asarray(color, dtype=np.float64)[:3].reshape(1, 3)
        w = np.ones(len(verts), dtype=np.float64)
        if center is not None and radius is not None:
            dist = np.linalg.norm(verts - np.asarray(center, dtype=np.float64).reshape(1, 3), axis=1)
            w *= _falloff_weights(dist, radius, falloff=falloff)
        if z_range is not None:
            z0, z1 = float(z_range[0]), float(z_range[1])
            w *= ((verts[:, 2] >= z0) & (verts[:, 2] <= z1)).astype(np.float64)
        if box is not None:
            x0, y0, z0, x1, y1, z1 = [float(b) for b in box]
            inside = (
                (verts[:, 0] >= x0) & (verts[:, 0] <= x1)
                & (verts[:, 1] >= y0) & (verts[:, 1] <= y1)
                & (verts[:, 2] >= z0) & (verts[:, 2] <= z1)
            )
            w *= inside.astype(np.float64)
        w = np.clip(w * float(strength), 0.0, 1.0)
        new_cols = cols * (1.0 - w[:, None]) + target * w[:, None]
        self._replace_arrays(verts, faces, new_cols, mats)
        return int((w > 1e-4).sum())

    def mirror(self, axis: str = "x", *, merge: bool = True) -> int:
        """Mirror the mesh across the X, Y, or Z=0 plane (optionally merging with the original)."""
        verts, faces, cols, mats = self._compact()
        if len(verts) == 0 or len(faces) == 0:
            return 0
        ia = {"x": 0, "y": 1, "z": 2}[axis.lower()]
        mv = verts.copy()
        mv[:, ia] *= -1.0
        mf = faces[:, [0, 2, 1]].copy()  # flip winding to preserve outward normals
        if merge:
            nv = np.vstack([verts, mv])
            nf = np.vstack([faces, mf + len(verts)])
            nc = np.vstack([cols, cols])
            nm = np.concatenate([mats, mats])
            self._replace_arrays(nv, nf, nc, nm)
            return len(nf)
        self._replace_arrays(mv, mf, cols, mats)
        return len(mf)

    def sdf_sculpt(
        self,
        sdf_fn,
        bounds_min: Sequence[float],
        bounds_max: Sequence[float],
        color: Color = (0.7, 0.7, 0.7),
        *,
        resolution: int = 44,
        mat: str = "matte",
    ) -> int:
        """Extract a smooth organic mesh from a vectorized SDF ``sdf_fn(pts_Nx3) -> dist_N``."""
        from .modifiers import extract_sdf_mesh

        verts, faces = extract_sdf_mesh(sdf_fn, bounds_min, bounds_max, resolution=resolution)
        if len(verts) == 0 or len(faces) == 0:
            return 0
        return self._add_chunk(verts, faces, color, mat)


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
