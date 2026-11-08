"""Build clean geometry in room coordinates and write it INTO BrushMesh.

Output contract (from the user, and what Brush can carry):

* Modify ``BrushMesh`` only — never leave new objects behind. Build here, call :meth:`write`.
* Everything Brush shows comes from one per-vertex colour (``Col``, POINT domain, linear
  floats; the add-on converts to sRGB). Every primitive gets its own vertices, so colour
  regions stay crisp. Model visual detail as geometry (tile + grout, mullions, numerals) —
  procedural textures and UVs do not survive a publish.
* Three material slots read ``Col`` so Blender renders match what Brush gets:
  0 ``MX_Matte``, 1 ``MX_Gloss`` (low roughness), 2 ``MX_Glow`` (emission = Col).

Typical use (inside Blender, via MCP ``execute_blender_code``)::

    import brush_agent as ba
    frame = ba.RoomFrame((2.83, 8.12), -33.6, -0.96)
    b = ba.MeshBuilder()
    b.box(0, -10, 0, 12, 0, 0.02, ba.srgb(214, 200, 178), "gloss")
    ba.backup_brushmesh()
    b.write(frame)              # replaces BrushMesh geometry

Editing an already-rebuilt BrushMesh in place::

    b = ba.MeshBuilder.from_brushmesh(frame)          # existing geometry, in room coords
    b.delete_where(lambda x, y, z: -4.7 < x < 4.5 and -2.8 < y < -0.85 and z > 0.001)
    b.box(...)
    b.write(frame)
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

MAT = {"matte": 0, "gloss": 1, "glow": 2}
MAT_NAMES = ("MX_Matte", "MX_Gloss", "MX_Glow")

Color = Sequence[float]


def srgb(r: float, g: float, b: float) -> tuple[float, float, float]:
    """0-255 sRGB (what you eyeball from a photo) -> linear floats for ``Col``."""

    def ch(v: float) -> float:
        c = v / 255.0
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92

    return (ch(r), ch(g), ch(b))


def scale(color: Color, k: float) -> tuple[float, float, float]:
    return tuple(min(1.0, max(0.0, c * k)) for c in color[:3])


class MeshBuilder:
    def __init__(self, bm=None):
        import bmesh

        self.bm = bm or bmesh.new()
        layers = self.bm.verts.layers.float_color
        self.col = layers.get("Col") or layers.new("Col")

    # ------------------------------------------------------------ plumbing
    def _v(self, co):
        return self.bm.verts.new(co)

    def finish(self, verts, faces, color: Color, mat: str = "matte"):
        rgba = (float(color[0]), float(color[1]), float(color[2]), 1.0)
        for v in verts:
            v[self.col] = rgba
        idx = MAT[mat]
        made = []
        for f in faces:
            try:
                face = self.bm.faces.new(f)
            except ValueError:  # duplicate face
                continue
            face.material_index = idx
            made.append(face)
        return made

    # ------------------------------------------------------------ primitives
    def box(self, x0, y0, z0, x1, y1, z1, color: Color, mat: str = "matte"):
        """Axis-aligned box from two corners (any order)."""
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        z0, z1 = sorted((z0, z1))
        p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        v = [self._v(c) for c in p]
        return self.finish(
            v,
            [(v[0], v[3], v[2], v[1]), (v[4], v[5], v[6], v[7]), (v[0], v[1], v[5], v[4]), (v[1], v[2], v[6], v[5]), (v[2], v[3], v[7], v[6]), (v[3], v[0], v[4], v[7])],
            color,
            mat,
        )

    def obox(self, center, ax, ay, az, hx, hy, hz, color: Color, mat: str = "matte"):
        """Oriented box: centre, three axis directions (normalised here), half sizes."""
        from mathutils import Vector

        c = Vector(center)
        ax = Vector(ax).normalized() * hx
        ay = Vector(ay).normalized() * hy
        az = Vector(az).normalized() * hz
        v = [self._v(c + sx * ax + sy * ay + sz * az) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
        return self.finish(
            v,
            [(v[0], v[2], v[3], v[1]), (v[4], v[5], v[7], v[6]), (v[0], v[1], v[5], v[4]), (v[1], v[3], v[7], v[5]), (v[3], v[2], v[6], v[7]), (v[2], v[0], v[4], v[6])],
            color,
            mat,
        )

    def bar(self, a, b, width, depth, color: Color, mat: str = "matte", up=(0, 0, 1)):
        """Rectangular bar between two points (mullions, rails, rotated strips)."""
        from mathutils import Vector

        a, b = Vector(a), Vector(b)
        d = b - a
        u = Vector(up)
        if abs(d.normalized().dot(u)) > 0.99:
            u = Vector((1, 0, 0))
        side = d.cross(u).normalized()
        return self.obox((a + b) / 2, d, side, side.cross(d), d.length / 2, width / 2, depth / 2, color, mat)

    def cyl(self, a, b, r, color: Color, mat: str = "matte", seg: int = 24, r2: float | None = None, caps: bool = True, smooth: bool = True):
        """Cylinder / cone frustum from point a to point b."""
        from mathutils import Vector

        a, b = Vector(a), Vector(b)
        ax = (b - a).normalized()
        t = ax.orthogonal().normalized()
        s = ax.cross(t)
        r2 = r if r2 is None else r2
        ring = [t * math.cos(2 * math.pi * i / seg) + s * math.sin(2 * math.pi * i / seg) for i in range(seg)]
        ra = [self._v(a + d * r) for d in ring]
        rb = [self._v(b + d * r2) for d in ring]
        faces = [(ra[i], ra[(i + 1) % seg], rb[(i + 1) % seg], rb[i]) for i in range(seg)]
        if caps:
            faces += [tuple(reversed(ra)), tuple(rb)]
        made = self.finish(ra + rb, faces, color, mat)
        if smooth:
            for f in made[:seg]:
                f.smooth = True
        return made

    def ring(self, center, normal, r_in, r_out, depth, color: Color, mat: str = "matte", seg: int = 48):
        """Flat annulus with thickness (clock rims, collars, pendant tiers)."""
        from mathutils import Vector

        c = Vector(center)
        n = Vector(normal).normalized()
        t = n.orthogonal().normalized()
        s = n.cross(t)

        def circ(r, off):
            return [self._v(c + n * off + (t * math.cos(2 * math.pi * i / seg) + s * math.sin(2 * math.pi * i / seg)) * r) for i in range(seg)]

        fo, fi, bo, bi = circ(r_out, depth / 2), circ(r_in, depth / 2), circ(r_out, -depth / 2), circ(r_in, -depth / 2)
        faces = []
        for i in range(seg):
            j = (i + 1) % seg
            faces += [(fi[i], fi[j], fo[j], fo[i]), (bo[i], bo[j], bi[j], bi[i]), (fo[i], fo[j], bo[j], bo[i]), (bi[i], bi[j], fi[j], fi[i])]
        return self.finish(fo + fi + bo + bi, faces, color, mat)

    def disc(self, center, normal, r, color: Color, mat: str = "matte", seg: int = 32):
        """Single-sided disc facing ``normal`` (downlights, table tops seen from above)."""
        from mathutils import Vector

        c = Vector(center)
        n = Vector(normal).normalized()
        t = n.orthogonal().normalized()
        s = n.cross(t)
        v = [self._v(c + (t * math.cos(2 * math.pi * i / seg) + s * math.sin(2 * math.pi * i / seg)) * r) for i in range(seg)]
        if t.cross(s).dot(n) < 0:
            v.reverse()
        return self.finish(v, [tuple(v)], color, mat)

    def quad(self, corners: Iterable, color: Color, mat: str = "matte"):
        """Single polygon from 3+ corners in counter-clockwise order (as seen from its front)."""
        v = [self._v(c) for c in corners]
        return self.finish(v, [tuple(v)], color, mat)

    def grid_quad(self, origin, du, dv, nu: int, nv: int, color_fn: Callable[[float, float], Color], mat: str = "matte"):
        """Subdivided rectangle with a colour per vertex from ``color_fn(s, t)`` (s,t in 0..1).

        Use it to bake gradients/images into vertex colours (e.g. a video-wall graphic).
        Vertices are shared inside the grid, so colours blend smoothly.
        """
        from mathutils import Vector

        o, du, dv = Vector(origin), Vector(du), Vector(dv)
        grid = {}
        for i in range(nu + 1):
            for j in range(nv + 1):
                s, t = i / nu, j / nv
                v = self._v(o + du * s + dv * t)
                c = color_fn(s, t)
                v[self.col] = (c[0], c[1], c[2], 1.0)
                grid[i, j] = v
        idx = MAT[mat]
        for i in range(nu):
            for j in range(nv):
                self.bm.faces.new((grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])).material_index = idx

    def tiled_floor(self, x0, x1, y0, y1, tile=(1.2, 0.6), grout=0.006, color: Color = srgb(214, 200, 178), grout_color: Color = srgb(170, 158, 140), jitter=0.05, running_bond=True, thickness=0.02, seed=1, mat="gloss"):
        """Floor of individual tiles over a grout bed — survives publish as real geometry."""
        import random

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
                    self.box(xa + grout, ya + grout, -thickness, xb - grout, y - grout, 0.0, scale(color, 1 + rnd.uniform(-jitter, jitter)), mat)
                x += tw
            y, row = ya, row + 1

    def slats(self, start, end, at, z0, z1, along: str = "x", facing: int = -1, pitch=0.045, radius=0.016, color: Color = srgb(184, 120, 60), mat="matte", vary=0.12, seed=2, seg=8):
        """Vertical half-round wood slats (acoustic slat walls).

        ``along="x"``: slats spaced from x=start..end on the plane y=at, bulging toward ``facing``*Y.
        ``along="y"``: spaced over y on the plane x=at, bulging toward ``facing``*X.
        Each slat gets a slightly different tone (``vary``), which reads well in vertex colours.
        """
        import random

        rnd = random.Random(seed)
        n = int(abs(end - start) / pitch)
        step = pitch if end > start else -pitch
        for k in range(n):
            c = start + (k + 0.5) * step
            pts = []
            for i in range(seg):
                a = math.pi * i / (seg - 1)
                t, d = c + radius * math.cos(a), at + facing * radius * math.sin(a)
                pts.append((t, d) if along == "x" else (d, t))
            vb = [self._v((p[0], p[1], z0)) for p in pts]
            vt = [self._v((p[0], p[1], z1)) for p in pts]
            faces = [(vb[i], vb[i + 1], vt[i + 1], vt[i]) for i in range(seg - 1)]
            for f in self.finish(vb + vt, faces, scale(color, 1 + rnd.uniform(-vary, vary)), mat):
                f.smooth = True
        self.bm.normal_update()

    # ------------------------------------------------------------ editing
    def delete_where(self, pred: Callable[[float, float, float], bool]) -> int:
        """Delete vertices (and their faces) whose room-space position satisfies ``pred(x, y, z)``.

        Primitives own their vertices, so pick regions that contain whole pieces.
        """
        import bmesh

        dead = [v for v in self.bm.verts if pred(v.co.x, v.co.y, v.co.z)]
        bmesh.ops.delete(self.bm, geom=dead, context="VERTS")
        return len(dead)

    @classmethod
    def from_brushmesh(cls, frame, obj=None) -> "MeshBuilder":
        """Load BrushMesh's current geometry into a builder, transformed into room coordinates."""
        import bmesh
        import bpy

        obj = obj or bpy.data.objects["BrushMesh"]
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(frame.matrix().inverted() @ obj.matrix_world)
        return cls(bm)

    # ------------------------------------------------------------ output
    def write(self, frame, obj=None, free: bool = True):
        """Replace ``obj`` (default BrushMesh) geometry with this builder's, converting room -> object space.

        Keeps the object, its transform and name, so Brush pull/publish and the capture cameras stay valid.
        """
        import bpy

        obj = obj or bpy.data.objects["BrushMesh"]
        self.bm.transform(obj.matrix_world.inverted() @ frame.matrix())
        me = obj.data
        self.bm.to_mesh(me)
        attr = me.color_attributes.get("Col")
        if attr is not None:
            me.color_attributes.active_color = attr
        ensure_materials(me)
        me.update()
        stats = dict(verts=len(me.vertices), faces=len(me.polygons))
        if free:
            self.bm.free()
        return stats


def ensure_materials(me) -> None:
    """Give ``me`` exactly the three Col-driven slots (MX_Matte, MX_Gloss, MX_Glow)."""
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
