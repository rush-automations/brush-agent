"""Recipe: department-store café + work area (scan 438eb6cf…, "Scan 2026-11-07 10:57").

Grounding (see docs/case-studies.md): the phone only captured ~4.4 m of a tall feature wall, so
the wall elevation was measured from a photo mosaic projected onto the fitted wall plane
(``ba.wall_plane_points`` + ``ba.plane_mosaic``), with the plane depth tuned until the floor line
sat at z = 0 (4.1 m from the capture spot). Marble block and bar tables were placed by casting
rays from photo pixels (``ba.pixel_ray``) and confirmed by rendering through captures pf0005,
pf0006, pf0009.

Room coordinates: feature wall at y = 0, +X to the right when facing it, capture spot at
(0, -4.1), phone height 1.53 m.
"""

from __future__ import annotations

import math
import random

import brush_agent as ba
from brush_agent import scale, srgb

FRAME = ba.RoomFrame(origin=(-5.37, -2.61), x_axis_deg=104.2, floor_z=-1.44)
XL, XR, YB = -12.5, 12.5, -9.0
WALLTOP, SOFFIT = 5.6, 4.3

WALL, WALL2 = srgb(40, 52, 54), srgb(30, 40, 42)
GLASS, MULL = srgb(235, 240, 245), srgb(225, 226, 224)
CEIL, WHITE = srgb(236, 232, 226), srgb(238, 238, 236)
RATTAN, RATTAN_GLOW = srgb(214, 160, 80), srgb(255, 200, 120)
PIN, CREAM, BLACK = srgb(214, 182, 140), srgb(240, 222, 170), srgb(18, 18, 18)
MARBLE, MARBLE_D = srgb(140, 134, 124), srgb(28, 27, 26)
WALNUT, OAK, METAL = srgb(105, 55, 30), srgb(200, 160, 110), srgb(170, 170, 168)
STONE, GROUT = srgb(214, 200, 178), srgb(170, 158, 140)
GREEN, GREEN2, SOIL = srgb(48, 92, 40), srgb(80, 120, 50), srgb(35, 28, 22)
DOWN = (1.0, 0.92, 0.8)

# (centre x, width, arched fan top) — measured on the photo mosaic
WINDOWS = [(-11.0, 1.4, False), (-8.2, 2.2, True), (-2.05, 1.1, False), (0.0, 1.8, True), (2.05, 1.1, False), (6.3, 2.1, True), (9.4, 1.4, False)]
PIN_PANELS = [(-4.3, 1.5), (4.0, 1.4)]


def soffit_edge(x: float) -> float:
    return -2.7 - 0.7 * math.cos(math.pi * x / 14)


def feature_wall(b: ba.MeshBuilder) -> None:
    sill, l1, l2, topw, depth = 1.3, 3.7, 4.2, 5.3, 0.28
    edges = [XL] + [v for (xc, w, _) in WINDOWS for v in (xc - w / 2, xc + w / 2)] + [XR]
    for i in range(0, len(edges), 2):
        b.box(edges[i], 0, 0, edges[i + 1], 0.35, WALLTOP, WALL)
    for xc, w, arch in WINDOWS:
        xa, xb = xc - w / 2, xc + w / 2
        b.box(xa, 0, 0, xb, 0.35, sill, WALL)
        b.box(xa, 0, l1, xb, 0.35, l2, WALL)
        b.box(xa, 0, topw, xb, 0.35, WALLTOP, WALL)
        b.box(xa - 0.05, -0.12, sill - 0.06, xb + 0.05, 0.05, sill, WALL2)
        for za, zb in ((sill, l1), (l2, topw)):
            b.box(xa, depth, za, xb, depth + 0.02, zb, GLASS, "glow")
            b.box(xa, 0, za, xa + 0.04, depth, zb, WALL2)
            b.box(xb - 0.04, 0, za, xb, depth, zb, WALL2)
            y0, y1, mw = depth - 0.04, depth, 0.035
            b.box(xa + 0.04, y0, za, xb - 0.04, y1, za + 0.06, MULL)
            b.box(xa + 0.04, y0, zb - 0.06, xb - 0.04, y1, zb, MULL)
            b.box(xa + 0.04, y0, za, xa + 0.1, y1, zb, MULL)
            b.box(xb - 0.1, y0, za, xb - 0.04, y1, zb, MULL)
            ncol, nrow = max(2, round(w / 0.55)), max(2, round((zb - za) / 0.55))
            fan = arch and za == sill
            for k in range(1, ncol):
                xx = xa + w * k / ncol
                b.box(xx - mw / 2, y0, za, xx + mw / 2, y1, zb, MULL)
            for k in range(1, nrow):
                zz = za + (zb - za) * k / nrow
                if not fan or zz < zb - w / 2:
                    b.box(xa + 0.04, y0, zz - mw / 2, xb - 0.04, y1, zz + mw / 2, MULL)
            if fan:  # semicircular fan light in the top of the lower sash
                cz, r = zb - w / 2 + 0.02, w / 2 - 0.08
                b.box(xa + 0.04, y0, cz - mw / 2, xb - 0.04, y1, cz + mw / 2, MULL)
                for rr in (r, r * 0.55):
                    for s in range(16):
                        a0, a1 = math.pi * s / 16, math.pi * (s + 1) / 16
                        b.bar((xc + rr * math.cos(a0), y0 + 0.02, cz + rr * math.sin(a0)), (xc + rr * math.cos(a1), y0 + 0.02, cz + rr * math.sin(a1)), 0.04, mw, MULL, up=(0, 1, 0))
                for s in range(1, 6):
                    a = math.pi * s / 6
                    b.bar((xc + r * 0.55 * math.cos(a), y0 + 0.02, cz + r * 0.55 * math.sin(a)), (xc + r * math.cos(a), y0 + 0.02, cz + r * math.sin(a)), 0.04, mw, MULL, up=(0, 1, 0))
    for pc, pw in PIN_PANELS:  # rolling pins: 2 columns x 14
        b.box(pc - pw / 2, -0.04, 1.9, pc + pw / 2, 0.0, 5.3, WALL2)
        for col in (-1, 1):
            cx = pc + col * pw / 4
            for r in range(14):
                z = 2.05 + r * 0.235
                b.cyl((cx - 0.16, -0.1, z), (cx + 0.16, -0.1, z), 0.03, PIN, seg=12)
                b.cyl((cx - 0.27, -0.1, z), (cx - 0.16, -0.1, z), 0.014, PIN, seg=8)
                b.cyl((cx + 0.16, -0.1, z), (cx + 0.27, -0.1, z), 0.014, PIN, seg=8)
    # skeleton clock in front of the centre window
    from mathutils import Vector

    cc, n = Vector((0.0, -0.35, 2.9)), (0, -1, 0)
    b.ring(cc, n, 0.68, 0.76, 0.08, BLACK, "gloss", seg=64)
    b.ring(cc + Vector((0, 0.01, 0)), n, 0.46, 0.68, 0.03, CREAM, "glow", seg=64)
    b.ring(cc, n, 0.40, 0.46, 0.06, BLACK, "gloss")
    for h in range(12):
        a = 2 * math.pi * h / 12
        d = Vector((math.sin(a), 0, math.cos(a)))
        b.bar(cc + Vector((0, -0.03, 0)) + d * 0.49, cc + Vector((0, -0.03, 0)) + d * 0.65, 0.036 if h % 3 else 0.06, 0.02, BLACK, up=(0, 1, 0))
    for k in range(8):
        a = 2 * math.pi * k / 8
        d = Vector((math.sin(a), 0, math.cos(a)))
        b.bar(cc + Vector((0, 0.02, 0)), cc + Vector((0, 0.02, 0)) + d * 0.4, 0.024, 0.02, METAL, "gloss", up=(0, 1, 0))
    for ang, ln, wd in ((300, 0.42, 0.05), (65, 0.6, 0.036)):
        d = Vector((math.sin(math.radians(ang)), 0, math.cos(math.radians(ang))))
        b.bar(cc + Vector((0, -0.06, 0)), cc + Vector((0, -0.06, 0)) + d * ln, wd, 0.016, BLACK, "gloss", up=(0, 1, 0))


def ceiling(b: ba.MeshBuilder) -> None:
    ns = 60
    xs = [XL + (XR - XL) * i / ns for i in range(ns + 1)]
    for xa, xb in zip(xs, xs[1:]):
        ea, eb = soffit_edge(xa), soffit_edge(xb)
        b.quad([(xa, 0.35, WALLTOP), (xb, 0.35, WALLTOP), (xb, eb, WALLTOP), (xa, ea, WALLTOP)], CEIL)  # faces down
        b.quad([(xa, ea, SOFFIT), (xb, eb, SOFFIT), (xb, YB, SOFFIT), (xa, YB, SOFFIT)], CEIL)
        b.quad([(xa, ea, SOFFIT), (xb, eb, SOFFIT), (xb, eb, WALLTOP), (xa, ea, WALLTOP)], CEIL)  # curved fascia
    y = -3.9
    while y > YB + 0.5:
        x = XL + 1.25
        while x < XR:
            if y < soffit_edge(x) - 0.5:
                b.disc((x, y, SOFFIT - 0.003), (0, 0, -1), 0.07, DOWN, "glow", seg=16)
            x += 2.5
        y -= 2.0
    # pendant rail + tiered rattan pendants
    b.box(XL + 0.4, -1.64, 5.0, XR - 0.4, -1.56, 5.07, WHITE)
    for x in range(-12, 13, 3):
        b.cyl((x, -1.6, 5.07), (x, -1.6, WALLTOP), 0.006, WHITE, seg=6, smooth=False)
    for xc in (-10.5, -7.0, -3.5, 0.0, 3.5, 7.0, 10.5):
        b.cyl((xc, -1.6, 5.0), (xc, -1.6, 4.86), 0.01, METAL, seg=6)
        for k, r in enumerate((0.42, 0.35, 0.28, 0.21)):
            za = 4.86 - k * 0.16
            b.cyl((xc, -1.6, za - 0.15), (xc, -1.6, za), r, RATTAN, seg=32, caps=False)
            b.cyl((xc, -1.6, za - 0.145), (xc, -1.6, za - 0.005), r - 0.01, RATTAN_GLOW, "glow", seg=32, caps=False)
            b.ring((xc, -1.6, za), (0, 0, 1), r - 0.012, r, 0.012, RATTAN, seg=32)
        b.disc((xc, -1.6, 4.86), (0, 0, 1), 0.42, RATTAN, seg=32)
        b.cyl((xc, -1.6, 4.26), (xc, -1.6, 4.81), 0.09, RATTAN_GLOW, "glow", seg=12)
    # dark column with ceiling collar
    b.cyl((4.2, -3.9, 0), (4.2, -3.9, SOFFIT), 0.3, WALL2, "gloss", seg=40)
    b.ring((4.2, -3.9, SOFFIT - 0.01), (0, 0, 1), 0.3, 0.55, 0.02, METAL, "gloss", seg=40)
    b.box(XR, YB, 0, XR + 0.2, 0.35, WALLTOP, WALL)
    b.box(XL - 0.2, YB, 0, XL, 0.35, WALLTOP, srgb(228, 222, 212))


def cafe_and_work_area(b: ba.MeshBuilder) -> None:
    rnd = random.Random(3)
    # café counter ("coffee spot") — fluted oak front, quartz top, back counter, espresso, pastry case
    b.box(-12.2, -1.2, 0, -6.0, -2.0, 0.98, OAK)
    for k in range(1, 12):
        x = -12.2 + k * (6.2 / 12)
        b.box(x - 0.012, -2.02, 0.08, x + 0.012, -2.0, 0.95, srgb(176, 136, 90))
    b.box(-12.25, -1.15, 0.98, -5.95, -2.08, 1.04, WHITE, "gloss")
    b.box(-12.25, -2.0, 0, -5.95, -1.94, 0.08, BLACK)
    b.box(-12.2, -0.12, 0, -6.2, -0.75, 0.9, WALL2)
    b.box(-12.25, -0.1, 0.9, -6.15, -0.8, 0.94, WHITE, "gloss")
    b.box(-10.0, -1.3, 1.04, -9.2, -1.75, 1.5, METAL, "gloss")
    b.box(-8.0, -1.3, 1.04, -6.4, -1.9, 1.45, srgb(250, 246, 236), "glow")
    b.box(-8.02, -1.28, 1.45, -6.38, -1.92, 1.48, BLACK)
    # hanging sign (blank plaque) facing along the wall
    b.box(-5.93, -0.6, 2.42, -5.87, -3.2, 2.98, BLACK)
    b.box(-5.95, -0.65, 2.47, -5.85, -3.15, 2.93, srgb(236, 228, 206))
    for y in (-0.9, -2.9):
        b.cyl((-5.9, y, 2.98), (-5.9, y, SOFFIT), 0.005, METAL, seg=6, smooth=False)
    # marble-clad block (located by ray-casting from capture pf0009)
    xa, xb, ya, yb, h = -4.6, -2.1, -1.0, -2.1, 1.1
    b.box(xa, ya, 0, xb, yb, h - 0.05, MARBLE_D, "gloss")
    b.box(xa - 0.02, ya + 0.02, h - 0.07, xb + 0.02, yb - 0.02, h, MARBLE, "gloss")
    b.box(xa + 0.12, ya - 0.12, h - 0.002, xb - 0.12, yb + 0.12, h + 0.004, MARBLE_D, "gloss")
    for fx, s in ((xb, 0.025), (xa, -0.025)):
        b.box(fx, ya, 0, fx + s, ya - 0.1, h - 0.07, MARBLE, "gloss")
        b.box(fx, yb + 0.1, 0, fx + s, yb, h - 0.07, MARBLE, "gloss")
        b.box(fx, ya, 0, fx + s, yb, 0.1, MARBLE, "gloss")
        b.box(fx, ya, h - 0.17, fx + s, yb, h - 0.07, MARBLE, "gloss")
    for fy, s in ((ya, 0.025), (yb, -0.025)):
        for x0, x1 in ((xa, xa + 0.1), (xb - 0.1, xb), ((xa + xb) / 2 - 0.05, (xa + xb) / 2 + 0.05)):
            b.box(x0, fy, 0, x1, fy + s, h - 0.07, MARBLE, "gloss")
        b.box(xa, fy, 0, xb, fy + s, 0.1, MARBLE, "gloss")
        b.box(xa, fy, h - 0.17, xb, fy + s, h - 0.07, MARBLE, "gloss")

    def bar_table(x, y):
        b.cyl((x, y, 1.02), (x, y, 1.06), 0.36, WALNUT, "gloss", seg=40)
        b.cyl((x, y, 0.02), (x, y, 1.02), 0.04, BLACK, seg=12)
        b.cyl((x, y, 0), (x, y, 0.025), 0.26, BLACK, "gloss", seg=32)

    def bar_stool(x, y):
        b.cyl((x, y, 0.72), (x, y, 0.77), 0.18, WALNUT, "gloss")
        b.cyl((x, y, 0.02), (x, y, 0.72), 0.022, BLACK, seg=10)
        b.cyl((x, y, 0), (x, y, 0.02), 0.2, BLACK)
        b.ring((x, y, 0.3), (0, 0, 1), 0.16, 0.18, 0.015, BLACK, seg=24)

    for tx, ty, a in ((-0.9, -3.4, 2.4), (-2.3, -3.95, 3.5), (0.3, -6.2, 0.6), (-4.4, -4.6, 1.2), (1.7, -4.8, 2.0)):
        bar_table(tx, ty)
        bar_stool(tx + 0.55 * math.cos(a), ty + 0.55 * math.sin(a))
        bar_stool(tx + 0.55 * math.cos(a + 2.6), ty + 0.55 * math.sin(a + 2.6))

    def chair(x, y, face):
        f = (math.cos(face), math.sin(face), 0)
        s = (-f[1], f[0], 0)
        b.obox((x, y, 0.45), f, s, (0, 0, 1), 0.22, 0.22, 0.02, WALNUT, "gloss")
        b.obox((x - f[0] * 0.21, y - f[1] * 0.21, 0.72), f, s, (0, 0, 1), 0.015, 0.21, 0.15, WALNUT, "gloss")
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py = x + f[0] * 0.18 * sx + s[0] * 0.18 * sy, y + f[1] * 0.18 * sx + s[1] * 0.18 * sy
                b.cyl((px, py, 0), (px, py, 0.44), 0.012, BLACK, seg=6)

    def desk(x0, y0, x1, y1, h=0.75):
        b.box(x0, y0, h - 0.04, x1, y1, h, WALNUT, "gloss")
        for px, py in ((x0 + 0.06, y0 - 0.06), (x1 - 0.06, y0 - 0.06), (x0 + 0.06, y1 + 0.06), (x1 - 0.06, y1 + 0.06)):
            b.box(px - 0.02, py - 0.02, 0, px + 0.02, py + 0.02, h - 0.04, BLACK)

    def laptop(x, y, face):
        f = (math.cos(face), math.sin(face), 0)
        s = (-f[1], f[0], 0)
        b.obox((x, y, 0.757), f, s, (0, 0, 1), 0.16, 0.12, 0.007, srgb(90, 92, 96), "gloss")
        b.obox((x + f[0] * 0.15, y + f[1] * 0.15, 0.867), (0, 0, 1), s, f, 0.11, 0.12, 0.004, srgb(150, 170, 200), "glow")

    for dx, dy in ((-10.3, -4.6), (-8.0, -4.6), (-10.3, -6.6), (-8.0, -6.6)):
        desk(dx - 0.75, dy + 0.4, dx + 0.75, dy - 0.4)
        chair(dx - 0.35, dy + 0.7, -math.pi / 2)
        chair(dx + 0.35, dy - 0.7, math.pi / 2)
        laptop(dx - 0.35, dy + 0.15, -math.pi / 2)
    desk(6.0, -5.4, 9.6, -6.5)
    for k in range(3):
        x = 6.6 + k * 1.2
        chair(x, -5.05, -math.pi / 2)
        chair(x, -6.85, math.pi / 2)
        if k != 1:
            laptop(x, -5.7, -math.pi / 2)
    # palm in a dark planter by the right wall
    b.cyl((11.4, -0.9, 0), (11.4, -0.9, 0.65), 0.38, WALL2, "gloss", seg=32, r2=0.33)
    b.disc((11.4, -0.9, 0.6), (0, 0, 1), 0.32, SOIL, seg=24)
    b.cyl((11.4, -0.9, 0.6), (11.45, -0.85, 2.3), 0.05, srgb(110, 85, 60), seg=10, r2=0.035)
    for j in range(14):
        a = 2 * math.pi * j / 14 + rnd.uniform(-0.2, 0.2)
        el, ln = rnd.uniform(-0.3, 0.5), rnd.uniform(0.9, 1.3)
        tip = (11.45 + math.cos(a) * math.cos(el) * ln, -0.85 + math.sin(a) * math.cos(el) * ln, 2.3 + math.sin(el) * ln)
        b.bar((11.45, -0.85, 2.3), tip, 0.18, 0.008, GREEN if j % 2 else GREEN2)


def build(b: ba.MeshBuilder) -> None:
    b.tiled_floor(XL, XR, YB, 0.0, tile=(1.2, 0.6), color=STONE, grout_color=GROUT)
    feature_wall(b)
    ceiling(b)
    cafe_and_work_area(b)


def main(obj=None, backup: bool = True) -> dict:
    if backup and obj is None:
        ba.backup_brushmesh()
    b = ba.MeshBuilder()
    build(b)
    return b.write(FRAME, obj=obj)
