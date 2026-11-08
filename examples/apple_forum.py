"""Recipe: retail "forum" theatre (scan 2ddbb80d…, "Scan Nov 7 at 5:25 PM").

Grounding (see docs/case-studies.md): room frame fitted by RANSAC on the wall band; the scan was
sheared (97 deg / 76 deg corners) so it was squared to the longest wall (the screen wall).
Video-wall width (8 m) came from comparing a render through capture pf0002 with the photo.

Run inside Blender (MCP execute_blender_code)::

    import sys; sys.path.insert(0, r"C:\\path\\to\\brush-agent")
    import brush_agent as ba; ba.reload()
    from examples import apple_forum; import importlib; importlib.reload(apple_forum)
    apple_forum.main()          # backs up and replaces BrushMesh

Room coordinates: +X along the screen wall (left corner = 0), screen wall at y = 0, interior y < 0.
"""

from __future__ import annotations

import math

import brush_agent as ba
from brush_agent import srgb

FRAME = ba.RoomFrame(origin=(2.83, 8.12), x_axis_deg=-33.6, floor_z=-0.96)
W, D = 12.5, 10.5

OAK = srgb(190, 128, 66)
DARK = srgb(36, 32, 30)
PLASTER = srgb(238, 238, 236)
STONE = srgb(204, 202, 196)
GROUT = srgb(170, 168, 162)
LEATHER = srgb(206, 136, 70)
WHITE = srgb(240, 240, 240)
STEEL = srgb(200, 200, 205)
LED = (1.0, 0.95, 0.88)


def screen_color(s: float, t: float):
    """Abstract diagonal light ribbon on a dark field (no logos/brand content)."""
    f = s * math.cos(math.radians(25)) - t * math.sin(math.radians(25)) + 0.06
    stops = [(0.0, (0.005, 0.006, 0.02)), (0.38, (0.01, 0.02, 0.08)), (0.5, (0.35, 0.45, 1.0)), (0.56, (0.95, 0.55, 0.85)), (0.66, (0.02, 0.02, 0.07)), (1.0, (0.005, 0.006, 0.02))]
    f = min(max(f, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if a <= f <= b:
            k = (f - a) / (b - a)
            return tuple(ca[i] + (cb[i] - ca[i]) * k for i in range(3))
    return stops[-1][1]


def build(b: ba.MeshBuilder) -> None:
    # floor: large light stone tiles
    b.tiled_floor(-0.3, W + 0.3, -D - 0.3, 0.3, tile=(0.9, 0.9), running_bond=False, color=STONE, grout_color=GROUT)
    # dark backing walls + vertical oak slats (screen wall and both sides)
    b.box(0, 0.0, 0, W, 0.08, 3.95, DARK)
    b.box(-0.08, -D, 0, 0.0, 0, 4.35, DARK)
    b.box(W, -D, 0, W + 0.08, 0, 4.35, DARK)
    b.slats(0.04, W - 0.04, at=0.0, z0=0.06, z1=3.72, along="x", facing=-1, color=OAK)
    b.slats(-D, 0.0, at=0.0, z0=0.06, z1=3.55, along="y", facing=+1, color=OAK, seed=3)
    b.slats(-D, 0.0, at=W, z0=0.06, z1=3.55, along="y", facing=-1, color=OAK, seed=4)
    # back wall with a wide opening to the store
    b.box(-0.08, -D - 0.15, 0, 3.0, -D, 4.35, PLASTER)
    b.box(9.5, -D - 0.15, 0, W + 0.08, -D, 4.35, PLASTER)
    b.box(3.0, -D - 0.15, 3.1, 9.5, -D, 4.35, PLASTER)
    # video wall (8 m x 3.1 m), baked gradient
    sw, sb, st = 8.0, 0.48, 3.58
    x0 = W / 2 - sw / 2
    b.box(x0 - 0.04, -0.12, sb - 0.04, x0 + sw + 0.04, -0.02, st + 0.04, STEEL, "gloss")
    b.grid_quad((x0, -0.125, sb), (sw, 0, 0), (0, 0, st - sb), 64, 26, screen_color, "glow")
    # stepped ceiling rising toward the back so the LED coves face the audience
    tiers = [(0.0, -3.6, 3.85), (-3.6, -7.1, 4.05), (-7.1, -D, 4.25)]
    for i, (ya, yb, zz) in enumerate(tiers):
        b.box(-0.1, yb, zz, W + 0.1, ya, zz + 0.1, PLASTER)
        if i:
            prev = tiers[i - 1][2]
            b.box(-0.1, ya, prev, W + 0.1, ya + 0.03, zz, PLASTER)
            b.box(0.05, ya - 0.01, prev + 0.04, W - 0.05, ya, zz - 0.03, LED, "glow")
    for y, zz in ((-1.3, 3.85), (-2.7, 3.85), (-4.6, 4.05), (-6.1, 4.05), (-8.2, 4.25), (-9.6, 4.25)):
        for k in range(7):
            b.disc((0.9 + k * (W - 1.8) / 6, y, zz - 0.003), (0, 0, -1), 0.06, LED, "glow", seg=16)
    # three rows of slim oak benches with a centre aisle
    for y in (-3.3, -4.5, -5.7):
        for xa, xb in ((1.3, 5.6), (6.9, 11.2)):
            b.box(xa, y - 0.19, 0.415, xb, y + 0.19, 0.46, OAK)
            for xl in (xa + 0.25, xb - 0.29):
                b.box(xl, y - 0.16, 0, xl + 0.04, y + 0.16, 0.415, OAK)
            b.box(xa + 0.25, y - 0.02, 0.12, xb - 0.25, y + 0.02, 0.16, OAK)
    # open oak cube seats near the screen (some stacked)
    for x, y, z in ((1.0, -1.2, 0), (1.0, -1.2, 0.42), (1.5, -1.25, 0), (1.25, -1.75, 0), (11.5, -1.2, 0), (11.5, -1.2, 0.42), (11.0, -1.3, 0), (11.3, -1.8, 0), (3.0, -2.2, 0), (9.6, -2.2, 0)):
        s, t = 0.42, 0.025
        b.box(x - s / 2, y - s / 2, z, x + s / 2, y + s / 2, z + t, OAK)
        b.box(x - s / 2, y - s / 2, z + s - t, x + s / 2, y + s / 2, z + s, OAK)
        b.box(x - s / 2, y - s / 2, z + t, x - s / 2 + t, y + s / 2, z + s - t, OAK)
        b.box(x + s / 2 - t, y - s / 2, z + t, x + s / 2, y + s / 2, z + s - t, OAK)
        b.box(x - s / 2 + t, y + s / 2 - t, z + t, x + s / 2 - t, y + s / 2, z + s - t, OAK)
    # leather-topped benches where the captures were taken
    for xa, xb in ((1.0, 5.6), (6.9, 11.5)):
        y = -7.6
        b.box(xa, y - 0.31, 0.37, xb, y + 0.31, 0.43, OAK)
        b.box(xa + 0.03, y - 0.28, 0.42, xb - 0.03, y + 0.28, 0.47, LEATHER, "gloss")
        for xl in (xa + 0.08, (xa + xb) / 2 - 0.03, xb - 0.14):
            b.box(xl, y - 0.26, 0, xl + 0.06, y + 0.26, 0.37, OAK)
        b.box(xa + 0.08, y - 0.25, 0.12, xb - 0.08, y + 0.25, 0.15, OAK)
    # presenter table + stool
    b.cyl((9.3, -1.5, 0), (9.3, -1.5, 0.02), 0.22, STEEL, "gloss")
    b.cyl((9.3, -1.5, 0.02), (9.3, -1.5, 1.02), 0.02, STEEL, "gloss", seg=12)
    b.cyl((9.3, -1.5, 1.02), (9.3, -1.5, 1.05), 0.25, WHITE)
    b.cyl((8.7, -1.7, 0), (8.7, -1.7, 0.02), 0.2, STEEL, "gloss")
    b.cyl((8.7, -1.7, 0.02), (8.7, -1.7, 0.72), 0.02, STEEL, "gloss", seg=12)
    b.cyl((8.7, -1.7, 0.72), (8.7, -1.7, 0.77), 0.18, OAK)


def main(obj=None, backup: bool = True) -> dict:
    if backup and obj is None:
        ba.backup_brushmesh()
    b = ba.MeshBuilder()
    build(b)
    return b.write(FRAME, obj=obj)
