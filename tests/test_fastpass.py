import math

import numpy as np

from brush_agent.fastpass import FastPassConfig, analyze, classify, label_grid


def _synthetic_room(theta_deg=25.0, W=8.0, D=6.0, H=3.0, floor=-1.2, seed=0, walls=("y0", "y1", "x0", "x1")):
    rng = np.random.default_rng(seed)
    pts, cols = [], []

    def add(p, c):
        pts.append(p)
        cols.append(np.tile(c, (len(p), 1)))

    def grid(n, *ranges):
        return np.column_stack([rng.uniform(a, b, n) for a, b in ranges])

    add(grid(6000, (0, W), (0, D), (0, 0)), (0.6, 0.55, 0.5))  # floor
    add(grid(4000, (0, W), (0, D), (H, H)), (0.85, 0.85, 0.85))  # ceiling
    wall_c = (0.2, 0.25, 0.25)
    if "y0" in walls:
        add(grid(3000, (0, W), (0, 0), (0, H)), wall_c)
    if "y1" in walls:
        add(grid(3000, (0, W), (D, D), (0, H)), wall_c)
    if "x0" in walls:
        add(grid(2500, (0, 0), (0, D), (0, H)), wall_c)
    if "x1" in walls:
        add(grid(2500, (W, W), (0, D), (0, H)), wall_c)
    add(grid(400, (2.0, 3.2), (2.0, 2.8), (0.74, 0.76)), (0.3, 0.15, 0.08))  # table top
    add(grid(80, (2.55, 2.65), (2.35, 2.45), (0.0, 0.74)), (0.05, 0.05, 0.05))  # pedestal
    add(grid(300, (5.0, 6.5), (4.0, 4.4), (0.44, 0.46)), (0.7, 0.5, 0.3))  # bench
    a = rng.uniform(0, 2 * math.pi, 800)
    add(np.column_stack([6.5 + 0.25 * np.cos(a), 1.5 + 0.25 * np.sin(a), rng.uniform(0, H, 800)]), (0.1, 0.1, 0.1))  # column
    room = np.vstack(pts) + rng.normal(0, 0.015, (sum(len(p) for p in pts), 3))
    rgb = np.vstack(cols)
    floaters = rng.uniform(-20, 20, (200, 3))
    t = math.radians(theta_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    world = np.column_stack([room[:, :2] @ rot.T + [3.0, -2.0], room[:, 2] + floor])
    world = np.vstack([world, floaters])
    rgb = np.vstack([rgb, np.full((200, 3), 0.5)])
    cam = np.array([[*(np.array([W / 2, D / 2]) @ rot.T + [3.0, -2.0]), floor + 1.5]])
    return world, rgb, cam


def _angle_close(a, b, tol=2.0):
    d = (a - b + 45) % 90 - 45
    return abs(d) < tol


def test_analyze_recovers_room_and_furniture():
    xyz, rgb, cam = _synthetic_room()
    s = analyze(xyz, rgb, cam, FastPassConfig())
    assert _angle_close(s.frame["x_axis_deg"], 25.0)
    assert abs(s.frame["floor_z"] - (-1.2)) < 0.08
    assert abs(s.height - 3.0) < 0.15
    dims = sorted([s.extent[1] - s.extent[0], s.extent[3] - s.extent[2]])
    assert abs(dims[0] - 6.0) < 0.3 and abs(dims[1] - 8.0) < 0.3
    assert all(w["present"] for w in s.walls)
    kinds = sorted(o["kind"] for o in s.objects)
    assert "table" in kinds and "column" in kinds and "seat" in kinds
    table = next(o for o in s.objects if o["kind"] == "table")
    assert abs(table["height"] - 0.75) < 0.08


def test_missing_walls_are_not_built():
    xyz, rgb, cam = _synthetic_room(walls=("y1",))
    s = analyze(xyz, rgb, cam, FastPassConfig())
    assert sum(w["present"] for w in s.walls) == 1


def test_floor_falls_back_to_camera_height_when_points_are_wrong():
    xyz, rgb, cam = _synthetic_room()
    # a dense blob of junk far below the real floor (sparse junk is already dropped as floaters)
    rng = np.random.default_rng(5)
    junk = np.column_stack([rng.uniform(0, 1.5, 4000) + xyz[0, 0], rng.uniform(0, 1.5, 4000) + xyz[0, 1], np.full(4000, -6.0)])
    s = analyze(np.vstack([xyz, junk]), np.vstack([rgb, np.full((4000, 3), 0.5)]), cam, FastPassConfig())
    assert any("camera height" in n for n in s.notes)
    assert abs(s.frame["floor_z"] - (-1.2)) < 0.1


def test_label_grid_and_classify():
    occ = np.zeros((6, 6), bool)
    occ[0:2, 0:2] = True
    occ[4:6, 4:6] = True
    occ[2, 2] = True  # diagonal bridge joins the first blob only
    lab, n = label_grid(occ)
    assert n == 2 and lab[0, 0] == lab[2, 2] != lab[5, 5]
    assert classify(0.5, 0.5, 3.0) == "column"
    assert classify(1.2, 0.7, 0.75) == "table"
    assert classify(2.0, 0.4, 0.45) == "seat"
    assert classify(1.0, 0.6, 1.8) == "tall"
