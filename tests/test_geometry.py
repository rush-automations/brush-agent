import math

import numpy as np
import pytest

from brush_agent import RoomFrame, dense_mask, min_area_rect_angle, ransac_lines, raster
from brush_agent.builder import srgb
from brush_agent.photos import pixel_ray, project, ray_at_height


def test_frame_roundtrip_and_handedness():
    f = RoomFrame((2.83, 8.12), -33.6, -0.96)
    pts = np.array([[0, 0, 0], [12.5, -10.5, 4.0], [3.0, -2.0, 1.0]])
    assert np.allclose(f.to_room(f.to_world(pts)), pts)
    m = f.matrix_np()
    assert np.isclose(np.linalg.det(m[:3, :3]), 1.0)  # right-handed, no mirror
    assert np.allclose(f.to_world(np.array([[0, 0, 0]]))[0], [2.83, 8.12, -0.96])


def test_from_wall_puts_viewer_at_negative_y_and_x_to_the_right():
    # wall along world Y at x = -4, viewer at the origin looking toward -X
    f = RoomFrame.from_wall((-4, -5), (-4, 5), viewer_xy=(0, 1), floor_z=-1.4)
    v = f.to_room(np.array([[0.0, 1.0, 0.0]]))[0]
    assert v[1] < 0 and abs(v[0]) < 1e-9  # viewer in front of the wall, at x = 0
    assert np.isclose(v[1], -4.0)
    # facing -X, the viewer's right is world +Y; room +X must point there
    right = f.to_room(np.array([[-4.0, 3.0, 0.0]]))[0]
    assert right[0] > 0 and abs(right[1]) < 1e-9
    # swapping endpoints must give the same frame orientation
    g = RoomFrame.from_wall((-4, 5), (-4, -5), viewer_xy=(0, 1), floor_z=-1.4)
    assert np.isclose(f.x_axis_deg % 360, g.x_axis_deg % 360)


def test_ransac_finds_two_walls():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 10, 800)
    wall_a = np.c_[t, np.zeros_like(t)] + rng.normal(0, 0.02, (800, 2))
    ang = math.radians(76)  # sheared corner, like real scans
    wall_b = np.c_[t * math.cos(ang), t * math.sin(ang)] + rng.normal(0, 0.02, (800, 2))
    noise = rng.uniform(-2, 12, (300, 2))
    lines = ransac_lines(np.vstack([wall_a, wall_b, noise]), n_lines=2, tol=0.08)
    angles = [l["angle_deg"] for l in lines]

    def near(a, target):
        return min(abs(a - target), 180 - abs(a - target)) < 1.5

    assert any(near(a, 0) for a in angles)
    assert any(near(a, 76) for a in angles)


def test_min_area_rect_recovers_rotation():
    rng = np.random.default_rng(1)
    p = rng.uniform([0, 0], [12, 6], (3000, 2))
    a = math.radians(30)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    deg, area = min_area_rect_angle(p @ r.T, step=0.5)
    assert min(abs(deg - 30), abs(deg - 120 + 90)) < 2
    assert 60 < area < 75


def test_dense_mask_drops_floaters():
    rng = np.random.default_rng(2)
    dense = rng.normal(0, 0.05, (500, 3))
    floaters = rng.uniform(5, 50, (50, 3))
    m = dense_mask(np.vstack([dense, floaters]), voxel=0.25, min_count=4)
    assert m[:500].mean() > 0.95 and m[500:].mean() < 0.1


def _camera(eye, forward, up):
    f = np.asarray(forward, float) / np.linalg.norm(forward)
    u = np.asarray(up, float)
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
    return m


def test_project_and_pixel_ray_are_inverse():
    m = _camera([0, 0, 1.5], [1, 0.2, 0.1], [0, 0, 1])
    pts = np.array([[5.0, 1.0, 2.0], [4.0, -0.5, 0.5]])
    x, y, ok = project(pts, m, 57.0, 1024, 768)
    assert ok.all()
    for i in range(2):
        o, d = pixel_ray(m, 57.0, 1024, 768, x[i], 768 - y[i])
        t = (pts[i] - o) @ d
        assert np.allclose(o + t * d, pts[i], atol=1e-6)


def test_portrait_capture_up_vector_is_respected():
    # phone held portrait: camera up is horizontal. A point above the optical axis must land
    # to the image's LEFT/RIGHT, not above it.
    m = _camera([0, 0, 1.5], [1, 0, 0], [0, 1, 0])
    x, y, ok = project(np.array([[5.0, 0.0, 3.0]]), m, 57.0, 1024, 768)
    assert ok[0] and abs(y[0] - 384) < 1e-6 and abs(x[0] - 512) > 50


def test_ray_at_height():
    p = ray_at_height(np.array([0, 0, 1.5]), np.array([1.0, 0, -0.5]) / math.sqrt(1.25), 0.0)
    assert np.allclose(p, [3, 0, 0])


def test_raster_top_row_is_max_v():
    img = raster(np.array([0.5]), np.array([9.9]), np.array([[1, 1, 1]]), (0, 1, 0, 10), res=0.1, grid=None)
    assert img[0].max() > 0 and img[-1].max() == 0


@pytest.mark.parametrize("v,lin", [(0, 0.0), (255, 1.0), (128, 0.2158605)])
def test_srgb(v, lin):
    assert np.isclose(srgb(v, v, v)[0], lin, atol=1e-6)
