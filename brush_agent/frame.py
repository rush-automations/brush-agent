"""Room frame: a right-handed local coordinate system fitted to a scanned room.

Convention used by every recipe in this repo:

* room ``+X`` runs along a reference wall (usually the feature wall the captures face),
  pointing to the viewer's right when they face that wall;
* the reference wall sits at ``y = 0`` and the room interior is ``y < 0``;
* ``z = 0`` is the finished floor, ``+Z`` is up.

Build everything in room coordinates (meters), then convert once with :meth:`RoomFrame.matrix`.
Pure numpy; ``matrix()`` needs ``mathutils`` (inside Blender).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoomFrame:
    origin: tuple[float, float]  # world XY of room (0, 0)
    x_axis_deg: float  # world heading (degrees, CCW from world +X) of room +X
    floor_z: float  # world Z of the floor

    @property
    def ux(self) -> np.ndarray:
        a = math.radians(self.x_axis_deg)
        return np.array([math.cos(a), math.sin(a)])

    @property
    def uy(self) -> np.ndarray:
        a = math.radians(self.x_axis_deg)
        return np.array([-math.sin(a), math.cos(a)])

    def to_room(self, xyz: np.ndarray) -> np.ndarray:
        """World (N,3) -> room (N,3)."""
        xyz = np.asarray(xyz, dtype=float)
        d = xyz[..., :2] - np.asarray(self.origin)
        return np.stack([d @ self.ux, d @ self.uy, xyz[..., 2] - self.floor_z], axis=-1)

    def to_world(self, xyz: np.ndarray) -> np.ndarray:
        """Room (N,3) -> world (N,3)."""
        xyz = np.asarray(xyz, dtype=float)
        xy = np.asarray(self.origin) + xyz[..., :1] * self.ux + xyz[..., 1:2] * self.uy
        return np.concatenate([xy, xyz[..., 2:3] + self.floor_z], axis=-1)

    def matrix_np(self) -> np.ndarray:
        ux, uy = self.ux, self.uy
        return np.array(
            [
                [ux[0], uy[0], 0.0, self.origin[0]],
                [ux[1], uy[1], 0.0, self.origin[1]],
                [0.0, 0.0, 1.0, self.floor_z],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    def matrix(self):
        """Room -> world as a ``mathutils.Matrix`` (Blender only)."""
        from mathutils import Matrix

        return Matrix(self.matrix_np().tolist())

    @classmethod
    def from_wall(
        cls,
        p0: tuple[float, float],
        p1: tuple[float, float],
        viewer_xy: tuple[float, float],
        floor_z: float,
        origin: str = "viewer",
    ) -> "RoomFrame":
        """Frame from a fitted wall line (two world XY points) and where the photos were taken.

        The wall becomes ``y = 0``; the viewer ends up at ``y < 0`` with ``+X`` to their right.
        ``origin="viewer"`` puts room x = 0 at the viewer's foot point on the wall;
        ``origin="p0"`` keeps p0 (useful when p0 is a fitted corner).
        """
        p0a, p1a, v = (np.asarray(p, dtype=float) for p in (p0, p1, viewer_xy))
        d = p1a - p0a
        d /= np.linalg.norm(d)
        left = np.array([-d[1], d[0]])
        if (v - p0a) @ left > 0:  # viewer must be on the -Y side
            d = -d
            left = -left
        if origin == "viewer":
            o = p0a + d * ((v - p0a) @ d)
        elif origin == "p0":
            o = p0a
        else:
            raise ValueError("origin must be 'viewer' or 'p0'")
        return cls((float(o[0]), float(o[1])), math.degrees(math.atan2(d[1], d[0])), float(floor_z))
