# Case studies

Real numbers from the first two scans, so the next agent can sanity-check its own.

## 1. Retail forum / theatre — `examples/apple_forum.py`

* **Scan:** 76k verts, 156k faces, 1,770 connected components (1,569 under 20 verts), voxel
  stair-steps, vertex colours only. 10 portrait captures from one spot, all within 0.7 m.
* **Frame:** histogram orientation search said 0 deg (voxel bias); min-area-rect was flat between
  55 and 63 deg. RANSAC on the 0-2.4 m band found the screen wall at 146.4 deg (13 m, 2.6k
  inliers) and side walls at 49 deg / 70.6 deg — corners of 97 deg / 76 deg, i.e. a sheared scan. Squared to
  the screen wall: `RoomFrame((2.83, 8.12), -33.6, -0.96)`; room 12.5 x 10.5 x ~4 m.
* **Floor/ceiling:** floor −0.96 (2nd percentile per band, flat); camera 0.4 → eye height 1.36 m.
  Ceiling ~3.0 world (4.0 m room).
* **Photos said:** vertical oak slat walls, 8 m video wall, white stepped ceiling with coves and
  downlights, light stone tiles, slim oak benches, open cube seats, leather-topped benches.
* **Errors caught by looking through captures:** video wall first built 5.6 m wide; the photo
  through pf0002 showed its edge much nearer the left corner → measured ≈8 m. Ceiling coves
  were invisible because tiers stepped *down* toward the viewer; flipped so the lit faces point at
  the audience.
* **User correction:** first delivery was 141 separate objects + lights + camera. The user wanted
  BrushMesh modified instead → everything is now baked into BrushMesh (21.7k verts).

## 2. Department-store café + work area — `examples/macys_cafe.py`

* **Scan:** 32k verts; Z quantized at ~0.25 m; captured only up to ~4.4 m above the floor while
  the feature wall is ~5.6 m with a tall ceiling beyond. Bounds inflated to 24 x 40 x 19 m by floaters.
* **Frame:** RANSAC gave many parallel lines at 108.4 deg (staircase). Colour-filtered fits: dark
  points 104.2 deg at 3.45 m from the camera, bright (windows) 107.3 deg at 4.5 m. Used 104.2 deg.
* **Photo mosaic:** first projection at 3.45 m was mirrored and too small; flipping +X and moving
  the plane to 4.1 m put the floor line at z = 0 and made the elevation readable (25 px/m):
  windows at x ≈ −11, −8.2, −2, 0, 2, 6.3, 9.4; pin panels at −4.3 and 4.0; clock at (0, 2.9) r 0.75.
* **Scan heights:** soffit ~4.2-4.4 m over seating, ~5.4+ near the wall; furniture tops cluster
  at 0.45 / 0.7 / 0.95 / 1.2 (quantized). Column found as a dark vertical cluster at (4.2, −3.9).
* **Errors caught by looking through captures:** the marble block was first a 9 m planter across
  the centre; ray-casting the photo pixel of its end face from pf0009 put it at x ≈ −2.1, 1.55 m
  off the wall → rebuilt as a 2.5 m solid block with a black top. The two nearest walnut bar
  tables were ~1 m too far from the capture spot.
* **Result:** 24k verts in BrushMesh, three Col-driven materials, no extra objects.
