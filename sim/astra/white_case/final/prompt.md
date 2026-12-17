You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: white_case (scene class free; later engine plan: identity unclear (glasses case?)).

Object frame (metres): origin [-0.812, 0.051, 0.0] in the desk frame, rotated -56.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: dense cloud footprint 168 x 70 mm (includes about 5 mm of edge spread per side), top at 35 mm above the frame origin.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "box",
  "name": "white_base_middle",
  "size": [
   0.069,
   0.033,
   0.004
  ],
  "rgba": [
   0.91,
   0.93,
   0.92,
   1
  ],
  "pos": [
   0.0,
   -0.004,
   0.004
  ]
 },
 {
  "type": "ellipsoid",
  "name": "white_base_positive_end",
  "size": [
   0.013,
   0.033,
   0.004
  ],
  "rgba": [
   0.91,
   0.93,
   0.92,
   1
  ],
  "pos": [
   0.069,
   -0.004,
   0.004
  ]
 },
 {
  "type": "ellipsoid",
  "name": "white_base_negative_end",
  "size": [
   0.013,
   0.033,
   0.004
  ],
  "rgba": [
   0.91,
   0.93,
   0.92,
   1
  ],
  "pos": [
   -0.069,
   -0.004,
   0.004
  ]
 },
 {
  "type": "box",
  "name": "clear_side_positive_y",
  "size": [
   0.07,
   0.001,
   0.0115
  ],
  "rgba": [
   0.84,
   0.9,
   0.92,
   0.23
  ],
  "pos": [
   0.0,
   0.033,
   0.0205
  ],
  "euler_deg": [
   0,
   4.5,
   0
  ]
 },
 {
  "type": "box",
  "name": "clear_side_negative_y",
  "size": [
   0.07,
   0.001,
   0.0115
  ],
  "rgba": [
   0.84,
   0.9,
   0.92,
   0.23
  ],
  "pos": [
   0.0,
   -0.041,
   0.0205
  ],
  "euler_deg": [
   0,
   4.5,
   0
  ]
 },
 {
  "type": "box",
  "name": "clear_positive_end",
  "size": [
   0.001,
   0.023,
   0.009
  ],
  "rgba": [
   0.86,
   0.91,
   0.93,
   0.28
  ],
  "pos": [
   0.083,
   -0.004,
   0.017
  ]
 },
 {
  "type": "box",
  "name": "clear_negative_end",
  "size": [
   0.001,
   0.023,
   0.0135
  ],
  "rgba": [
   0.84,
   0.9,
   0.92,
   0.28
  ],
  "pos": [
   -0.083,
   -0.004,
   0.0215
  ]
 },
 {
  "type": "box",
  "name": "clear_positive_corner_positive_y",
  "size": [
   0.0097,
   0.001,
   0.009
  ],
  "rgba": [
   0.85,
   0.91,
   0.93,
   0.25
  ],
  "pos": [
   0.0765,
   0.026,
   0.017
  ],
  "euler_deg": [
   0,
   0,
   -47
  ]
 },
 {
  "type": "box",
  "name": "clear_positive_corner_negative_y",
  "size": [
   0.0097,
   0.001,
   0.009
  ],
  "rgba": [
   0.85,
   0.91,
   0.93,
   0.25
  ],
  "pos": [
   0.0765,
   -0.034,
   0.017
  ],
  "euler_deg": [
   0,
   0,
   47
  ]
 },
 {
  "type": "box",
  "name": "clear_negative_corner_positive_y",
  "size": [
   0.0097,
   0.001,
   0.0135
  ],
  "rgba": [
   0.84,
   0.9,
   0.92,
   0.25
  ],
  "pos": [
   -0.0765,
   0.026,
   0.0215
  ],
  "euler_deg": [
   0,
   0,
   47
  ]
 },
 {
  "type": "box",
  "name": "clear_negative_corner_negative_y",
  "size": [
   0.0097,
   0.001,
   0.0135
  ],
  "rgba": [
   0.84,
   0.9,
   0.92,
   0.25
  ],
  "pos": [
   -0.0765,
   -0.034,
   0.0215
  ],
  "euler_deg": [
   0,
   0,
   -47
  ]
 },
 {
  "type": "box",
  "name": "clear_lid_middle",
  "size": [
   0.069,
   0.0365,
   0.0008
  ],
  "rgba": [
   0.88,
   0.94,
   0.95,
   0.13
  ],
  "pos": [
   0.0,
   -0.004,
   0.0295
  ],
  "euler_deg": [
   0,
   3.6,
   0
  ]
 },
 {
  "type": "ellipsoid",
  "name": "clear_lid_positive_end",
  "size": [
   0.014,
   0.0365,
   0.001
  ],
  "rgba": [
   0.88,
   0.94,
   0.95,
   0.13
  ],
  "pos": [
   0.069,
   -0.004,
   0.0252
  ],
  "euler_deg": [
   0,
   3.6,
   0
  ]
 },
 {
  "type": "ellipsoid",
  "name": "clear_lid_negative_end",
  "size": [
   0.014,
   0.0365,
   0.001
  ],
  "rgba": [
   0.88,
   0.94,
   0.95,
   0.13
  ],
  "pos": [
   -0.069,
   -0.004,
   0.0338
  ],
  "euler_deg": [
   0,
   3.6,
   0
  ]
 }
]

Images attached:
- view_1.jpg (A/02768.jpg): camera at azimuth 19.8 deg, elevation 33.3 deg, 1.092 m away; 0.455 mm per crop pixel
- view_2.jpg (A/00001.jpg): camera at azimuth -17.2 deg, elevation 39.8 deg, 1.367 m away; 0.518 mm per crop pixel
- view_3.jpg (A/01573.jpg): camera at azimuth 1.7 deg, elevation 40.7 deg, 1.633 m away; 0.529 mm per crop pixel
- topdown.jpg: the dense point cloud seen from straight above in the object frame (0.5 mm per pixel,
  1 cm grid, the brighter lines are x = 0 and y = 0), left colour, right height. Red outline: the current
  model's footprint. Dense points spread about 5 mm past real edges and are missing on black or shiny
  surfaces.
In each view image the left half is the photo, the right half is the same crop with the current model's
silhouette in red and its part boundaries in yellow, rendered from the photo's calibrated camera pose.

Task: return a primitive composition that matches the real object in every view as closely as you can
(silhouette within about 2 mm), for both appearance and grasping.
- Parts: box, cylinder, capsule, sphere, ellipsoid; at most 14. MuJoCo sizes: box half extents [hx, hy, hz];
  cylinder and capsule [radius, half_length] along the part's local z; sphere [r]; ellipsoid radii [rx, ry, rz].
- pos is the part centre in the object frame; euler_deg rotates the part about its own x, then y, then z
  (intrinsic, degrees). For a capsule or cylinder between two points you may instead give fromto
  [x1, y1, z1, x2, y2, z2] with size [radius]; otherwise use fromto [].
- The lowest point must sit at z = 0 (within 1 mm) and parts must not leave the measured footprint by more
  than a few millimetres.
- rgba per part from the photo (0-1 floats).
- identity: what the object actually is (brand or model if you can tell).
- notes: one or two sentences on what you changed and anything uncertain.
