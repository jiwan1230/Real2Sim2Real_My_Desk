You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: laptop_stand (scene class static; later engine plan: same (approx shape, folding stand)).

Object frame (metres): origin [-0.43164, 0.39652, 0.0] in the desk frame, rotated 0.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: no separate measurement; use the top view.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "box",
  "name": "base_centre",
  "size": [
   0.06952,
   0.0704,
   0.012
  ],
  "rgba": [
   0.65,
   0.68,
   0.69,
   1
  ],
  "pos": [
   0.0,
   -0.003,
   -0.008
  ],
  "euler_deg": [
   0,
   0,
   20.59
  ]
 },
 {
  "type": "box",
  "name": "base_cross",
  "size": [
   0.0792,
   0.06072,
   0.012
  ],
  "rgba": [
   0.65,
   0.68,
   0.69,
   1
  ],
  "pos": [
   0.0,
   -0.003,
   -0.008
  ],
  "euler_deg": [
   0,
   0,
   20.59
  ]
 },
 {
  "type": "cylinder",
  "name": "base_corner_rear_right",
  "size": [
   0.00968,
   0.012
  ],
  "rgba": [
   0.65,
   0.68,
   0.69,
   1
  ],
  "pos": [
   0.04372,
   0.07829,
   -0.008
  ]
 },
 {
  "type": "cylinder",
  "name": "base_corner_front_right",
  "size": [
   0.00968,
   0.012
  ],
  "rgba": [
   0.65,
   0.68,
   0.69,
   1
  ],
  "pos": [
   0.08643,
   -0.03539,
   -0.008
  ]
 },
 {
  "type": "cylinder",
  "name": "base_corner_rear_left",
  "size": [
   0.00968,
   0.012
  ],
  "rgba": [
   0.65,
   0.68,
   0.69,
   1
  ],
  "pos": [
   -0.08643,
   0.02939,
   -0.008
  ]
 },
 {
  "type": "cylinder",
  "name": "base_corner_front_left",
  "size": [
   0.00968,
   0.012
  ],
  "rgba": [
   0.65,
   0.68,
   0.69,
   1
  ],
  "pos": [
   -0.04372,
   -0.08429,
   -0.008
  ]
 },
 {
  "type": "cylinder",
  "name": "lower_hinge",
  "size": [
   0.012
  ],
  "rgba": [
   0.58,
   0.61,
   0.62,
   1
  ],
  "fromto": [
   -0.02672,
   0.00908,
   0.017,
   0.01445,
   0.02455,
   0.017
  ]
 },
 {
  "type": "box",
  "name": "folding_support_arm",
  "size": [
   0.016,
   0.0045,
   0.084
  ],
  "rgba": [
   0.64,
   0.67,
   0.68,
   1
  ],
  "pos": [
   -0.00203,
   0.00587,
   0.1002
  ],
  "euler_deg": [
   8,
   0,
   20.59
  ]
 },
 {
  "type": "box",
  "name": "lower_hinge_left_bracket",
  "size": [
   0.002,
   0.013,
   0.012
  ],
  "rgba": [
   0.69,
   0.71,
   0.72,
   1
  ],
  "pos": [
   -0.02391,
   0.01014,
   0.016
  ],
  "euler_deg": [
   0,
   0,
   20.59
  ]
 },
 {
  "type": "box",
  "name": "lower_hinge_right_bracket",
  "size": [
   0.002,
   0.013,
   0.012
  ],
  "rgba": [
   0.69,
   0.71,
   0.72,
   1
  ],
  "pos": [
   0.01164,
   0.02349,
   0.016
  ],
  "euler_deg": [
   0,
   0,
   20.59
  ]
 },
 {
  "type": "cylinder",
  "name": "upper_hinge",
  "size": [
   0.006
  ],
  "rgba": [
   0.61,
   0.64,
   0.65,
   1
  ],
  "fromto": [
   -0.01665,
   -0.01212,
   0.1812,
   0.0208,
   0.00195,
   0.1812
  ]
 }
]

Images attached:
- view_1.jpg (B/01027.jpg): camera at azimuth -102.6 deg, elevation 38.8 deg, 0.442 m away; 0.492 mm per crop pixel
- view_2.jpg (B/01268.jpg): camera at azimuth -47.9 deg, elevation 28.6 deg, 0.534 m away; 0.571 mm per crop pixel
- view_3.jpg (A/00754.jpg): camera at azimuth -89.4 deg, elevation 30.9 deg, 0.95 m away; 0.598 mm per crop pixel
- view_4.jpg (A/02660.jpg): camera at azimuth -60.6 deg, elevation 30.8 deg, 1.116 m away; 0.613 mm per crop pixel
- view_5.jpg (A/00860.jpg): camera at azimuth -73.1 deg, elevation 31.5 deg, 1.135 m away; 0.576 mm per crop pixel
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
