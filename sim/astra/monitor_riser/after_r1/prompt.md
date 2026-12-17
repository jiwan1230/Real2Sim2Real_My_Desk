You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: monitor_riser (scene class static; later engine plan: same).

Object frame (metres): origin [0.0205, 0.4325, 0.0] in the desk frame, rotated -4.01 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: no separate measurement; use the top view.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "box",
  "name": "glass",
  "size": [
   0.2675,
   0.0825,
   0.0025
  ],
  "rgba": [
   0.78,
   0.9,
   0.89,
   0.65
  ],
  "pos": [
   0.0,
   0.0,
   0.0955
  ]
 },
 {
  "type": "box",
  "name": "left_end_rail",
  "size": [
   0.009,
   0.0825,
   0.01
  ],
  "rgba": [
   0.93,
   0.94,
   0.92,
   1
  ],
  "pos": [
   -0.2675,
   0.0,
   0.098
  ]
 },
 {
  "type": "box",
  "name": "right_end_rail",
  "size": [
   0.009,
   0.0825,
   0.01
  ],
  "rgba": [
   0.93,
   0.94,
   0.92,
   1
  ],
  "pos": [
   0.2675,
   -0.0,
   0.098
  ]
 },
 {
  "type": "box",
  "name": "left_bottom_bar",
  "size": [
   0.0075,
   0.08,
   0.014
  ],
  "rgba": [
   0.91,
   0.92,
   0.9,
   1
  ],
  "pos": [
   -0.266,
   -0.0,
   -0.006
  ]
 },
 {
  "type": "box",
  "name": "right_bottom_bar",
  "size": [
   0.0075,
   0.08,
   0.014
  ],
  "rgba": [
   0.91,
   0.92,
   0.9,
   1
  ],
  "pos": [
   0.266,
   0.0,
   -0.006
  ]
 },
 {
  "type": "box",
  "name": "left_front_post",
  "size": [
   0.0075,
   0.006,
   0.0425
  ],
  "rgba": [
   0.93,
   0.94,
   0.92,
   1
  ],
  "pos": [
   -0.266,
   -0.074,
   0.0505
  ]
 },
 {
  "type": "box",
  "name": "left_rear_post",
  "size": [
   0.0075,
   0.006,
   0.0425
  ],
  "rgba": [
   0.93,
   0.94,
   0.92,
   1
  ],
  "pos": [
   -0.266,
   0.074,
   0.0505
  ]
 },
 {
  "type": "box",
  "name": "right_front_post",
  "size": [
   0.0075,
   0.006,
   0.0425
  ],
  "rgba": [
   0.93,
   0.94,
   0.92,
   1
  ],
  "pos": [
   0.266,
   -0.074,
   0.0505
  ]
 },
 {
  "type": "box",
  "name": "right_rear_post",
  "size": [
   0.0075,
   0.006,
   0.0425
  ],
  "rgba": [
   0.93,
   0.94,
   0.92,
   1
  ],
  "pos": [
   0.266,
   0.074,
   0.0505
  ]
 }
]

Images attached:
- view_1.jpg (B/01304.jpg): camera at azimuth -92.9 deg, elevation 44.3 deg, 0.675 m away; 0.75 mm per crop pixel
- view_2.jpg (A/00930.jpg): camera at azimuth -71.5 deg, elevation 31.5 deg, 1.154 m away; 1.312 mm per crop pixel
- view_3.jpg (A/00754.jpg): camera at azimuth -112.5 deg, elevation 27.2 deg, 1.097 m away; 1.247 mm per crop pixel
- view_4.jpg (B/02220.jpg): camera at azimuth -53.8 deg, elevation 15.1 deg, 0.899 m away; 1.0 mm per crop pixel
- view_5.jpg (A/01849.jpg): camera at azimuth -139.9 deg, elevation 41.2 deg, 1.496 m away; 1.439 mm per crop pixel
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
