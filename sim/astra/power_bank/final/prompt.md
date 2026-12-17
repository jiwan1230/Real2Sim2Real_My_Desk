You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: power_bank (scene class free; later engine plan: its USB cable loop becomes a VBD rod).

Object frame (metres): origin [-0.298, -0.021, 0.0] in the desk frame, rotated 20.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: dense cloud footprint 109 x 75 mm (includes about 5 mm of edge spread per side), top at 33 mm above the frame origin.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "box",
  "name": "housing_core",
  "size": [
   0.041,
   0.009,
   0.016
  ],
  "rgba": [
   0.89,
   0.89,
   0.92,
   1
  ],
  "pos": [
   -0.006,
   -0.007,
   0.016
  ]
 },
 {
  "type": "cylinder",
  "name": "housing_front_round",
  "size": [
   0.016
  ],
  "rgba": [
   0.89,
   0.89,
   0.92,
   1
  ],
  "fromto": [
   -0.047,
   -0.016,
   0.016,
   0.035,
   -0.016,
   0.016
  ]
 },
 {
  "type": "cylinder",
  "name": "housing_back_round",
  "size": [
   0.016
  ],
  "rgba": [
   0.89,
   0.89,
   0.92,
   1
  ],
  "fromto": [
   -0.047,
   0.002,
   0.016,
   0.035,
   0.002,
   0.016
  ]
 },
 {
  "type": "ellipsoid",
  "name": "housing_left_end",
  "size": [
   0.003,
   0.025,
   0.016
  ],
  "rgba": [
   0.87,
   0.87,
   0.9,
   1
  ],
  "pos": [
   -0.047,
   -0.007,
   0.016
  ]
 },
 {
  "type": "ellipsoid",
  "name": "housing_cable_end",
  "size": [
   0.003,
   0.025,
   0.016
  ],
  "rgba": [
   0.87,
   0.87,
   0.9,
   1
  ],
  "pos": [
   0.035,
   -0.007,
   0.016
  ]
 },
 {
  "type": "ellipsoid",
  "name": "black_display",
  "size": [
   0.0085,
   0.0045,
   0.0008
  ],
  "rgba": [
   0.008,
   0.012,
   0.02,
   1
  ],
  "pos": [
   -0.009,
   0.01,
   0.0301
  ],
  "euler_deg": [
   -30,
   0,
   0
  ]
 },
 {
  "type": "ellipsoid",
  "name": "fold_out_plug_tab",
  "size": [
   0.007,
   0.01,
   0.0055
  ],
  "rgba": [
   0.92,
   0.93,
   0.92,
   1
  ],
  "pos": [
   -0.009,
   0.021,
   0.021
  ]
 },
 {
  "type": "capsule",
  "name": "cable_1",
  "size": [
   0.0015
  ],
  "rgba": [
   0.82,
   0.82,
   0.83,
   1
  ],
  "fromto": [
   0.036,
   0.012,
   0.0015,
   0.061,
   0.027,
   0.0015
  ]
 },
 {
  "type": "capsule",
  "name": "cable_2",
  "size": [
   0.0015
  ],
  "rgba": [
   0.82,
   0.82,
   0.83,
   1
  ],
  "fromto": [
   0.061,
   0.027,
   0.0015,
   0.083,
   0.035,
   0.0015
  ]
 },
 {
  "type": "capsule",
  "name": "cable_3",
  "size": [
   0.0015
  ],
  "rgba": [
   0.82,
   0.82,
   0.83,
   1
  ],
  "fromto": [
   0.083,
   0.035,
   0.0015,
   0.094,
   0.03,
   0.0015
  ]
 },
 {
  "type": "capsule",
  "name": "cable_4",
  "size": [
   0.0015
  ],
  "rgba": [
   0.82,
   0.82,
   0.83,
   1
  ],
  "fromto": [
   0.094,
   0.03,
   0.0015,
   0.09,
   0.019,
   0.0015
  ]
 },
 {
  "type": "capsule",
  "name": "cable_5",
  "size": [
   0.0015
  ],
  "rgba": [
   0.82,
   0.82,
   0.83,
   1
  ],
  "fromto": [
   0.09,
   0.019,
   0.0015,
   0.065,
   0.011,
   0.0015
  ]
 },
 {
  "type": "capsule",
  "name": "cable_6",
  "size": [
   0.0015
  ],
  "rgba": [
   0.82,
   0.82,
   0.83,
   1
  ],
  "fromto": [
   0.065,
   0.011,
   0.0015,
   0.036,
   0.005,
   0.0015
  ]
 },
 {
  "type": "capsule",
  "name": "cable_7_closure",
  "size": [
   0.0015
  ],
  "rgba": [
   0.82,
   0.82,
   0.83,
   1
  ],
  "fromto": [
   0.036,
   0.005,
   0.0015,
   0.036,
   0.012,
   0.0015
  ]
 }
]

Images attached:
- view_1.jpg (B/00239.jpg): camera at azimuth -48.4 deg, elevation 63.4 deg, 0.229 m away; 0.254 mm per crop pixel
- view_2.jpg (B/00471.jpg): camera at azimuth 141.3 deg, elevation 42.0 deg, 0.245 m away; 0.272 mm per crop pixel
- view_3.jpg (B/00183.jpg): camera at azimuth -28.0 deg, elevation 38.0 deg, 0.291 m away; 0.324 mm per crop pixel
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
