You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: headphones (scene class hanging; later engine plan: free rigid body (cups + band) leaning on the partition; headband slider and cup swivel as joints).

Object frame (metres): origin [0.63389, 0.085, 0.0009] in the desk frame, rotated 0.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: dense cloud footprint 180 x 51 mm (includes about 5 mm of edge spread per side), top at 187 mm above the frame origin.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "ellipsoid",
  "name": "case_left_lobe",
  "size": [
   0.019,
   0.042,
   0.045
  ],
  "rgba": [
   0.105,
   0.125,
   0.15,
   1
  ],
  "pos": [
   0.0,
   -0.043,
   0.04465
  ],
  "euler_deg": [
   0,
   8,
   0
  ]
 },
 {
  "type": "ellipsoid",
  "name": "case_right_lobe",
  "size": [
   0.019,
   0.042,
   0.045
  ],
  "rgba": [
   0.105,
   0.125,
   0.15,
   1
  ],
  "pos": [
   0.0,
   0.043,
   0.04465
  ],
  "euler_deg": [
   0,
   8,
   0
  ]
 },
 {
  "type": "box",
  "name": "case_broad_flap",
  "size": [
   0.004,
   0.064,
   0.021
  ],
  "rgba": [
   0.115,
   0.135,
   0.16,
   1
  ],
  "pos": [
   -0.012,
   0.0,
   0.074
  ],
  "euler_deg": [
   0,
   8,
   0
  ]
 },
 {
  "type": "ellipsoid",
  "name": "left_cup_visible_shoulder",
  "size": [
   0.012,
   0.022,
   0.014
  ],
  "rgba": [
   0.27,
   0.31,
   0.35,
   1
  ],
  "pos": [
   0.009,
   -0.06,
   0.08
  ],
  "euler_deg": [
   0,
   8,
   0
  ]
 },
 {
  "type": "ellipsoid",
  "name": "right_cup_visible_shoulder",
  "size": [
   0.012,
   0.022,
   0.014
  ],
  "rgba": [
   0.27,
   0.31,
   0.35,
   1
  ],
  "pos": [
   0.009,
   0.06,
   0.08
  ],
  "euler_deg": [
   0,
   8,
   0
  ]
 },
 {
  "type": "capsule",
  "name": "slider_left",
  "size": [
   0.0026
  ],
  "rgba": [
   0.57,
   0.6,
   0.62,
   1
  ],
  "fromto": [
   0.011,
   -0.073,
   0.088,
   0.012,
   -0.074,
   0.101
  ]
 },
 {
  "type": "capsule",
  "name": "slider_right",
  "size": [
   0.0026
  ],
  "rgba": [
   0.57,
   0.6,
   0.62,
   1
  ],
  "fromto": [
   0.011,
   0.073,
   0.088,
   0.012,
   0.074,
   0.101
  ]
 },
 {
  "type": "capsule",
  "name": "band_left_side",
  "size": [
   0.0055
  ],
  "rgba": [
   0.04,
   0.052,
   0.065,
   1
  ],
  "fromto": [
   0.012,
   -0.074,
   0.1,
   0.017,
   -0.066,
   0.147
  ]
 },
 {
  "type": "capsule",
  "name": "band_left_shoulder",
  "size": [
   0.0065
  ],
  "rgba": [
   0.04,
   0.05,
   0.062,
   1
  ],
  "fromto": [
   0.017,
   -0.066,
   0.147,
   0.019,
   -0.029,
   0.1795
  ]
 },
 {
  "type": "capsule",
  "name": "band_crown",
  "size": [
   0.0075
  ],
  "rgba": [
   0.04,
   0.05,
   0.062,
   1
  ],
  "fromto": [
   0.019,
   -0.029,
   0.1795,
   0.019,
   0.029,
   0.1795
  ]
 },
 {
  "type": "capsule",
  "name": "band_right_shoulder",
  "size": [
   0.0065
  ],
  "rgba": [
   0.04,
   0.05,
   0.062,
   1
  ],
  "fromto": [
   0.019,
   0.029,
   0.1795,
   0.017,
   0.066,
   0.147
  ]
 },
 {
  "type": "capsule",
  "name": "band_right_side",
  "size": [
   0.0055
  ],
  "rgba": [
   0.04,
   0.052,
   0.065,
   1
  ],
  "fromto": [
   0.017,
   0.066,
   0.147,
   0.012,
   0.074,
   0.1
  ]
 },
 {
  "type": "ellipsoid",
  "name": "canopy_left",
  "size": [
   0.012,
   0.037,
   0.003
  ],
  "rgba": [
   0.075,
   0.085,
   0.1,
   1
  ],
  "pos": [
   0.014,
   -0.029,
   0.167
  ],
  "euler_deg": [
   25,
   0,
   0
  ]
 },
 {
  "type": "ellipsoid",
  "name": "canopy_right",
  "size": [
   0.012,
   0.037,
   0.003
  ],
  "rgba": [
   0.075,
   0.085,
   0.1,
   1
  ],
  "pos": [
   0.014,
   0.029,
   0.167
  ],
  "euler_deg": [
   -25,
   0,
   0
  ]
 }
]

Images attached:
- view_1.jpg (B/03286.jpg): camera at azimuth -118.0 deg, elevation 40.9 deg, 0.334 m away; 0.371 mm per crop pixel
- view_2.jpg (B/03239.jpg): camera at azimuth -153.9 deg, elevation 55.7 deg, 0.39 m away; 0.433 mm per crop pixel
- view_3.jpg (B/03363.jpg): camera at azimuth -107.2 deg, elevation 27.3 deg, 0.358 m away; 0.399 mm per crop pixel
- view_4.jpg (B/03301.jpg): camera at azimuth -108.2 deg, elevation 30.1 deg, 0.379 m away; 0.422 mm per crop pixel
- view_5.jpg (A/02451.jpg): camera at azimuth -134.2 deg, elevation 36.8 deg, 0.921 m away; 0.733 mm per crop pixel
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
