You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: keyboard_brush (scene class free; later engine plan: same).

Object frame (metres): origin [-0.198, -0.075, 0.0] in the desk frame, rotated 0.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: dense cloud footprint 88 x 60 mm (includes about 5 mm of edge spread per side), top at 29 mm above the frame origin.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "ellipsoid",
  "name": "rounded_head_backing",
  "size": [
   0.0398,
   0.0045,
   0.012
  ],
  "rgba": [
   0.82,
   0.82,
   0.86,
   1
  ],
  "pos": [
   0.0,
   0.0065,
   0.017
  ]
 },
 {
  "type": "ellipsoid",
  "name": "handle_mount",
  "size": [
   0.0115,
   0.0048,
   0.0105
  ],
  "rgba": [
   0.84,
   0.84,
   0.88,
   1
  ],
  "pos": [
   0.0,
   0.0125,
   0.014
  ]
 },
 {
  "type": "cylinder",
  "name": "handle_collar",
  "size": [
   0.0068
  ],
  "rgba": [
   0.82,
   0.82,
   0.86,
   1
  ],
  "fromto": [
   0.0,
   0.016,
   0.01,
   0.0,
   0.0205,
   0.01
  ]
 },
 {
  "type": "capsule",
  "name": "handle",
  "size": [
   0.0058
  ],
  "rgba": [
   0.84,
   0.84,
   0.88,
   1
  ],
  "fromto": [
   0.0,
   0.02,
   0.009,
   0.0,
   0.1085,
   0.009
  ]
 },
 {
  "type": "ellipsoid",
  "name": "lower_bristle_bundle_1",
  "size": [
   0.0078,
   0.0165,
   0.0048
  ],
  "rgba": [
   0.87,
   0.87,
   0.83,
   1
  ],
  "pos": [
   -0.0305,
   -0.0115,
   0.0048
  ]
 },
 {
  "type": "ellipsoid",
  "name": "lower_bristle_bundle_2",
  "size": [
   0.0078,
   0.017,
   0.0048
  ],
  "rgba": [
   0.9,
   0.9,
   0.86,
   1
  ],
  "pos": [
   -0.01525,
   -0.012,
   0.0048
  ]
 },
 {
  "type": "ellipsoid",
  "name": "lower_bristle_bundle_3",
  "size": [
   0.0078,
   0.017,
   0.0048
  ],
  "rgba": [
   0.88,
   0.88,
   0.84,
   1
  ],
  "pos": [
   0.0,
   -0.012,
   0.0048
  ]
 },
 {
  "type": "ellipsoid",
  "name": "lower_bristle_bundle_4",
  "size": [
   0.0078,
   0.017,
   0.0048
  ],
  "rgba": [
   0.9,
   0.9,
   0.86,
   1
  ],
  "pos": [
   0.01525,
   -0.012,
   0.0048
  ]
 },
 {
  "type": "ellipsoid",
  "name": "lower_bristle_bundle_5",
  "size": [
   0.0078,
   0.0165,
   0.0048
  ],
  "rgba": [
   0.87,
   0.87,
   0.83,
   1
  ],
  "pos": [
   0.0305,
   -0.0115,
   0.0048
  ]
 },
 {
  "type": "ellipsoid",
  "name": "upper_bristle_bundle_1",
  "size": [
   0.0078,
   0.0165,
   0.0048
  ],
  "rgba": [
   0.9,
   0.9,
   0.86,
   1
  ],
  "pos": [
   -0.0305,
   -0.0115,
   0.0152
  ]
 },
 {
  "type": "ellipsoid",
  "name": "upper_bristle_bundle_2",
  "size": [
   0.0078,
   0.017,
   0.0048
  ],
  "rgba": [
   0.92,
   0.92,
   0.88,
   1
  ],
  "pos": [
   -0.01525,
   -0.012,
   0.0152
  ]
 },
 {
  "type": "ellipsoid",
  "name": "upper_bristle_bundle_3",
  "size": [
   0.0078,
   0.017,
   0.0048
  ],
  "rgba": [
   0.9,
   0.9,
   0.86,
   1
  ],
  "pos": [
   0.0,
   -0.012,
   0.0152
  ]
 },
 {
  "type": "ellipsoid",
  "name": "upper_bristle_bundle_4",
  "size": [
   0.0078,
   0.017,
   0.0048
  ],
  "rgba": [
   0.92,
   0.92,
   0.88,
   1
  ],
  "pos": [
   0.01525,
   -0.012,
   0.0152
  ]
 },
 {
  "type": "ellipsoid",
  "name": "upper_bristle_bundle_5",
  "size": [
   0.0078,
   0.0165,
   0.0048
  ],
  "rgba": [
   0.9,
   0.9,
   0.86,
   1
  ],
  "pos": [
   0.0305,
   -0.0115,
   0.0152
  ]
 }
]

Images attached:
- view_1.jpg (B/00326.jpg): camera at azimuth -169.5 deg, elevation 29.1 deg, 0.202 m away; 0.225 mm per crop pixel
- view_2.jpg (B/00167.jpg): camera at azimuth 6.7 deg, elevation 58.9 deg, 0.226 m away; 0.251 mm per crop pixel
- view_3.jpg (B/00352.jpg): camera at azimuth -164.9 deg, elevation 61.3 deg, 0.245 m away; 0.272 mm per crop pixel
- view_4.jpg (B/00090.jpg): camera at azimuth -85.2 deg, elevation 78.4 deg, 0.253 m away; 0.282 mm per crop pixel
- view_5.jpg (B/00535.jpg): camera at azimuth 161.3 deg, elevation 35.2 deg, 0.316 m away; 0.351 mm per crop pixel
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
