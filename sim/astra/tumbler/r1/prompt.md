You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: tumbler (scene class free; later engine plan: hollow mesh later (open top); solid cylinder for grasping now).

Object frame (metres): origin [0.369, -0.018, 0.0] in the desk frame, rotated 0.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: dense cloud footprint 103 x 100 mm (includes about 5 mm of edge spread per side), top at 164 mm above the frame origin.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "cylinder",
  "size": [
   0.0445,
   0.083
  ],
  "pos": [
   0.0,
   0.0,
   0.083
  ]
 }
]

Images attached:
- view_1.jpg (B/02116.jpg): camera at azimuth -173.4 deg, elevation 43.4 deg, 0.309 m away; 0.344 mm per crop pixel
- view_2.jpg (B/02155.jpg): camera at azimuth -119.7 deg, elevation 43.3 deg, 0.321 m away; 0.357 mm per crop pixel
- view_3.jpg (B/02220.jpg): camera at azimuth -67.9 deg, elevation 36.9 deg, 0.352 m away; 0.391 mm per crop pixel
- view_4.jpg (B/02016.jpg): camera at azimuth -125.4 deg, elevation 62.8 deg, 0.33 m away; 0.367 mm per crop pixel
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
