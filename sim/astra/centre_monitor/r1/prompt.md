You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: centre_monitor (scene class static; later engine plan: same; screen is a texture).

Note: Rework only the stand base on the riser glass: raised rear support, sloped sides, recessed front, and the neck. Keep the landscape panel exactly where it is (black screen, few dense points).

Object frame (metres): origin [0.0, 0.48471, 0.098] in the desk frame, rotated 0.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: dense cloud footprint 622 x 94 mm (includes about 5 mm of edge spread per side), top at 429 mm above the frame origin.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "box",
  "size": [
   0.11,
   0.085,
   0.006
  ],
  "pos": [
   0.0,
   -0.00971,
   0.006
  ],
  "euler_deg": [
   0,
   0,
   -8.1
  ],
  "name": "foot"
 },
 {
  "type": "box",
  "size": [
   0.03,
   0.015,
   0.13
  ],
  "pos": [
   0.0,
   0.09029,
   0.142
  ],
  "euler_deg": [
   0,
   0,
   -8.1
  ],
  "name": "neck"
 },
 {
  "type": "box",
  "size": [
   0.3075,
   0.0175,
   0.182
  ],
  "pos": [
   0.0,
   0.04829,
   0.287
  ],
  "euler_deg": [
   0,
   0,
   -8.1
  ],
  "name": "panel",
  "rgba": [
   0.15,
   0.16,
   0.19,
   1
  ]
 }
]

Images attached:
- view_1.jpg (A/02944.jpg): camera at azimuth -91.8 deg, elevation 31.8 deg, 1.074 m away; 1.221 mm per crop pixel
- view_2.jpg (A/00786.jpg): camera at azimuth -111.6 deg, elevation 26.7 deg, 1.108 m away; 1.26 mm per crop pixel
- view_3.jpg (A/01836.jpg): camera at azimuth -137.8 deg, elevation 38.0 deg, 1.367 m away; 1.554 mm per crop pixel
- view_4.jpg (A/01208.jpg): camera at azimuth -76.9 deg, elevation 42.1 deg, 1.272 m away; 1.447 mm per crop pixel
- view_5.jpg (A/02032.jpg): camera at azimuth -76.1 deg, elevation 27.1 deg, 1.386 m away; 1.576 mm per crop pixel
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
