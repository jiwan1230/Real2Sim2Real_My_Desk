You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: power_bank (scene class free; later engine plan: its USB cable loop becomes a VBD rod).

Note: This is a white pocket power bank with rounded corners and edges, a black oval display window on its top face, a small white fold-out plug tab sticking out of one long side, and a thin white cable (about 3 mm thick) whose two ends attach at one end of the body so that it forms a closed loop lying flat on the desk. Include the window, the plug tab and the whole loop; build the loop as a closed chain of thin capsules with fromto. The loop is part of the same rigid body for now (a cable later). Parts of the dense cloud around the box may belong to the loop or to the keyboard brush next to it.

Object frame (metres): origin [-0.298, -0.021, 0.0] in the desk frame, rotated 20.0 deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: dense cloud footprint 109 x 75 mm (includes about 5 mm of edge spread per side), top at 33 mm above the frame origin.

Current parts (MuJoCo conventions, object frame):
[
 {
  "type": "box",
  "size": [
   0.044,
   0.021,
   0.016
  ],
  "pos": [
   0.0,
   0.0,
   0.016
  ]
 }
]

Images attached:
- view_1.jpg (B/00352.jpg): camera at azimuth -120.0 deg, elevation 68.3 deg, 0.219 m away; 0.244 mm per crop pixel
- view_2.jpg (B/00239.jpg): camera at azimuth -48.4 deg, elevation 63.4 deg, 0.232 m away; 0.258 mm per crop pixel
- view_3.jpg (B/00471.jpg): camera at azimuth 141.3 deg, elevation 42.0 deg, 0.236 m away; 0.263 mm per crop pixel
- view_4.jpg (B/00428.jpg): camera at azimuth 176.6 deg, elevation 59.4 deg, 0.242 m away; 0.269 mm per crop pixel
- view_5.jpg (B/00183.jpg): camera at azimuth -28.0 deg, elevation 38.0 deg, 0.301 m away; 0.317 mm per crop pixel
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
