You are reviewing a real-to-sim MuJoCo scene of an office desk against photos of the real desk.
The scene will be used for a virtual PiPER robot arm to pick and place the objects, so what matters is
each object's outer shape and size (for grasping and contact), its pose on the desk, and its colour.

Images: each has the photo on the left and the same crop rendered from the photo's calibrated camera on
the right (the robot arm is hidden in the render). Every object in the render is labelled with its scene
name; use those names. Renders have no texture except the ChArUco board, so judge shape, size, pose and
colour, not texture.
- region_left_1.jpg: left region, frame A/02738.jpg
- region_centre_1.jpg: centre region, frame B/04331.jpg
- region_centre_2.jpg: centre region, frame A/01866.jpg
- region_right_1.jpg: right region, frame A/02482.jpg
- region_right_2.jpg: right region, frame A/01779.jpg
- region_front_1.jpg: front region, frame A/02160.jpg
- region_front_2.jpg: front region, frame A/00001.jpg
- region_partition_1.jpg: partition region, frame A/02492.jpg
- region_partition_2.jpg: partition region, frame A/01874.jpg

Scene objects (name, class, current model):
- desk_top (static): 2 box
- right_partition (static): 2 box
- back_partition (static): 2 box
- window_sill (static): 1 box
- floor (static): 1 plane
- monitor_riser (static): 9 box; astra gpt-6-astra round 1
- centre_monitor (static): 8 box; astra gpt-6-astra round 1
- dell_monitor (static): 4 box, 4 cylinder; astra gpt-6-astra round 1
- laptop_stand (static): 5 box, 6 cylinder; astra gpt-6-astra round 1
- laptop (static): 3 box
- mini_pc (static): 1 box
- power_brick (static): 2 box
- mouse_pad (static): 2 mesh
- charuco_paper (deformable): 2 box
- lens_cloth (deformable): 1 mesh, 1 box, 3 ellipsoid
- note_riser_left (deformable): 4 box, 1 mesh
- note_riser_right (deformable): 4 box, 1 mesh
- note_dell (deformable): 1 box
- headphones (hanging): 5 ellipsoid, 2 box, 17 capsule; astra gpt-6-astra round 5
- hook_shelf (static): 14 box, 6 cylinder
- carabiner (free): 24 capsule
- key_ring (free): 14 capsule
- airpods_case (free): 1 mesh, 10 capsule
- keyboard (free): 88 mesh, 5 box
- wrist_rest (free): 1 mesh
- mouse (free): 2 mesh, 2 cylinder
- notebook (free): 8 box, 23 cylinder
- tumbler (free): 1 cylinder, 72 box
- pen_green (free): 1 capsule, 1 cylinder, 1 box, 1 mesh
- pen_gray (free): 2 capsule, 1 cylinder, 1 box, 1 mesh
- pen_blue (free): 2 capsule, 1 cylinder, 1 box
- car_key (free): 4 box, 3 ellipsoid, 1 cylinder; astra gpt-6-astra round 2
- power_bank (free): 1 box, 2 cylinder, 4 ellipsoid, 7 capsule; astra gpt-6-astra round 3
- keyboard_brush (free): 2 ellipsoid, 1 cylinder, 1 capsule, 33 box; astra gpt-6-astra round 3
- blue_stick (free): 2 cylinder, 1 ellipsoid
- candy_yellow (free): 1 ellipsoid, 3 box
- candy_red (free): 1 ellipsoid, 3 box
- candy_pink (free): 1 ellipsoid, 3 box
- white_case (free): 10 box, 4 ellipsoid; astra gpt-6-astra round 3
- piper_pedestal (static): 1 box

Classes: free = rigid body that falls and can be picked; static = fixed; hinge = laptop lid; hanging =
fixed, hung on the partition; deformable = fixed sheet for now; visual = no contact.

Task: list the discrepancies between photo and render that matter most, worst first (at most 20).
- object: scene name; kind: shape, size, position, orientation, colour, resting (floating, sunk or
  leaning wrongly) or missing_part; severity 1-5 (5 = clearly wrong for grasping or contact).
- images: the file names where it shows; problem: what differs, in mm or degrees when you can estimate it
  (use known object sizes, the 35 mm ChArUco squares and the 19 mm keyboard key pitch as scale).
- fix: a concrete change (dimension, offset, rotation, a part to add).
- missing: real objects in the photos that the scene does not have at all.
- summary: two sentences on the scene's overall state.
Do not report the robot arm, the textures, the monitor screens' content or the window view.
