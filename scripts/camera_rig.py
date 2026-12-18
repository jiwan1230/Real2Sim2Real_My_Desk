"""RealSense D435i cameras for the desk scene, placed as on RoboShadow's PiPER station (github.com/CSCG-FIT/roboshadow,
docs/robot.md "Cameras"): one on PiPER's wrist and a fixed top camera, 1280 x 720.

Wrist: RoboShadow's left-arm wrist camera (serial 262722074859). flange_from_camera is its real mount, fitted to the
fingers the camera sees (sim_exam/tasks/common/real-replay-cameras.json): RGB optical frame (OpenCV: x right, y down,
z forward) into link6, metres. menagerie's link6 is RoboShadow's (z from the wrist to the fingertips, fingers closing
along y). The RGB lens sits 72 mm out on link6's -x side (up at the home pose), 32 mm along the axis, image right = -y,
pitched 18.5 deg toward the fingers; AgileX's camera_v3 model in piper_ros (77 mm, 31 mm, 19.9 deg) and kai0's
printed mount (74 mm, 20.6 deg) agree to a few mm. Intrinsics are that camera's (camera-calibration.json), no distortion.

Top: RoboShadow's top camera seen from its left arm's base: optical centre 0.8329 m over the tabletop, 0.0376 m ahead
of the base, image right = the arm's right, optical axis 18.25 deg off vertical toward the arm's forward axis (the
benchmark's levelled view). RoboShadow's sits midway between its two arms, 0.2847 m right of the left arm; there only
hooks 1-3 reach the image's right edge, so here it is 0.36 m right (TOP_SIDE): all six hooks in view (hook 6 ends at
x 1211 of 1280), the car key and the arm's base too. It hangs from a 30 mm column 0.088 m behind it; here the column
stands on the floor in front of the desk, drawn only (no collision).

Housing: menagerie's realsense_d435i meshes at the nominal D435 offsets (realsense2_description): the RGB lens 32.5 mm
from the body centre toward the camera's left, its optical centre 4.3 mm behind the front glass. The wrist bracket
(base plate under the camera, connector, clamp on the wrist) is a plain black stand-in like RoboShadow's (built from
photos there too), not AgileX's or the user's plate. Housing and bracket collide (welded to link6, so not with the arm
itself) and add no mass, as in RoboShadow. Near clip 6 mm, so a camera does not see its own housing.

One MuJoCo camera per D435i, the RGB stream; depth is rendered from the same camera (RealSense depth aligned to
colour, as RoboShadow uses it), so RGB, depth and segmentation share pixels. Depth is metres along the optical axis.

    MUJOCO_GL=egl python camera_rig.py [--out ../sim/render_v1/cameras_1218.jpg]
"""
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D435I = ROOT / "sim/third_party/mujoco_menagerie/realsense_d435i/d435i.xml"
RES = (1280, 720)
WRIST_K = (915.6442, 914.3245, 644.3761, 377.3967)   # fx, fy, cx, cy (px), RoboShadow left wrist D435i
TOP_K = (909.8035, 907.7196, 650.8605, 375.8107)     # RoboShadow top D435
FLANGE_FROM_CAMERA = np.array([
    [0.021415488428760072, 0.9480795226157688, 0.31731151200675545, -0.07210244319999996],
    [-0.9994152227030467, 0.02876344083722277, -0.01848991889173092, 0.005290449307000011],
    [-0.02665688437865261, -0.31672998479439746, 0.9481410903696577, 0.032386529139999995],
    [0.0, 0.0, 0.0, 1.0]])
TOP_H, TOP_FWD, TOP_SIDE, TOP_TILT = 0.8329, 0.0376, 0.36, np.radians(18.25)   # RoboShadow's side offset is 0.2847
COLUMN = (0.0884, 0.0185)                            # column behind and to the right of the top camera (m)
MESH_IN_RGB = np.array([0.0325, 0.0, 0.0043])        # menagerie d435i body origin (front glass, body centre) in the RGB optical frame
NEAR = 0.006                                         # near clip (m): past the front glass
BLACK = [0.08, 0.08, 0.09, 1]


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def add_box(body, name, centre, axes, half, collide=True):
    """A black box on `body`: axes = columns of its frame, half sizes along them."""
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, quat=quat(axes), size=half, rgba=BLACK,
                  group=2, mass=0, contype=int(collide), conaffinity=int(collide))


def d435i(body, name, pos, R, K):
    """A D435i on `body` whose RGB optical frame is at `pos` with OpenCV axes R (columns): menagerie's housing (its
    mesh-fitted collision capsule replaced by the 90 x 25 x 25 mm box) and the camera `name` with K at RES.
    Returns the housing's frame in `body` (origin on the front glass, x toward the RGB lens, y up, z forward)."""
    child = mujoco.MjSpec.from_file(str(D435I))
    for mesh in child.meshes:
        mesh.file = str(D435I.parent / "assets" / mesh.file)
    for g in child.body("d435i").geoms:
        g.mass = 0
        if g.type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            g.type, g.meshname, g.size, g.pos = mujoco.mjtGeom.mjGEOM_BOX, "", [0.045, 0.0125, 0.0125], [0, 0, -0.0125]
    Rh = R @ np.diag([-1.0, -1.0, 1.0])
    ph = pos + R @ MESH_IN_RGB
    body.add_frame(pos=ph, quat=quat(Rh)).attach_body(child.body("d435i"), f"{name}_", "")
    W, H = RES
    cam = body.add_camera(name=name, pos=pos, xyaxes=[*R[:, 0], *-R[:, 1]])   # MuJoCo camera: x right, y up, looks along -z
    cam.resolution = [W, H]
    cam.sensor_size = [W * 3e-6, H * 3e-6]                                     # only sets the units of the two below
    cam.focal_pixel = [K[0], K[1]]
    # MuJoCo's offset has the opposite sign to OpenCV's, and OpenCV puts pixel centres on integers (GL at + 0.5);
    # checked by projecting points at known camera coordinates (rendered = K projection to 0.1 px)
    cam.principal_pixel = [W / 2 - K[2] - 0.5, H / 2 - K[3] - 0.5]
    return ph, Rh


def arm_base(spec):
    """World pose of PiPER's base_link: position, forward (x) and right (-y) directions on the table."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    b = m.body("piper/base_link").id
    R = d.xmat[b].reshape(3, 3)
    fwd = np.r_[R[:2, 0], 0] / np.linalg.norm(R[:2, 0])
    return d.xpos[b].copy(), fwd, np.cross(fwd, [0, 0, 1.0])


def add_cameras(spec):
    """The wrist D435i on piper/link6 (camera "wrist") and the top D435i (camera "top"); returns the camera names."""
    base, fwd, right = arm_base(spec)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(spec.visual.global_.offwidth, RES[0]), max(spec.visual.global_.offheight, RES[1])

    link6 = spec.body("piper/link6")
    R, t = FLANGE_FROM_CAMERA[:3, :3], FLANGE_FROM_CAMERA[:3, 3]
    ph, Rh = d435i(link6, "wrist", t, R, WRIST_K)
    # bracket: a 3 mm base plate under the housing, a connector down to a clamp band on the wrist (link6 z 0-25 mm is
    # a 28.5 mm radius cylinder; the gripper housing starts at z 40)
    add_box(link6, "wrist_bracket_plate", ph + Rh @ [0, -0.014, -0.0125], Rh, [0.035, 0.0015, 0.0125])
    a = ph + Rh @ [0.0165, -0.0155, -0.0125]          # under the plate, on y = -10 mm
    b = np.array([-0.030, a[1], 0.015])
    u = (a - b) / np.linalg.norm(a - b)
    v = np.cross([0, 1.0, 0], u)
    add_box(link6, "wrist_bracket_connector", (a + b) / 2, np.c_[u, [0, 1.0, 0], v], [np.linalg.norm(a - b) / 2, 0.015, 0.003])
    link6.add_geom(name="wrist_bracket_clamp", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.015], size=[0.031, 0.007, 0],
                   rgba=BLACK, group=2, mass=0, contype=0, conaffinity=0)

    pos = base + TOP_FWD * fwd + TOP_SIDE * right + [0, 0, TOP_H - base[2]]
    view = np.sin(TOP_TILT) * fwd - np.cos(TOP_TILT) * np.array([0, 0, 1.0])
    R = np.c_[right, np.cross(view, right), view]
    top = spec.worldbody.add_body(name="top_cam")
    ph, Rh = d435i(top, "top", pos, R, TOP_K)
    col = pos[:2] - COLUMN[0] * fwd[:2] + COLUMN[1] * right[:2]
    floor = spec.body("floor").pos[2] if any(b.name == "floor" for b in spec.bodies) else 0.0
    zt = pos[2] + 0.03
    add_box(top, "top_column", [*col, (floor + zt) / 2], np.eye(3), [0.015, 0.015, (zt - floor) / 2], collide=False)
    back = ph + Rh @ [0.0325 - 0.0185, 0, -0.025]     # behind the housing, over the column's centre line
    arm = np.r_[col, zt - 0.015]
    u = (back - arm) / np.linalg.norm(back - arm)
    add_box(top, "top_arm", (back + arm) / 2, np.c_[u, np.cross([0, 0, 1.0], u), [0, 0, 1.0]] if abs(u[2]) < 0.9 else np.eye(3),
            [np.linalg.norm(back - arm) / 2, 0.012, 0.006], collide=False)
    return ["wrist", "top"]


def set_near(m):
    m.vis.map.znear = NEAR / m.stat.extent


def root_names(m):
    """Per body: the name of the object it belongs to (its root body under the world)."""
    names = []
    for b in range(m.nbody):
        r = b
        while m.body_parentid[r] != 0:
            r = m.body_parentid[r]
        names.append(m.body(r).name or "world")
    return names


class Views:
    """RGB, depth and segmentation from the model's cameras at RES (the segmentation model has MSAA off, which
    otherwise blends ids on edges). Segmentation names the root object, or "piper/fingers" for PiPER's fingers."""

    def __init__(self, spec):
        self.m = spec.compile()
        spec.visual.quality.offsamples = 0
        self.ms = spec.compile()
        set_near(self.m)
        set_near(self.ms)
        self.ds = mujoco.MjData(self.ms)
        self.rgb = mujoco.Renderer(self.m, RES[1], RES[0])
        self.dep = mujoco.Renderer(self.m, RES[1], RES[0])
        self.dep.enable_depth_rendering()
        self.seg = mujoco.Renderer(self.ms, RES[1], RES[0])
        self.seg.enable_segmentation_rendering()
        self.roots = root_names(self.ms)
        for b in range(self.ms.nbody):
            if self.ms.body(b).name in ("piper/link7", "piper/link8"):
                self.roots[b] = "piper/fingers"

    def render(self, d, cam):
        self.rgb.update_scene(d, camera=cam)
        rgb = self.rgb.render().copy()
        self.dep.update_scene(d, camera=cam)
        depth = self.dep.render().copy()
        self.ds.qpos[:], self.ds.mocap_pos[:], self.ds.mocap_quat[:] = d.qpos, d.mocap_pos, d.mocap_quat
        mujoco.mj_forward(self.ms, self.ds)
        self.seg.update_scene(self.ds, camera=cam)
        ids = self.seg.render()
        geom = np.where(ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), ids[..., 0], -1)
        obj = np.full(geom.shape, "", object)
        ok = geom >= 0
        obj[ok] = np.array(self.roots, object)[self.ms.geom_bodyid[geom[ok]]]
        return rgb, depth, obj

    def close(self):
        for r in (self.rgb, self.dep, self.seg):
            r.close()


def depth_image(depth, near, far):
    z = np.clip((depth - near) / (far - near), 0, 1)
    im = cv2.applyColorMap((255 * (1 - z)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    im[depth > 10] = 0
    return im


def seg_image(obj):
    names = sorted({n for n in np.unique(obj) if n})
    rng = np.random.default_rng(3)
    col = {n: rng.integers(40, 255, 3) for n in names}
    im = np.zeros((*obj.shape, 3), np.uint8)
    for n in names:
        im[obj == n] = col[n]
    return im, names


def label(im, text, size=(640, 360)):
    im = np.ascontiguousarray(cv2.resize(im, size, interpolation=cv2.INTER_AREA))
    for c, t in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(im, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, t + 1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=Path, default=ROOT / "sim/desk_v1.xml")
    ap.add_argument("--out", type=Path, default=ROOT / "sim/render_v1/cameras_1218.jpg")
    args = ap.parse_args()
    from piper_hang_demo import RING_R, Arm, frame, ring_frame   # IK and the tcp site come with the demo's model
    import piper_hang_demo

    spec = piper_hang_demo.make_spec(args.xml)
    add_cameras(spec)
    v = Views(spec)
    m, d = v.m, mujoco.MjData(v.m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    arm = Arm(m, d)
    base = d.xpos[m.body("piper/base_link").id]

    # poses: home; looking at the key from the robot's side, gripper 45 deg down and 15 cm off (top-down that
    # high is past joint 5); the demo's pre-grasp, 6 cm over the ring
    c, n = ring_frame(m, d)
    up = np.array([0, 0, 1.0]) - n[2] * n
    top = c + RING_R * up / np.linalg.norm(up)
    Rg = frame(np.array([0, 0, -1.0]), n)
    h = np.r_[top[:2] - base[:2], 0]                              # from the PiPER base toward the key
    h /= np.linalg.norm(h)
    a = np.sqrt(0.5) * (h - [0, 0, 1])
    q_home = d.qpos[:6].copy()
    poses = [("home", q_home),
             ("look at key, 45 deg", arm.reach(top - 0.15 * a, frame(a, np.cross([0, 0, 1], h)), q_home)),
             ("pre-grasp, 6 cm", arm.reach(top + [0, 0, 0.06], Rg, q_home))]

    rows, report = [], []
    for title, q in poses:
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        rgb, depth, obj = v.render(d, "wrist")
        sim, names = seg_image(obj)
        key = obj == "car_key"
        fing = np.nonzero(obj == "piper/fingers")
        rows.append([label(rgb, f"wrist RGB: {title}"), label(depth_image(depth, 0.05, 0.8), "wrist depth 0.05-0.8 m"),
                     label(sim, f"wrist segmentation: car_key {int(key.sum())} px")])
        report.append(f"{title}: car_key {int(key.sum())} px" + (f", centre ({np.nonzero(key)[1].mean():.0f}, {np.nonzero(key)[0].mean():.0f}),"
                      f" nearest depth {depth[key].min():.3f} m" if key.any() else "") +
                      (f"; fingers rows {fing[0].min()}-{fing[0].max()}, cols {fing[1].min()}-{fing[1].max()}" if fing[0].size else "; no fingers") +
                      f"; {len(names)} objects in view")
    d.qpos[:6] = q_home
    mujoco.mj_forward(m, d)
    rgb, depth, obj = v.render(d, "top")
    sim, names = seg_image(obj)
    rows.append([label(rgb, "top RGB (0.83 m, 18.25 deg)"), label(depth_image(depth, 0.3, 1.3), "top depth 0.3-1.3 m"),
                 label(sim, f"top segmentation: {len(names)} objects")])
    report.append(f"top: {len(names)} objects; car_key {int((obj == 'car_key').sum())} px, hook_shelf {int((obj == 'hook_shelf').sum())} px, "
                  f"key_ring {int((obj == 'key_ring').sum())} px; objects: {', '.join(names)}")

    # where the cameras sit: an outside view of the wrist and of the whole rig
    ext = mujoco.Renderer(m, RES[1], RES[0])
    outs = []
    for lookat, dist, az, el in ((d.xpos[m.body("piper/link6").id], 0.30, 200, -25), (base + [0.25, 0.15, 0.45], 1.6, 120, -25)):
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
        ext.update_scene(d, camera=cam)
        outs.append(ext.render().copy())
    d.qpos[:6] = poses[1][1]
    mujoco.mj_forward(m, d)
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = d.xpos[m.body("piper/link6").id], 0.40, 200, -15
    ext.update_scene(d, camera=cam)
    outs.append(ext.render().copy())
    rows.append([label(outs[0], "wrist D435i at home"), label(outs[1], "top D435i on its column"), label(outs[2], "looking at the key")])

    sheet = np.vstack([np.hstack(r) for r in rows])
    cv2.imwrite(str(args.out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    for i in range(m.ncam):
        if m.camera(i).name in ("wrist", "top"):
            print(f"camera {m.camera(i).name}: fovy {m.cam_fovy[i]:.1f} deg, resolution {m.cam_resolution[i]}, "
                  f"pos {np.round(d.cam_xpos[i], 4)}")
    print("\n".join(report))
    print(args.out)
    ext.close()
    v.close()


if __name__ == "__main__":
    main()
