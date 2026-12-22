"""Run-time perception that needs no simulator truth (works the same on real D435i images): SAM3 text-prompted
masks, depth back-projection, the key's coarse pose from the top camera and the desk plane around it.

SAM3 runs through transformers (Sam3Model, facebook/sam3 from the local HF cache). On the workstation:
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1.
"""
import numpy as np

KEY_PROMPT = "car key"


class Sam3:
    def __init__(self, device="cuda", name="facebook/sam3"):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch, self.device = torch, device
        self.model = Sam3Model.from_pretrained(name, torch_dtype=torch.bfloat16).to(device).eval()
        self.proc = Sam3Processor.from_pretrained(name)

    def __call__(self, rgb, text, threshold=0.3, mask_threshold=0.5):
        """Instances of `text` in an RGB uint8 image: list of (mask bool HxW, score, box xyxy), best first."""
        inputs = self.proc(images=rgb, text=text, return_tensors="pt").to(self.device)
        inputs = {k: (v.to(self.torch.bfloat16) if v.is_floating_point() else v) for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model(**inputs)
        res = self.proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=mask_threshold,
                                                           target_sizes=[rgb.shape[:2]])[0]
        inst = [(m.cpu().numpy().astype(bool), float(s), b.float().cpu().numpy())
                for m, s, b in zip(res["masks"], res["scores"], res["boxes"])]
        return sorted(inst, key=lambda x: -x[1])


def backproject(cam, depth, mask):
    """World points of the masked pixels with depth (cam = key_skill.camera: K, R, t)."""
    K, R, t = cam
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    return np.c_[(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z] @ R.T + t


def desk_plane(cam, depth, exclude, c0, r=(0.04, 0.10), iters=200, tol=0.002, rng=None):
    """Desk plane near c0 from depth alone: RANSAC over the pixels r[0]-r[1] m (horizontally) from c0, minus
    `exclude` (the key's mask, dilated). Returns (z of the plane under c0, normal, inlier share). Things lying
    on the desk are outliers above the plane; the plane is the largest support, which here is the desk."""
    rng = rng or np.random.default_rng(0)
    P = backproject(cam, depth, ~exclude)
    h = np.linalg.norm(P[:, :2] - c0[:2], axis=1)
    P = P[(h > r[0]) & (h < r[1])]
    if len(P) > 4000:
        P = P[rng.choice(len(P), 4000, replace=False)]
    best, n_best, d_best = 0, np.array([0, 0, 1.0]), None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.9:                                   # the desk is near level; skip walls and edges
            continue
        k = np.sum(np.abs((P - a) @ n) < tol)
        if k > best:
            best, n_best, d_best = k, n * np.sign(n[2]), a
    inl = np.abs((P - d_best) @ n_best) < tol                  # refine on the inliers
    Q = P[inl]
    q0 = Q.mean(0)
    n = np.linalg.svd(Q - q0)[2][2]
    n *= np.sign(n[2])
    z = q0[2] - (n[0] * (c0[0] - q0[0]) + n[1] * (c0[1] - q0[1])) / n[2]
    return float(z), n, float(inl.mean())


def key_from_top(sam, rgb, depth, cam, region=None, text=KEY_PROMPT, threshold=0.3):
    """Coarse key from the top camera: the best SAM3 instance (inside `region`, a function world xy -> bool,
    if given) -> its depth points -> centroid, the housing's long axis (PCA of the top points) and the mask.
    Returns None when nothing is found."""
    for mask, score, box in sam(rgb, text, threshold):
        P = backproject(cam, depth, mask)
        if len(P) < 30:
            continue
        c = np.median(P, 0)
        if region is not None and not region(c[:2]):
            continue
        Q = P[:, :2] - c[:2]
        w, V = np.linalg.eigh(Q.T @ Q / len(Q))
        axis = V[:, 1]
        return dict(c=c, axis=np.r_[axis, 0], yaw=float(np.arctan2(axis[1], axis[0])), mask=mask, score=score,
                    box=box, n=len(P), top=float(np.percentile(P[:, 2], 95)))
    return None


def serve_sam3(address, authkey, ready):
    """One SAM3 model for several processes: a local-socket server (multiprocessing.connection), one thread per
    client, model calls one at a time. Target of a multiprocessing.Process; sets `ready` once listening."""
    import threading
    import multiprocessing as mp
    from multiprocessing.connection import Listener
    sam, lock = Sam3(), threading.Lock()

    def handle(conn):
        while True:
            try:
                rgb, text, th = conn.recv()
            except (EOFError, OSError):
                return
            with lock:
                res = sam(rgb, text, th)
            try:
                conn.send([(np.packbits(mk), mk.shape, s, b) for mk, s, b in res])
            except OSError:
                return
    with Listener(address, authkey=authkey) as lis:
        ready.set()
        while True:
            try:                                                 # 12-22: a bare connect to the port (a port check) ended
                conn = lis.accept()                              # the challenge with EOF and killed the server
            except (OSError, EOFError, mp.AuthenticationError):
                continue
            threading.Thread(target=handle, args=(conn,), daemon=True).start()


class Sam3Client:
    """Same call as Sam3, answered by serve_sam3."""

    def __init__(self, address, authkey):
        from multiprocessing.connection import Client
        self.conn = Client(address, authkey=authkey)

    def __call__(self, rgb, text, threshold=0.3):
        self.conn.send((rgb, text, threshold))
        return [(np.unpackbits(p)[:h * w].reshape(h, w).astype(bool), s, b) for p, (h, w), s, b in self.conn.recv()]


def geom_boxes(m, d, geoms):
    """World oriented boxes (centre, R, half sizes) of geoms' local bounding boxes (m.geom_aabb)."""
    out = []
    for g in geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        a = m.geom_aabb[g]
        out.append((d.geom_xpos[g] + R @ a[:3], R, a[3:]))
    return out


def points_near(P, boxes, clear):
    """Indices of points within `clear` of any box."""
    hit = np.zeros(len(P), bool)
    for c, R, h in boxes:
        sel = np.nonzero(np.linalg.norm(P - c, axis=1) < np.linalg.norm(h) + clear)[0]
        if len(sel):
            x = np.maximum(np.abs((P[sel] - c) @ R) - h, 0)
            hit[sel[np.linalg.norm(x, axis=1) < clear]] = True
    return np.nonzero(hit)[0]


class Occupancy:
    """Obstacles as seen by one depth camera: back-projected points (voxelised), minus the desk plane (anything
    within `above` of it), minus `exclude` (the target's mask) and minus the robot itself (points within
    `self_clear` of its links at the pose the image was taken, from its own model and joint angles: the usual
    self-filter). Only surfaces the camera sees; what hides under them is unknown."""

    def __init__(self, cam, depth, desk_z, exclude, robot_boxes=(), lo=(-0.25, -0.40, -0.02), hi=(0.75, 0.35, 0.6),
                 voxel=0.004, above=0.003, self_clear=0.015):
        P = backproject(cam, depth, ~exclude)
        P = P[(P > lo).all(1) & (P < hi).all(1) & (P[:, 2] > desk_z + above)]
        P = (np.unique(np.floor(P / voxel).astype(np.int64), axis=0) + 0.5) * voxel
        self.P = np.delete(P, points_near(P, robot_boxes, self_clear), 0)

    def near(self, boxes, clear):
        return points_near(self.P, boxes, clear)

    def without(self, centre, r):
        """A copy minus the points within r of centre (e.g. the perceived ring the fingers are meant to touch)."""
        o = object.__new__(Occupancy)
        o.P = self.P[np.linalg.norm(self.P - centre, axis=1) > r]
        return o
