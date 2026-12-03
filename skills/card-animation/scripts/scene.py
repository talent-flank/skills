"""A small deterministic 3D card renderer: perspective-projected slabs with textured faces,
lit brass edges and soft shadows, supersampled. Plus the choreography (timing constants).
"""
import math

import cv2
import numpy as np

import faces as F

W, H = F.W, F.H

# ---------------------------------------------------------------- timing constants (seconds)
FPS = 30
INTRO = 1.3        # stack alone on screen, turning
LIFT = 0.80        # stack -> hero
HOLD = 1.4         # hero held front-facing
TRAVEL = 0.90      # hero -> grid slot
OVERLAP = 0.45     # next card starts lifting this long after the previous starts travelling
SETTLE = 0.45      # landing settle after travel
PERIOD = LIFT + HOLD + OVERLAP
GRID_HOLD = 3.1    # complete grid held
RETURN = 1.4       # cards gather back into the stack for the loop

# ---------------------------------------------------------------- scene constants
CAM_D = 2800.0                       # camera distance from the z=0 plane, in frame px
THICK = 15.0                         # card thickness (frame px at scale 1)
LIGHT = np.array([-0.45, -0.75, 1.0]); LIGHT /= np.linalg.norm(LIGHT)
STACK_GAP = THICK + 5.0
STACK_POSE = dict(rx=56.0, ry=10.0, rz=-16.0)

# set by configure(n)
N = 6
LAST_LAND = TOTAL = 0.0
HERO = {}
STACK_ANCHOR, STACK_K = {}, {}
OUT = TEX_CORNERS_LOCAL = None


def configure(n):
    """Size everything for n cards (call after faces.configure(n))."""
    global N, LAST_LAND, TOTAL, HERO, STACK_ANCHOR, STACK_K, OUT, TEX_CORNERS_LOCAL
    N = n
    LAST_LAND = INTRO + (N - 1) * PERIOD + LIFT + HOLD + TRAVEL
    TOTAL = LAST_LAND + SETTLE + GRID_HOLD + RETURN
    grid_mid = (F.GRID_TOP + F.GRID_BOTTOM) / 2
    HERO = dict(x=W / 2, y=grid_mid + 12, z=560.0, k=1.47, rx=3.0, ry=-2.0, rz=0.0)
    # the stack retreats into the free lower-right space as rows fill
    x_right = F.slot_center(1)[0] - 8
    y_max = F.slot_center(N - 1)[1] - max(30, 0.12 * F.L.card_h)
    for m in range(N):
        if m < 2:
            STACK_ANCHOR[m] = (W / 2, grid_mid - 20 + 30 * m)
            STACK_K[m] = 1.0 - 0.08 * m
        else:
            rows = range((m + 1) // 2, F.L.rows)
            ys = [F.L.grid_top + F.L.card_h / 2 + r * (F.L.card_h + F.L.gutter_y) for r in rows] or [y_max]
            STACK_ANCHOR[m] = (x_right, min(y_max, sum(ys) / len(ys) + 40))
            STACK_K[m] = 0.74 if m == 2 else 0.7
    OUT = outline_local()
    TEX_CORNERS_LOCAL = np.array([[-F.L.card_w / 2, -F.L.card_h / 2], [F.L.card_w / 2, -F.L.card_h / 2],
                                  [F.L.card_w / 2, F.L.card_h / 2], [-F.L.card_w / 2, F.L.card_h / 2]])


def ease_io(u):  # cubic in-out
    u = min(max(u, 0.0), 1.0)
    return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def ease_o(u):
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3


def ease_back(u, s=0.9):
    u = min(max(u, 0.0), 1.0)
    c3 = s + 1
    return 1 + c3 * (u - 1) ** 3 + s * (u - 1) ** 2


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_pose(a, b, t, keys=("x", "y", "z", "k", "rx", "ry", "rz")):
    return {k: lerp(a[k], b[k], t) for k in keys}


def lift_start(i):
    return INTRO + i * PERIOD


def stack_anchor(t):
    """Stack centre, smoothly following how many cards have left it."""
    x, y = STACK_ANCHOR[0]
    k = STACK_K[0]
    if t >= TOTAL - RETURN:   # back to the opening pose for the loop
        return x, y, k
    for n in range(1, N):
        t0 = lift_start(n - 1) + 0.35
        u = ease_io((t - t0) / 1.1)
        x, y = lerp(x, STACK_ANCHOR[n][0], u), lerp(y, STACK_ANCHOR[n][1], u)
        k = lerp(k, STACK_K[n], u)
    return x, y, k


def stack_pose(i, t):
    """Pose of card i while it rests in the stack (rank 01 on top)."""
    ax, ay, sk = stack_anchor(t)
    ph = 2 * math.pi * t / TOTAL
    rz = STACK_POSE["rz"] + 7.0 * math.sin(ph)                    # slow turn, loops cleanly
    ry = STACK_POSE["ry"] + 6.0 * math.sin(ph * 2 + 0.6)
    rx = STACK_POSE["rx"] + 2.5 * math.sin(ph * 3)
    level = (N - 1 - i)
    jitter = 2.0 * math.sin(i * 2.3)
    p = dict(x=ax, y=ay, z=150.0, k=sk, rx=rx, ry=ry, rz=rz + jitter)
    # offset along the stack's own normal so cards sit on each other
    R = rot(p["rx"], p["ry"], p["rz"] - jitter)
    nrm = R @ np.array([0, 0, 1.0])
    off = nrm * level * STACK_GAP * p["k"]
    p["x"] += off[0]; p["y"] += off[1]; p["z"] += off[2]
    return p


def slot_pose(i):
    x, y = F.slot_center(i)
    return dict(x=x, y=y, z=0.0, k=1.0, rx=0.0, ry=0.0, rz=0.0)


def card_pose(i, t):
    """Returns (pose, receiver_z) for card i at time t."""
    L0 = lift_start(i)
    side = -1 if i % 2 == 0 else 1    # left column cards bank left
    if t < L0:
        return stack_pose(i, t), "stack"
    if t < L0 + LIFT:
        u = (t - L0) / LIFT
        a = stack_pose(i, L0)
        e = ease_io(u)
        p = lerp_pose(a, HERO, e)
        exy = 0.5 * ease_io(u) + 0.5 * ease_o(u)   # leave the stack sideways first, then rise
        p["x"], p["y"] = lerp(a["x"], HERO["x"], exy), lerp(a["y"], HERO["y"], exy)
        p["z"] = lerp(a["z"], HERO["z"], ease_io(u)) + 30 * math.sin(math.pi * min(1, max(0, (u - 0.55) / 0.45)))
        p["ry"] += -side * 15.0 * math.sin(math.pi * e)        # turn toward camera as it rises
        p["rz"] += side * 4.0 * math.sin(math.pi * e)
        return p, "flight"
    t1 = L0 + LIFT
    if t < t1 + HOLD:
        u = (t - t1) / HOLD
        p = dict(HERO)
        w = math.sin(math.pi * u)
        p["ry"] = HERO["ry"] + side * 4.0 * (smooth(u) - 0.5) * 2 * 0.6
        p["rx"] = HERO["rx"] - 1.5 * w
        p["z"] = HERO["z"] + 18 * w
        p["y"] = HERO["y"] - 6 * w
        return p, "flight"
    t2 = t1 + HOLD
    end_hold = dict(HERO); end_hold["ry"] = HERO["ry"] + side * 2.4; end_hold["rx"] = HERO["rx"]
    if t < t2 + TRAVEL:
        u = (t - t2) / TRAVEL
        e = ease_io(u)
        b = slot_pose(i)
        p = lerp_pose(end_hold, b, e)
        p["z"] = lerp(end_hold["z"], 0.0, ease_io(min(1.0, u * 1.05))) + 40 * math.sin(math.pi * e) * (1 - e)
        bank = math.sin(math.pi * e)
        p["ry"] += side * 24.0 * bank
        p["rx"] += 10.0 * bank
        p["rz"] += side * -5.0 * bank
        return p, "flight"
    # landed: settle, then grid life, then return to the stack
    p = slot_pose(i)
    ts = t - (t2 + TRAVEL)
    if ts < SETTLE + 0.6:
        dmp = math.exp(-ts / 0.16)
        p["rx"] = -3.0 * dmp * math.cos(ts * 18)
        p["z"] = 6.0 * dmp * abs(math.cos(ts * 18))
    ret0 = TOTAL - RETURN
    if t > LAST_LAND + SETTLE:
        # subtle life on the finished grid: a slow wave of tilt
        ph = 2 * math.pi * (t - LAST_LAND) / 3.2 - i * 0.7
        amp = smooth((t - LAST_LAND - SETTLE) / 0.8) * (1 - smooth((t - ret0) / 0.3))
        p["rx"] += 1.1 * math.sin(ph) * amp
        p["ry"] += 0.9 * math.cos(ph) * amp
        p["z"] += 4.0 * (1 + math.sin(ph)) * amp
    if t >= ret0:
        # order: rank 01 travels highest and lands on top of the stack
        order = N - 1 - i
        u = (t - ret0) / RETURN   # all cards in one gesture: z order stays fixed, no popping
        if u > 0:
            e = ease_io(u)
            target = stack_pose(i, TOTAL)
            q = lerp_pose(p, target, e)
            q["z"] = lerp(p["z"], target["z"], e) + (200 + 270 * order / max(1, N - 1)) * math.sin(math.pi * e)
            q["ry"] += -side * 10 * math.sin(math.pi * e)
            return q, "flight"
    return p, "ground"


# ---------------------------------------------------------------- geometry
def rot(rx, ry, rz):
    a, b, c = np.deg2rad([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def outline_local():
    w, h = F.L.card_w, F.L.card_h
    nw, nh = F.NOTCH_W, F.NOTCH_H
    pts = [(0, 0), (w - nw, 0), (w, nh), (w, h), (0, h)]
    return np.array([(x - w / 2, y - h / 2) for x, y in pts], float)


def to_world(p, pts2, w):
    R = rot(p["rx"], p["ry"], p["rz"])
    loc = np.column_stack([pts2 * p["k"], np.full(len(pts2), w * p["k"])])
    return (R @ loc.T).T + np.array([p["x"], p["y"], p["z"]]), R


def project(P3):
    s = CAM_D / (CAM_D - P3[:, 2])
    X = W / 2 + (P3[:, 0] - W / 2) * s
    Y = H / 2 + (P3[:, 1] - H / 2) * s
    return np.column_stack([X, Y])


# ---------------------------------------------------------------- raster helpers
def bbox_of(pts, ss, pad, shape):
    x0 = max(0, int(math.floor(pts[:, 0].min() * ss)) - pad)
    y0 = max(0, int(math.floor(pts[:, 1].min() * ss)) - pad)
    x1 = min(shape[1], int(math.ceil(pts[:, 0].max() * ss)) + pad)
    y1 = min(shape[0], int(math.ceil(pts[:, 1].max() * ss)) + pad)
    return x0, y0, x1, y1


def poly_mask(pts_px, x0, y0, w, h):
    m = np.zeros((h, w), np.uint8)
    q = np.round((pts_px - [x0, y0]) * 16).astype(np.int32)
    cv2.fillPoly(m, [q], 255, lineType=cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255.0


def over(canvas, x0, y0, rgb, a):
    reg = canvas[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
    reg *= (1 - a[..., None])
    reg += rgb * a[..., None]


BRASS_DARK = np.array([92, 68, 26], np.float32)
BRASS = np.array(F.BRASS, np.float32)
BRASS_HI = np.array(F.BRASS_HI, np.float32)


def brass_shade(lam):
    lam = float(np.clip(lam, 0, 1))
    if lam < 0.55:
        return lerp(BRASS_DARK, BRASS, lam / 0.55)
    return lerp(BRASS, BRASS_HI, (lam - 0.55) / 0.45)


class Renderer:
    def __init__(self, ss, faces_rgba, brass_masks, back_rgba, bg, title):
        self.ss = ss
        self.bg = bg.astype(np.float32)
        self.title = title.astype(np.float32)
        # mip levels per card so a warp never minifies by more than ~1.4x (no aliasing)
        self.mips = [list(zip(self._pyr(f), self._pyr(m))) for f, m in zip(faces_rgba, brass_masks)]
        self.back = list(zip(self._pyr(back_rgba), self._pyr(np.zeros(back_rgba.shape[:2], np.uint8))))

    @staticmethod
    def _pyr(img):
        levels = [img]
        while levels[-1].shape[1] > 300:
            levels.append(cv2.resize(levels[-1], (levels[-1].shape[1] // 2, levels[-1].shape[0] // 2),
                                     interpolation=cv2.INTER_AREA))
        return levels

    def background(self, t):
        ss = self.ss
        bh, bw = self.bg.shape[:2]
        # static plate: a drifting background changes every pixel and bloats the GIF
        z, dx = 1.0, 0.0
        cx, cy = bw / 2, bh / 2
        M = np.array([[1 / z, 0, cx - cx / z + (bw - W * ss) / 2 + dx],
                      [0, 1 / z, cy - cy / z + (bh - H * ss) / 2]], np.float32)
        return cv2.warpAffine(self.bg, M, (W * ss, H * ss), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT)

    def shadow(self, canvas, p, recv_z, strength=1.0):
        ss = self.ss
        Pw, _ = to_world(p, OUT, 0.0)
        hgt = np.maximum(Pw[:, 2] - recv_z, 0.0)
        shp = Pw.copy()
        shp[:, 0] += hgt * (-LIGHT[0] / LIGHT[2])
        shp[:, 1] += hgt * (-LIGHT[1] / LIGHT[2])
        shp[:, 2] = recv_z
        pts = project(shp)
        hm = float(hgt.mean())
        sigma = (2.5 + 0.075 * hm) * ss
        opacity = strength * 0.62 / (1 + hm / 500.0)
        pad = int(3 * sigma) + 4
        x0, y0, x1, y1 = bbox_of(pts, ss, pad, canvas.shape)
        if x1 <= x0 or y1 <= y0:
            return
        m = poly_mask(pts * ss, x0, y0, x1 - x0, y1 - y0)
        f = 4 if sigma > 12 else 1
        if f > 1:
            small = cv2.resize(m, ((x1 - x0) // f + 1, (y1 - y0) // f + 1), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sigma / f)
            m = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        else:
            m = cv2.GaussianBlur(m, (0, 0), sigma)
        a = m * opacity
        reg = canvas[y0:y1, x0:x1]
        reg *= (1 - a[..., None] * 0.92)

    def card(self, canvas, idx, p, sweep):
        ss = self.ss
        front, R = to_world(p, OUT, 0.0)
        back, _ = to_world(p, OUT, -THICK)
        n_front = R @ np.array([0, 0, 1.0])
        cam = np.array([W / 2, H / 2, CAM_D])
        centre = front.mean(axis=0)
        front_vis = np.dot(n_front, cam - centre) > 0
        pf, pb = project(front), project(back)
        allp = np.vstack([pf, pb])
        x0, y0, x1, y1 = bbox_of(allp, ss, 3, canvas.shape)
        if x1 <= x0 or y1 <= y0:
            return
        w, h = x1 - x0, y1 - y0
        # side faces (convex prism: visible faces never overlap each other)
        nS = len(OUT)
        for j in range(nS):
            a, b = j, (j + 1) % nS
            e = OUT[b] - OUT[a]
            nl = np.array([e[1], -e[0], 0.0]); nl /= np.linalg.norm(nl)
            nw = R @ nl
            mid = (front[a] + front[b] + back[a] + back[b]) / 4
            if np.dot(nw, cam - mid) <= 0:
                continue
            lam = 0.25 + 0.95 * max(0.0, float(np.dot(nw, LIGHT))) + 0.25 * max(0.0, nw[1] * -1)
            col = brass_shade(lam) + 90 * sweep(mid[0], mid[1])
            quad = np.array([pf[a], pf[b], pb[b], pb[a]]) * ss
            m = poly_mask(quad, x0, y0, w, h)
            over(canvas, x0, y0, np.broadcast_to(np.clip(col, 0, 255), (h, w, 3)), m)
        # front or back face: textured, homography from texture rect to projected quad
        if front_vis:
            corners, _ = to_world(p, TEX_CORNERS_LOCAL, 0.0)
            pyr = self.mips[idx]
            nrm = n_front
        else:
            corners, _ = to_world(p, TEX_CORNERS_LOCAL, -THICK)
            pyr = self.back
            nrm = -n_front
        q = project(corners) * ss - [x0, y0]
        span = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
        lvl = 0
        while lvl + 1 < len(pyr) and pyr[lvl + 1][0].shape[1] >= span * 1.15:
            lvl += 1
        tex, tmask = pyr[lvl]
        th, tw = tex.shape[:2]
        src = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32)
        Hm = cv2.getPerspectiveTransform(src, q.astype(np.float32))
        warped = cv2.warpPerspective(tex, Hm, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        bm = cv2.warpPerspective(tmask, Hm, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 255.0
        rgb, a = warped[..., :3], warped[..., 3] / 255.0
        lam = float(np.dot(nrm, LIGHT))
        shade = 0.93 + 0.10 * lam
        rgb = rgb * shade
        # light sweep: a soft diagonal band in screen space, strong on brass, faint on the sheet
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) / ss
        band = sweep.field(xx, yy)
        if band is not None:
            rgb = rgb + band[..., None] * (8.0 + 38.0 * bm[..., None])
        over(canvas, x0, y0, np.clip(rgb, 0, 255), a)
        # bevel: lit hairline along the face outline
        if front_vis:
            ol = np.round((pf * ss - [x0, y0]) * 16).astype(np.int32)
            lay = np.zeros((h, w), np.uint8)
            cv2.polylines(lay, [ol], True, 255, max(1, int(round(1.1 * ss))), cv2.LINE_AA, shift=4)
            over(canvas, x0, y0, np.broadcast_to(BRASS_HI, (h, w, 3)), lay.astype(np.float32) / 255 * 0.55)


class Sweep:
    """Diagonal light sweep across the brass during the final grid hold."""

    def __init__(self, t):
        t0 = LAST_LAND + SETTLE + 0.5
        self.u = (t - t0) / 1.9
        self.on = 0.0 < self.u < 1.0

    def _pos(self):
        return lerp(-400, W + H + 400, ease_io(self.u))

    def field(self, xx, yy):
        if not self.on:
            return None
        d = (xx + yy * 0.8) - self._pos()
        return np.exp(-(d / 130.0) ** 2).astype(np.float32)

    def __call__(self, x, y):
        if not self.on:
            return 0.0
        d = (x + y * 0.8) - self._pos()
        return float(math.exp(-(d / 130.0) ** 2))


def render_frame(r, t):
    ss = r.ss
    canvas = r.background(t)
    ta = r.title[..., 3:4] / 255.0
    canvas = canvas * (1 - ta) + r.title[..., :3] * ta
    poses = []
    for i in range(N):
        p, state = card_pose(i, t)
        poses.append((p["z"] + (0 if state != "stack" else 0), i, p, state))
    poses.sort(key=lambda e: e[0])
    sweep = Sweep(t)
    for zc, i, p, state in poses:
        if state == "stack":
            below = [e for e in poses if e[3] == "stack" and e[1] > i]
            recv = max((e[2]["z"] for e in below), default=0.0)
            strength = 0.45 if below else 1.0
        else:
            recv, strength = 0.0, 1.0
        r.shadow(canvas, p, recv, strength)
        r.card(canvas, i, p, sweep)
    out = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA) if ss > 1 else canvas
    return np.clip(out, 0, 255).astype(np.uint8)
