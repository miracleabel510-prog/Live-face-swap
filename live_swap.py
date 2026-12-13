#!/usr/bin/env python3
"""
live_swap.py - real-time face swap from your webcam (insightface + inswapper_128)

What this version does
  * Every angle: the detector looks at a zoomed crop around your face that is
    first rotated upright, so tilted heads, turned heads and small faces keep
    being found. If you are lost, it searches the frame at several tilts. When
    the detector still misses (full profile, a hand over the face) optical flow
    carries the face points along, and the swap fades out smoothly instead of
    flickering. Face points are smoothed with a One-Euro filter: steady when
    you hold still, no lag when you move.
  * Faster: detection, swapping and enhancing run in parallel threads, the
    detector only searches the whole frame when it has lost you, and the
    paste-back only touches the pixels around the face. The fp16 swapper is
    picked automatically on NVIDIA (CUDA) and DirectML GPUs.
  * Face enhancer: GFPGAN 1.4 (default on GPU), GPEN-256 (fast, default on
    CPU), GPEN-512 or CodeFormer, with an adjustable blend.
  * Photo per angle: every source photo's head angle is measured. When you
    turn left, right, up or down, the photo taken from that angle is used.
  * Skin tone: pick one of 10 tones in the preview (click the colour bar or
    press 1-0), or use your own skin sample photos from the ./skins folder.
    The face and neck are recoloured; eyes, hair and background are not.

Setup
  pip install insightface onnx opencv-python numpy onnxruntime-gpu
      (use onnxruntime on CPU or Mac, onnxruntime-directml on Windows with AMD/Intel GPUs)
  Put 3-5 photos of the source face in ./faces: front, left 3/4, right 3/4,
  slightly up, slightly down. Models download into ./models on first run;
  an existing models/inswapper_128.onnx is used as it is.

Run
  python live_swap.py                      # webcam 0, 1280x720
  python live_swap.py --enhancer gpen256   # faster enhancer
  python live_swap.py --enhancer off       # maximum speed
  python live_swap.py --help               # every option
"""
import argparse
import glob
import math
import os
import queue
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

KEYS = """Keys (click the preview window first):
  1-9, 0   skin tone 1-10 (or click a colour in the bar at the bottom)
  U        next skin sample from the skins folder
  N        natural skin tone (no change)
  - / +    weaker / stronger skin tone
  E        enhancer on / off
  [ / ]    less / more enhancer blend
  S        swap on / off
  D        show the tracked face points and head angle
  Q / Esc  quit"""

# Monk Skin Tone Scale, 10 tones from light to deep. By Ellis Monk with Google (skintone.google), CC BY 4.0.
MONK_TONES = ["#F6EDE4", "#F3E7DB", "#F7EAD0", "#EADABA", "#D7BD96",
              "#A07E56", "#825C43", "#604134", "#3A312A", "#292420"]

_HF_DLC = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/"
_HF_FF = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/"
_GH_FF = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"

SWAPPERS = {
    "fp16": ("inswapper_128_fp16.onnx", [_HF_DLC + "inswapper_128_fp16.onnx", _HF_FF + "inswapper_128_fp16.onnx"]),
    "fp32": ("inswapper_128.onnx", [_HF_DLC + "inswapper_128.onnx", _HF_FF + "inswapper_128.onnx"]),
}
ENHANCERS = {  # name: (model file, alignment template, input size)
    "gfpgan": ("gfpgan_1.4.onnx", "ffhq_512", 512),
    "gpen256": ("gpen_bfr_256.onnx", "arcface_128", 256),
    "gpen512": ("gpen_bfr_512.onnx", "ffhq_512", 512),
    "codeformer": ("codeformer.onnx", "ffhq_512", 512),
}
CODEFORMER_FIDELITY = 0.7  # 0 = sharper, 1 = closer to the input

# 5-point face templates (two eyes, nose tip, two mouth corners) as fractions of the crop.
# arcface_128 is the alignment inswapper_128 was trained with.
TEMPLATES = {
    "arcface_128": np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                             [0.38710391, 0.72160547], [0.61507734, 0.72034453]], np.float32),
    "ffhq_512": np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                          [0.39308822, 0.72541100], [0.61150205, 0.72490465]], np.float32),
}

ROI_SCALE = 2.2          # tracking crop side, in face sizes
SEARCH_ANGLES = (0, 35, 0, -35, 0, 70, 0, -70)  # head tilts tried while no face is tracked


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- models
def download(filename, urls):
    path = os.path.join(MODEL_DIR, filename)
    if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = path + ".part"
    for url in urls:
        try:
            log(f"Downloading {filename} from {url.split('/')[2]} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "live_swap"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
                total, done = int(r.headers.get("Content-Length") or 0), 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {done / total:6.1%} of {total / 1e6:.0f} MB", end="", flush=True)
            print()
            os.replace(tmp, path)
            return path
        except Exception as e:  # try the next mirror
            print()
            log(f"  failed: {e}")
    sys.exit(f"Couldn't download {filename}. Download it yourself into {MODEL_DIR} and run again.")


def pick_providers(force_cpu):
    avail = ort.get_available_providers()
    gpu = [] if force_cpu else [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider",
                                            "CoreMLExecutionProvider") if p in avail]
    return gpu + ["CPUExecutionProvider"]


def make_session(path, providers):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if "DmlExecutionProvider" in providers:
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, sess_options=so, providers=providers)


def swapper_path(args, providers):
    if args.swapper:
        return args.swapper
    fast = providers[0] in ("CUDAExecutionProvider", "DmlExecutionProvider")
    order = ("fp16", "fp32") if fast else ("fp32", "fp16")
    for kind in order:                      # use whatever is already on disk first
        p = os.path.join(MODEL_DIR, SWAPPERS[kind][0])
        if os.path.isfile(p) and os.path.getsize(p) > 1_000_000:
            return p
    return download(*SWAPPERS[order[0]])


# --------------------------------------------------------------------------- geometry
def similarity(src, dst):
    """Least-squares similarity transform (rotation, uniform scale, shift) mapping src points to dst."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    cov = d.T @ s / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.array([1.0, -1.0 if np.linalg.det(cov) < 0 else 1.0])
    R = U @ np.diag(D) @ Vt
    scale = (S * D).sum() / (s ** 2).sum(1).mean()
    M = np.empty((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = md - scale * R @ ms
    return M.astype(np.float32)


def transform(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


def box_mask(size, blur=0.3):
    """Square mask that is 1 in the middle and fades to 0 at the edges."""
    amount = int(size * 0.5 * blur)
    edge = max(amount // 2, 1)
    m = np.ones((size, size), np.float32)
    m[:edge], m[-edge:], m[:, :edge], m[:, -edge:] = 0, 0, 0, 0
    return cv2.GaussianBlur(m, (0, 0), amount * 0.25) if amount > 0 else m


def paste_back(frame, crop, M, mask, alpha=1.0):
    """Blend an aligned crop back into frame (in place), touching only the pixels it covers."""
    H, W = frame.shape[:2]
    h, w = crop.shape[:2]
    IM = cv2.invertAffineTransform(M)
    box = transform(IM, np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32))
    x0, y0 = np.maximum(np.floor(box.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(box.max(0)).astype(int) + 1, (W, H))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    IM[:, 2] -= (x0, y0)
    size = (int(x1 - x0), int(y1 - y0))
    face = cv2.warpAffine(crop, IM, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(mask, IM, size, flags=cv2.INTER_LINEAR, borderValue=0)
    if alpha < 1.0:
        m *= alpha
    roi = frame[y0:y1, x0:x1]
    roi[:] = cv2.blendLinear(face, roi, m, 1.0 - m)


# Where the nose sits between the eyes and mouth on a face looking straight at the camera
_FRONT_NOSE = float((TEMPLATES["arcface_128"][2, 1] - TEMPLATES["arcface_128"][:2, 1].mean())
                    / (TEMPLATES["arcface_128"][3:, 1].mean() - TEMPLATES["arcface_128"][:2, 1].mean()))


def head_pose(kps):
    """Rough head angle from the 5 face points, as seen in the picture (head tilt removed).
    yaw < 0: looking toward the left of the picture, > 0: toward the right.
    pitch < 0: looking up, > 0: looking down. About +-0.3 is a three-quarter view."""
    kps = np.asarray(kps, np.float64)
    v = (kps[1] - kps[0]) + (kps[4] - kps[3])
    a = math.atan2(v[1], v[0])
    c, s = math.cos(a), math.sin(a)
    p = (kps - kps.mean(0)) @ np.array([[c, s], [-s, c]]).T
    eyes, mouth, nose = (p[0] + p[1]) / 2, (p[3] + p[4]) / 2, p[2]
    height = max(mouth[1] - eyes[1], 1e-6)
    yaw = (nose[0] - (eyes[0] + mouth[0]) / 2) / height
    pitch = (nose[1] - eyes[1]) / height - _FRONT_NOSE
    return np.array([yaw, pitch], np.float32)


def describe_pose(pose):
    yaw, pitch = pose
    parts = (["looks left"] if yaw < -0.08 else ["looks right"] if yaw > 0.08 else []) + \
            (["up"] if pitch < -0.08 else ["down"] if pitch > 0.08 else [])
    return " ".join(parts) or "front"


def skin_mask(size=128):
    """Cheeks, forehead and chin in the arcface_128 face crop: no eyes, no mouth."""
    m = np.zeros((size, size), np.float32)
    t = TEMPLATES["arcface_128"] * size
    ell = lambda c, ax, val: cv2.ellipse(m, (int(c[0]), int(c[1])), (int(ax[0] * size), int(ax[1] * size)),
                                         0, 0, 360, val, -1)
    ell((0.5 * size, 0.55 * size), (0.34, 0.42), 1.0)
    ell(t[0], (0.10, 0.065), 0.0)
    ell(t[1], (0.10, 0.065), 0.0)
    ell((t[3] + t[4]) / 2, (0.16, 0.08), 0.0)
    return cv2.GaussianBlur(m, (0, 0), size * 0.03)


def hex_to_bgr(h):
    h = h.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], np.float32)


def swatch_to_camera(bgr):
    """A swatch is the skin's own colour; skin on a webcam looks darker and a little less saturated."""
    lab = cv2.cvtColor(np.float32([[bgr / 255.0]]), cv2.COLOR_BGR2Lab)[0, 0]
    lab = np.array([0.75 * lab[0] + 5, 0.9 * lab[1], 0.9 * lab[2]], np.float32)
    return (cv2.cvtColor(lab[None, None], cv2.COLOR_Lab2BGR)[0, 0] * 255).clip(0, 255)


# --------------------------------------------------------------------------- source photos + skin tone
class SourceFaces:
    """The source photos, each with its identity and head angle, so the one taken from your angle is used."""

    SPREAD = np.array([0.08, 0.08], np.float32)   # how quickly it hands over from one photo to the next

    def __init__(self, names, embeddings, poses, scores, pose_match=True):
        self.names, self.E = names, np.asarray(embeddings, np.float32)
        self.poses, self.scores = np.asarray(poses, np.float32), np.asarray(scores, np.float32)
        self.pose_match = pose_match and len(names) > 1

    def weights(self, pose):
        """How much each photo counts for a live head angle (sums to 1)."""
        if not self.pose_match:
            return self.scores / self.scores.sum()
        d2 = (((self.poses - pose) / self.SPREAD) ** 2).sum(1)
        w = np.exp(-0.5 * (d2 - d2.min())) * self.scores
        return w / w.sum()


class SkinTone:
    """Recolours the swapped face and the neck toward a chosen skin tone; eyes, hair and background stay."""

    def __init__(self, strength=0.8):
        self.choices = [(str(i + 1), swatch_to_camera(hex_to_bgr(h)), tuple(int(v) for v in hex_to_bgr(h)))
                        for i, h in enumerate(MONK_TONES)]      # (label, colour on camera, colour to show)
        self.presets = len(self.choices)
        self.index, self.strength, self.mean = None, strength, None
        self.mask = skin_mask(128)
        self.mask_sum = float(self.mask.sum())

    def add(self, label, camera_bgr, show_bgr=None):
        show = camera_bgr if show_bgr is None else show_bgr
        self.choices.append((label, np.asarray(camera_bgr, np.float32), tuple(int(v) for v in show)))
        return len(self.choices) - 1

    @property
    def label(self):
        i = self.index
        return "natural" if i is None else self.choices[i][0]

    def next_sample(self):
        """Cycle through the uploaded samples; returns False if there are none."""
        n = len(self.choices) - self.presets
        if n == 0:
            return False
        i = self.index
        self.index = self.presets if i is None or i < self.presets else self.presets + (i - self.presets + 1) % n
        return True

    def measure(self, crop):
        """Average skin colour of the swapped face (aligned 128 crop), smoothed over frames."""
        cur = (crop.reshape(-1, 3).astype(np.float32) * self.mask.reshape(-1, 1)).sum(0) / self.mask_sum
        self.mean = cur if self.mean is None else 0.8 * self.mean + 0.2 * cur

    def apply(self, frame, kps, size, alpha=1.0):
        i, mean = self.index, self.mean
        if i is None or mean is None or self.strength <= 0 or alpha <= 0.01:
            return
        target = self.choices[i][1]
        gain = 1.0 + (np.clip((target + 8) / (mean + 8), 0.2, 5.0) - 1.0) * self.strength
        H, W = frame.shape[:2]
        c = kps.mean(0)
        x0, x1 = max(int(c[0] - 1.1 * size), 0), min(int(c[0] + 1.1 * size), W)
        y0, y1 = max(int(c[1] - 0.9 * size), 0), min(int(c[1] + 2.0 * size), H)   # face down to the neck
        if x1 - x0 < 16 or y1 - y0 < 16:
            return
        roi = frame[y0:y1, x0:x1]
        h, w = roi.shape[:2]
        # where the skin is: pixels close in colour to the swapped face's skin (worked out at quarter size)
        small = cv2.resize(roi, (max(w // 4, 4), max(h // 4, 4)), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32)
        ref = cv2.cvtColor(np.uint8([[mean.clip(0, 255)]]), cv2.COLOR_BGR2Lab)[0, 0].astype(np.float32)
        d_col = np.sqrt(((lab[..., 1:] - ref[1:]) ** 2).sum(2))
        d_light = np.abs(lab[..., 0] - ref[0])
        like = np.clip((15 - d_col) / 10, 0, 1) * np.clip((100 - d_light) / 50, 0, 1)
        like = cv2.resize(cv2.GaussianBlur(like, (0, 0), 1.2), (w, h), interpolation=cv2.INTER_LINEAR)
        # fade out toward the edges of the area, so there is never a hard line
        fx = np.minimum(1.0, np.minimum(np.arange(w), w - 1 - np.arange(w)) / (0.15 * w)).astype(np.float32)
        yy = np.arange(h) / max(h - 1, 1)
        fy = np.clip(np.minimum(yy / 0.1, (1.0 - yy) / 0.3), 0, 1).astype(np.float32)
        m = like * np.outer(fy, fx) * alpha
        g = 1.0 + m[..., None] * (gain - 1.0).astype(np.float32)
        roi[:] = cv2.convertScaleAbs(roi.astype(np.float32) * g)


def skin_sample(app, path):
    """Skin colour of a photo: the face's cheeks and forehead if there is a face, else the middle of the picture."""
    img = cv2.imread(path)
    if img is None:
        return None
    s = min(1.0, 1600 / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    faces = app.get(img)
    if faces:
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        crop = cv2.warpAffine(img, similarity(f.kps, TEMPLATES["arcface_128"] * 128), (128, 128))
        m = skin_mask(128).reshape(-1, 1)
        return (crop.reshape(-1, 3).astype(np.float32) * m).sum(0) / m.sum()
    h, w = img.shape[:2]
    px = img[h // 4:3 * h // 4, w // 4:3 * w // 4].reshape(-1, 3).astype(np.float32)
    lum = px.mean(1)
    lo, hi = np.percentile(lum, [20, 80])
    keep = px[(lum >= lo) & (lum <= hi)]
    return (keep if len(keep) else px).mean(0)


# --------------------------------------------------------------------------- swap + enhance
class Swapper:
    """inswapper_128. Each source photo's identity is worked out once; per frame they are mixed by head angle."""

    def __init__(self, path, providers, sources):
        import onnx
        from onnx import numpy_helper
        emap = numpy_helper.to_array(onnx.load(path).graph.initializer[-1]).astype(np.float32)
        self.sess = make_session(path, providers)
        img_in, src_in = self.sess.get_inputs()[:2]
        self.img_name, self.src_name = img_in.name, src_in.name
        self.f16 = "float16" in img_in.type
        self.lat_type = np.float16 if "float16" in src_in.type else np.float32
        self.size = img_in.shape[2] if isinstance(img_in.shape[2], int) else 128
        self.sources = sources
        self.latents = sources.E @ emap            # one per photo; the mapping is linear, so mixing later is exact
        self.dst = TEMPLATES["arcface_128"] * self.size
        self.mask = box_mask(self.size, 0.3)

    def latent(self, kps):
        """Identity for this frame: the photos taken from the angle you are at count most."""
        w = self.sources.weights(head_pose(kps))
        lat = w @ self.latents
        return (lat / np.linalg.norm(lat)).reshape(1, -1).astype(self.lat_type), int(np.argmax(w))

    def swap(self, frame, kps, alpha=1.0):
        """Swap the face in place. Returns the swapped face crop and the index of the main source photo."""
        M = similarity(kps, self.dst)
        crop = cv2.warpAffine(frame, M, (self.size, self.size), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 255, (self.size, self.size), (0, 0, 0), swapRB=True)
        if self.f16:
            blob = blob.astype(np.float16)
        latent, photo = self.latent(kps)
        out = self.sess.run(None, {self.img_name: blob, self.src_name: latent})[0][0]
        fake = np.ascontiguousarray((out.astype(np.float32).transpose(1, 2, 0).clip(0, 1) * 255)
                                    .astype(np.uint8)[:, :, ::-1])
        paste_back(frame, fake, M, self.mask, alpha)
        return fake, photo


class Enhancer:
    """Face restoration (GFPGAN / GPEN / CodeFormer) on the swapped face."""

    def __init__(self, name, providers, blend):
        file, template, size = ENHANCERS[name]
        path = download(file, [_HF_FF + file, _GH_FF + file])
        self.name, self.size, self.blend = name, size, blend
        self.sess = make_session(path, providers)
        self.extra, self.img_name = {}, None
        for i in self.sess.get_inputs():
            if i.name == "weight":
                dtype = np.float64 if "double" in i.type else np.float32
                self.extra["weight"] = np.array([CODEFORMER_FIDELITY], dtype)
            else:
                self.img_name = i.name
                self.f16 = "float16" in i.type
        self.dst = TEMPLATES[template] * size
        self.mask = box_mask(size, 0.3)

    def enhance(self, frame, kps, alpha=1.0):
        M = similarity(kps, self.dst)
        crop = cv2.warpAffine(frame, M, (self.size, self.size), borderMode=cv2.BORDER_REPLICATE)
        x = cv2.dnn.blobFromImage(crop, 1 / 127.5, (self.size, self.size), (127.5, 127.5, 127.5), swapRB=True)
        if self.f16:
            x = x.astype(np.float16)
        y = self.sess.run(None, {self.img_name: x, **self.extra})[0][0].astype(np.float32)
        out = ((y.transpose(1, 2, 0).clip(-1, 1) + 1) * 127.5).round().astype(np.uint8)
        out = np.ascontiguousarray(out[:, :, ::-1])
        if self.blend < 1.0:
            out = cv2.addWeighted(out, self.blend, crop, 1.0 - self.blend, 0)
        paste_back(frame, out, M, self.mask, alpha)


# --------------------------------------------------------------------------- tracking
class OneEuro:
    """Adaptive smoothing: strong when the face is still, light when it moves fast."""

    def __init__(self, min_cutoff=1.0, beta=12.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None

    def reset(self):
        self.x = None

    def __call__(self, x, t, scale):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = min(max(t - self.t, 1e-3), 0.5)
        self.t = t
        a_d = 1.0 / (1.0 + 1.0 / (2 * math.pi * self.d_cutoff * dt))
        self.dx += a_d * ((x - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx) / max(scale, 1.0)  # speed in face sizes / s
        a = 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))
        self.x = self.x + a * (x - self.x)
        return self.x.copy()


class Track:
    __slots__ = ("kps", "alpha", "mode", "size")

    def __init__(self, kps, alpha, mode, size):
        self.kps, self.alpha, self.mode, self.size = kps, alpha, mode, size


class FaceTracker:
    """Keeps one face locked through head turns, tilts and short detector misses."""

    def __init__(self, detector, args):
        self.det = detector
        self.det.det_thresh = min(args.track_thresh, args.acquire_thresh)
        self.roi, self.full = args.track_size, args.det_size
        self.acq, self.trk = args.acquire_thresh, args.track_thresh
        self.hold, self.every = max(1, args.hold), max(1, args.detect_every)
        self.filter = OneEuro()
        self.gray, self.n = None, 0
        self._lose()

    def _lose(self):
        self.kps, self.size, self.roll, self.miss, self.fails, self.alpha = None, 0.0, 0.0, 0, 0, 0.0
        self.ref = None
        self.filter.reset()

    def _run(self, img, A, out_wh, input_size):
        """Detect on img warped by A; return [(score, kps in frame coords, face size)]."""
        warped = img if A is None else cv2.warpAffine(img, A, out_wh, flags=cv2.INTER_LINEAR)
        dets, kpss = self.det.detect(warped, input_size=input_size, max_num=0)
        if dets is None or kpss is None or len(dets) == 0:
            return []
        IA = None if A is None else cv2.invertAffineTransform(A)
        s = 1.0 if A is None else math.sqrt(abs(np.linalg.det(A[:, :2])))
        out = []
        for d, k in zip(dets, kpss):
            k = np.asarray(k, np.float32)
            if IA is not None:
                k = transform(IA, k).astype(np.float32)
            out.append((float(d[4]), k, math.sqrt(max((d[2] - d[0]) * (d[3] - d[1]), 1.0)) / s))
        return out

    def _near(self, cands, thresh):
        """The candidate closest to where the tracked face was, if it plausibly is the same face."""
        c0, best, best_d = self.kps.mean(0), None, 0.6 * self.size
        for score, k, size in cands:
            if score < thresh or not 0.5 < size / self.size < 2.0:
                continue
            d = float(np.linalg.norm(k.mean(0) - c0))
            if d < best_d:
                best, best_d = (k, size), d
        return best

    def _detect_roi(self, frame):
        """Detect on a crop around the face, rotated so the face is upright and zoomed to track_size."""
        R = self.roi
        v = (self.kps[1] - self.kps[0]) + (self.kps[4] - self.kps[3])   # eye line + mouth line
        if np.linalg.norm(v) > 0.25 * self.size:                         # unreliable in full profile
            self.roll = math.atan2(float(v[1]), float(v[0]))
        s = R / (ROI_SCALE * self.size)
        ca, sa = math.cos(self.roll) * s, math.sin(self.roll) * s
        A = np.array([[ca, sa, 0], [-sa, ca, 0]], np.float32)
        A[:, 2] = np.float32(R / 2) - A[:, :2] @ self.kps.mean(0)
        return self._near(self._run(frame, A, (R, R), (R, R)), self.trk)

    def _detect_full(self, frame, angle):
        H, W = frame.shape[:2]
        A = None if angle == 0 else cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        cands = self._run(frame, A, (W, H), (self.full, self.full))
        if self.kps is not None:
            return self._near(cands, self.acq)
        cands = [c for c in cands if c[0] >= self.acq]
        if not cands:
            return None
        _, k, size = max(cands, key=lambda c: c[2])       # biggest face
        return k, size

    def _flow(self, gray):
        """Move the last face points along with the image (optical flow) when the detector misses."""
        if self.gray is None or self.gray.shape != gray.shape:
            return None
        H, W = gray.shape
        c, r = self.kps.mean(0), self.size * 0.4        # inner face only, so a still background can't win
        x0, y0 = max(int(c[0] - r), 0), max(int(c[1] - r), 0)
        x1, y1 = min(int(c[0] + r), W), min(int(c[1] + r), H)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        a, b = self.gray[y0:y1, x0:x1], gray[y0:y1, x0:x1]
        p0 = cv2.goodFeaturesToTrack(a, 80, 0.01, max(3.0, self.size / 40))
        if p0 is None or len(p0) < 8:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 8:
            return None
        M, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or inl is None or inl.sum() < 6:
            return None
        off = np.array([x0, y0], np.float32)
        k = transform(M.astype(np.float32), self.kps - off) + off
        return k.astype(np.float32), self.size * math.sqrt(abs(np.linalg.det(M[:, :2])))

    @staticmethod
    def _colors(frame, kps, size):
        """Hue/saturation histogram of the middle of the face."""
        H, W = frame.shape[:2]
        c, r = kps.mean(0), max(8.0, size * 0.35)
        x0, y0 = max(int(c[0] - r), 0), max(int(c[1] - r), 0)
        x1, y1 = min(int(c[0] + r), W), min(int(c[1] + r), H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        return cv2.normalize(h, h).flatten()

    def _still_face(self, frame, kps, size):
        """While holding on optical flow: does that spot still look like the face (not the wall behind it)?"""
        if self.ref is None:
            return True
        h = self._colors(frame, kps, size)
        return h is not None and cv2.compareHist(self.ref, h, cv2.HISTCMP_CORREL) > 0.5

    def step(self, frame, t):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.n += 1
        tracking = self.kps is not None
        found, mode = None, ""
        if tracking:
            due = self.n % self.every == 0 or self.miss > 0
            if not due:                                  # between detections: optical flow only
                found, mode = self._flow(gray), "flow"
                due = found is None
            if due and found is None:
                found, mode = self._detect_roi(frame), "track"
                if found is None and self.fails % 3 == 1:  # maybe it moved fast: look at the whole frame
                    found, mode = self._detect_full(frame, 0), "detect"
                if found is None:
                    self.fails += 1
                    found, mode = self._flow(gray), "hold"
                    if found is not None and not self._still_face(frame, *found):
                        found = None                     # face left or got covered: let go quickly
                    self.miss += 1 if found is not None else 6   # flow still on the face: hold longer
                else:
                    self.miss = self.fails = 0
        else:
            angle = SEARCH_ANGLES[(self.n - 1) % len(SEARCH_ANGLES)]
            found, mode = self._detect_full(frame, angle), "detect"
        self.gray = gray

        if tracking and self.miss > self.hold:
            self._lose()
            return None
        if found is None:
            if not tracking:
                return None
            found, mode = (self.kps, self.size), "hold"   # nothing worked this frame: stay put
        kps, size = found
        if not tracking or np.linalg.norm(kps.mean(0) - self.kps.mean(0)) > 0.5 * self.size:
            self.filter.reset()                          # new face or a jump: don't smooth across it
        self.kps, self.size = kps, float(size)
        if mode in ("track", "detect"):                  # remember what the face looks like
            h = self._colors(frame, kps, size)
            if h is not None:
                self.ref = h if self.ref is None or not tracking else 0.8 * self.ref + 0.2 * h

        start = int(self.hold * 0.6)                    # fade out over the last 40% of a long miss
        target = 1.0 if self.miss <= start else max(0.0, (self.hold - self.miss) / max(1, self.hold - start))
        self.alpha = min(target, self.alpha + 0.5)       # fade in over 2 frames
        return Track(self.filter(kps, t, self.size), self.alpha, mode, self.size)


# --------------------------------------------------------------------------- source face
def build_source(app, path, pose_match=True):
    """Every source photo with its identity and head angle. Photos of someone else are dropped."""
    if os.path.isfile(path):
        files = [path]
    else:
        files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith(IMAGE_EXT))
    embs, weights, names, poses = [], [], [], []
    for f in files:
        name = os.path.basename(f)
        img = cv2.imread(f)
        if img is None:
            log(f"  ! couldn't read {name}, skipped")
            continue
        s = min(1.0, 1600 / max(img.shape[:2]))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        faces = app.get(img)
        if not faces:
            log(f"  ! no face found in {name}, skipped")
            continue
        face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        embs.append(face.normed_embedding)
        weights.append(float(face.det_score))
        names.append(name)
        poses.append(head_pose(face.kps))
    if not embs:
        sys.exit(f"No usable face photos in {path}. Add 3-5 clear photos of the face from different angles.")
    E, w = np.array(embs, np.float32), np.array(weights, np.float32)
    if len(E) >= 3:                                      # drop photos of someone else
        mean = (E * w[:, None]).sum(0)
        sim = E @ (mean / np.linalg.norm(mean))
        keep = sim > 0.3
        for n, sc, k in zip(names, sim, keep):
            if not k:
                log(f"  ! {n} doesn't look like the same person as the other photos ({sc:.2f}), skipped")
        if keep.any() and not keep.all():
            E, w = E[keep], w[keep]
            names = [n for n, k in zip(names, keep) if k]
            poses = [p for p, k in zip(poses, keep) if k]
    src = SourceFaces(names, E, poses, w, pose_match)
    log(f"Source face from {len(names)} photo(s)" + (", picked by head angle:" if src.pose_match else ":"))
    for n, p in zip(names, poses):
        log(f"    {n:28s} {describe_pose(p):18s} (yaw {p[0]:+.2f}, pitch {p[1]:+.2f})")
    if src.pose_match and np.ptp(np.asarray(poses)[:, 0]) < 0.15:
        log("  Tip: all photos face the same way. Add left and right three-quarter photos for better turns.")
    return src


# --------------------------------------------------------------------------- camera
class Camera:
    """Reads the webcam in the background so processing never waits on it; always hands out the newest frame."""

    def __init__(self, src, w, h):
        self.is_file = os.path.isfile(src)
        if self.is_file:
            self.cap = cv2.VideoCapture(src)
            self.period = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30)
        else:
            dev = int(src) if src.isdigit() else src
            self.cap = cv2.VideoCapture(dev, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            sys.exit(f"Couldn't open the camera {src}. Close other apps using it, or pick one with --camera.")
        self.cond = threading.Condition()
        self.frame, self.t, self.running = None, 0.0, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        nxt = time.monotonic()
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.01)
                continue
            if self.is_file:                              # play video files at their own speed
                nxt = max(nxt + self.period, time.monotonic() - 1.0)
                time.sleep(max(0.0, nxt - time.monotonic()))
            with self.cond:
                self.frame, self.t = f, time.monotonic()
                self.cond.notify_all()

    def read(self, timeout=0.5):
        with self.cond:
            if self.frame is None:
                self.cond.wait(timeout)
            f, t, self.frame = self.frame, self.t, None
        return f, t

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


# --------------------------------------------------------------------------- main
def parse_args(argv):
    faces = os.path.join(HERE, "faces")
    if not os.path.isdir(faces) and os.path.isdir(os.path.join(HERE, "source_faces")):
        faces = os.path.join(HERE, "source_faces")
    ap = argparse.ArgumentParser(description="Real-time face swap from your webcam.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=KEYS)
    ap.add_argument("--faces", default=faces, help="a photo, or a folder of 3-5 photos of the source face from different angles")
    ap.add_argument("--camera", default="0", help="webcam number or device path, or a video file (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--enhancer", default="auto", choices=["auto", "off", *ENHANCERS],
                    help="face enhancer (default: gfpgan on a GPU, gpen256 on CPU)")
    ap.add_argument("--blend", type=float, default=0.8, help="enhancer strength, 0 to 1 (default 0.8)")
    ap.add_argument("--swapper", help="path to an inswapper_128 .onnx file (default: fp16 on GPU, fp32 on CPU)")
    ap.add_argument("--det-size", type=int, default=640, help="detector size when searching the whole frame (default 640)")
    ap.add_argument("--track-size", type=int, default=256, help="detector size on the crop around your face (default 256)")
    ap.add_argument("--acquire-thresh", type=float, default=0.5, help="confidence needed to pick up a new face (default 0.5)")
    ap.add_argument("--track-thresh", type=float, default=0.2,
                    help="confidence that keeps a tracked face; lower holds turned faces longer (default 0.2)")
    ap.add_argument("--hold", type=int, default=90,
                    help="frames the swap continues on optical flow after the detector loses you (default 90)")
    ap.add_argument("--detect-every", type=int, default=1,
                    help="run the detector every N frames, optical flow in between; 2 or 3 helps on CPU (default 1)")
    ap.add_argument("--skin", help="start with a skin tone: 1-10, a colour like '#8d5524', or a photo of the skin to copy")
    ap.add_argument("--skin-dir", default=os.path.join(HERE, "skins"),
                    help="folder of skin sample photos to choose from with U (default: the skins folder)")
    ap.add_argument("--skin-strength", type=float, default=0.8, help="how far to move toward the skin tone, 0 to 1 (default 0.8)")
    ap.add_argument("--no-pose-match", dest="pose_match", action="store_false",
                    help="mix all source photos the same way instead of using the one taken from your head angle")
    ap.add_argument("--cpu", action="store_true", help="don't use the GPU")
    ap.add_argument("--mirror", action="store_true", help="mirror the preview")
    ap.add_argument("--no-preview", dest="preview", action="store_false", help="no window; print the FPS instead")
    ap.add_argument("--max-frames", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.det_size = max(64, round(args.det_size / 32) * 32)      # detector sizes must be multiples of 32
    args.track_size = max(64, round(args.track_size / 32) * 32)
    args.blend = min(max(args.blend, 0.0), 1.0)
    args.skin_strength = min(max(args.skin_strength, 0.0), 1.0)
    return args


def put_label(img, text, org, scale):
    """White text on a dark band, readable on any background."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x0, y0, x1, y1 = max(x - 4, 0), max(y - th - 5, 0), min(x + tw + 4, img.shape[1]), min(y + base + 3, img.shape[0])
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_status(img, text):
    scale = max(0.5, img.shape[1] / 1800)
    put_label(img, text, (12, int(30 * scale) + 8), scale)


def draw_palette(img, skin):
    """Skin tone bar at the bottom of the preview. Returns the clickable boxes as (x0, y0, x1, y1, choice)."""
    H, W = img.shape[:2]
    s = max(20, W // 45)
    gap = max(4, s // 5)
    x, y = 12, H - s - 12
    font = max(0.35, s / 60)
    boxes = []
    for idx, (label, color) in [(None, ("N", (110, 110, 110)))] + [(i, (c[0], c[2])) for i, c in enumerate(skin.choices)]:
        if idx == skin.presets:
            x += gap * 2                                 # space between the 10 tones and your own samples
        if x + s > W - 12:
            break
        cv2.rectangle(img, (x, y), (x + s, y + s), color, -1)
        if idx is None:
            cv2.line(img, (x + 4, y + s - 4), (x + s - 4, y + 4), (230, 230, 230), 1, cv2.LINE_AA)
        txt = "N" if idx is None else (label if idx < skin.presets else "U" + str(idx - skin.presets + 1))
        ink = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
        cv2.putText(img, txt, (x + 3, y + s - 4), cv2.FONT_HERSHEY_SIMPLEX, font, ink, 1, cv2.LINE_AA)
        sel = idx == skin.index
        cv2.rectangle(img, (x - 2, y - 2), (x + s + 2, y + s + 2), (255, 255, 255) if sel else (30, 30, 30), 2 if sel else 1)
        boxes.append((x, y, x + s, y + s, idx))
        x += s + gap
    tip = f"skin {skin.label} {skin.strength:.0%}  (-/+)" if skin.index is not None else "skin natural"
    put_label(img, tip, (x + gap, y + s - 4), font)
    return boxes


def load_skins(app, args, skin):
    """Skin samples from the skins folder (U to cycle), and the starting tone from --skin."""
    if os.path.isdir(args.skin_dir):
        for f in sorted(glob.glob(os.path.join(args.skin_dir, "*"))):
            if f.lower().endswith(IMAGE_EXT):
                c = skin_sample(app, f)
                if c is None:
                    log(f"  ! couldn't read skin sample {os.path.basename(f)}")
                else:
                    skin.add(os.path.splitext(os.path.basename(f))[0], c)
        n = len(skin.choices) - skin.presets
        if n:
            log(f"Skin samples: {n} from {args.skin_dir} (press U)")
    want = (args.skin or "").strip()
    if not want:
        return
    if want.isdigit() and 1 <= int(want) <= skin.presets:
        skin.index = int(want) - 1
    elif want.startswith("#") and len(want) == 7:
        skin.index = skin.add(want, swatch_to_camera(hex_to_bgr(want)), hex_to_bgr(want))
    elif os.path.isfile(want):
        c = skin_sample(app, want)
        if c is None:
            sys.exit(f"Couldn't read the skin photo {want}")
        skin.index = skin.add(os.path.splitext(os.path.basename(want))[0], c)
    else:
        sys.exit(f"--skin should be 1-10, a colour like #8d5524, or a photo file. Got: {want}")
    log(f"Skin tone: {skin.label} at {skin.strength:.0%}")


def main(argv=None):
    args = parse_args(argv)
    providers = pick_providers(args.cpu)
    on_gpu = providers[0] != "CPUExecutionProvider"
    log("Running on:", providers[0].replace("ExecutionProvider", ""))

    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=providers, allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.5)
    sources = build_source(app, args.faces, args.pose_match)
    skin = SkinTone(args.skin_strength)
    load_skins(app, args, skin)

    swap_file = swapper_path(args, providers)
    swapper = Swapper(swap_file, providers, sources)
    log("Swapper:", os.path.basename(swap_file))
    name = args.enhancer if args.enhancer != "auto" else ("gfpgan" if on_gpu else "gpen256")
    enhancer = None if name == "off" else Enhancer(name, providers, args.blend)
    if enhancer:
        log(f"Enhancer: {name} at {enhancer.blend:.0%}" + ("" if on_gpu else " (slow on CPU: press E to turn it off)"))
    tracker = FaceTracker(app.det_model, args)

    log("Warming up the models...")                      # first GPU runs are slow; get them out of the way
    dummy = np.full((args.height, args.width, 3), 128, np.uint8)
    kps = TEMPLATES["arcface_128"] * min(args.height, args.width) * 0.5 + (args.width / 4, args.height / 4)
    tracker._run(dummy, None, None, (args.det_size, args.det_size))
    tracker._run(dummy[:args.track_size, :args.track_size], None, None, (args.track_size, args.track_size))
    swapper.swap(dummy, kps.astype(np.float32))
    if enhancer:
        enhancer.enhance(dummy, kps.astype(np.float32))

    cam = Camera(args.camera, args.width, args.height)
    state = {"swap": True, "enhance": enhancer is not None, "debug": False}
    stop, errors = threading.Event(), []
    q_det, q_swap = queue.Queue(maxsize=1), queue.Queue(maxsize=1)

    def put(q, item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def get(q):
        while not stop.is_set():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                pass
        return None

    def guarded(fn):
        def run():
            try:
                fn()
            except Exception as e:
                errors.append(e)
                stop.set()
        return run

    def detect_stage():                                   # thread 1: find and track the face
        while not stop.is_set():
            frame, t = cam.read()
            if frame is not None:
                put(q_det, (frame, tracker.step(frame, t)))

    def swap_stage():                                     # thread 2: swap
        while not stop.is_set():
            item = get(q_det)
            if item is None:
                break
            frame, track = item
            photo = None
            if track is not None and state["swap"] and track.alpha > 0.01:
                fake, photo = swapper.swap(frame, track.kps, track.alpha)
                skin.measure(fake)
                skin.apply(frame, track.kps, track.size, track.alpha)
            put(q_swap, (frame, track, photo))

    threads = [threading.Thread(target=guarded(f), daemon=True) for f in (detect_stage, swap_stage)]
    for th in threads:
        th.start()

    win = "Live face swap (Q to quit)"
    preview = args.preview
    boxes = []

    def on_mouse(event, x, y, flags, param):              # click a colour in the bar to pick it
        if event == cv2.EVENT_LBUTTONDOWN:
            for x0, y0, x1, y1, idx in boxes:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    skin.index = idx
                    log(f"Skin tone: {skin.label}")

    if preview:
        log(KEYS)
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(win, args.width, args.height)
        try:
            cv2.setMouseCallback(win, on_mouse)
        except cv2.error:
            log("Clicking the colour bar isn't available here; use the number keys 1-0 instead.")
    fps, count, total, t0, t_start = 0.0, 0, 0, time.monotonic(), time.monotonic()
    try:
        while not stop.is_set():                          # main thread: enhance and show
            item = get(q_swap)
            if item is None:
                break
            frame, track, photo = item
            if (track is not None and state["swap"] and state["enhance"] and enhancer is not None
                    and track.alpha > 0.01):
                enhancer.enhance(frame, track.kps, track.alpha)
            count, total = count + 1, total + 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                fps, count, t0 = count / (now - t0), 0, now
                if not preview:
                    log(f"{fps:.1f} FPS" + (f" ({track.mode})" if track else " (no face)"))
            if args.max_frames and total >= args.max_frames:
                break
            if not preview:
                continue

            if state["debug"] and track is not None:
                for x, y in track.kps:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1, cv2.LINE_AA)
                yaw, pitch = head_pose(track.kps)
                x, y = track.kps.min(0)
                cv2.putText(frame, f"yaw {yaw:+.2f} pitch {pitch:+.2f}", (int(x), int(y) - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            view = cv2.flip(frame, 1) if args.mirror else frame
            enh = (f"{enhancer.name} {enhancer.blend:.0%}" if state["enhance"] else "off") if enhancer else "off"
            face = f"{track.mode}" if track is not None else "looking for a face"
            pic = f" | photo {sources.names[photo]}" if photo is not None and len(sources.names) > 1 else ""
            draw_status(view, f"{fps:4.1f} FPS | swap {'on' if state['swap'] else 'off'}{pic} | enhancer {enh} | {face}")
            boxes = draw_palette(view, skin)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("0") <= key <= ord("9"):
                skin.index = (key - ord("1")) % 10           # 1-9 -> tones 1-9, 0 -> tone 10
                log(f"Skin tone: {skin.label}")
            elif key == ord("u"):
                if skin.next_sample():
                    log(f"Skin tone: {skin.label}")
                else:
                    log(f"No skin samples. Put photos of the skin you want in {args.skin_dir} and restart.")
            elif key == ord("n"):
                skin.index = None
                log("Skin tone: natural")
            elif key in (ord("-"), ord("_"), ord("+"), ord("=")):
                step = -0.1 if key in (ord("-"), ord("_")) else 0.1
                skin.strength = round(min(1.0, max(0.0, skin.strength + step)), 2)
            elif key == ord("s"):
                state["swap"] = not state["swap"]
            elif key == ord("d"):
                state["debug"] = not state["debug"]
            elif key == ord("e"):
                if enhancer is None:
                    log("Enhancer is off. Start with --enhancer gfpgan (or gpen256) to use it.")
                else:
                    state["enhance"] = not state["enhance"]
            elif key in (ord("["), ord("]")) and enhancer is not None:
                step = 0.1 if key == ord("]") else -0.1
                enhancer.blend = round(min(1.0, max(0.0, enhancer.blend + step)), 2)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for th in threads:
            th.join(timeout=2)
        cam.release()
        if preview:
            cv2.destroyAllWindows()
    if errors:
        raise errors[0]
    elapsed = time.monotonic() - t_start
    log(f"Done: {total} frames, {total / max(elapsed, 1e-6):.1f} FPS on average")


if __name__ == "__main__":
    main()
