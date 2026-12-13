#!/usr/bin/env python3
"""
Live Face Swap - virtual camera for Linux (Kali, Debian, Ubuntu).

Reads your real webcam, puts the face from a photo onto yours in real time,
and sends the result to a virtual camera called "Live Face Swap". Browsers,
webcam test sites, Zoom, Meet, Discord and OBS can pick it like any other
camera. Your plain webcam picture is also sent to "Original Webcam", so other
apps can keep using your camera while the swap is running.

Start it with ./livecam.sh, which creates the virtual cameras first.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'models', 'face_landmarker.task')
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/1/face_landmarker.task')
VIRTUAL_LABELS = ('Live Face Swap', 'Original Webcam')
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')

N = 468
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
EYE_R = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
EYE_L = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]

KEYS = """Keys (click the preview window first):
  N / P    next / previous face photo
  R        reload the faces folder
  S        swap 2 people in the picture
  M        keep my mouth on / off
  E        keep my eyes on / off
  + / -    more / less skin match
  Space    pause the swap (send your real face)
  Q / Esc  quit"""


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- tracker
def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    log('Downloading the face model (about 4 MB)...')
    tmp = MODEL_PATH + '.part'
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, MODEL_PATH)


class Tracker:
    """MediaPipe Face Landmarker: 468 3D points per face, in pixel units."""

    def __init__(self, num_faces):
        ensure_model()
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        def make(mode, n):
            return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH), running_mode=mode, num_faces=n,
                min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5))

        self.mp = mp
        self.live = make(vision.RunningMode.VIDEO, num_faces)
        self.photo = make(vision.RunningMode.IMAGE, 4)
        self.t0 = time.monotonic()
        self.ts = -1

    def _image(self, bgr):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)

    @staticmethod
    def _points(result, w, h):
        faces = []
        for lms in result.face_landmarks:
            if len(lms) >= N:
                faces.append(np.array([(p.x * w - 0.5, p.y * h - 0.5, p.z * w) for p in lms[:N]], np.float32))
        return faces

    def detect_photo(self, bgr):
        h, w = bgr.shape[:2]
        return self._points(self.photo.detect(self._image(bgr)), w, h)

    def detect_live(self, bgr):
        self.ts = max(int((time.monotonic() - self.t0) * 1000), self.ts + 1)
        h, w = bgr.shape[:2]
        return self._points(self.live.detect_for_video(self._image(bgr), self.ts), w, h)

    def close(self):
        self.live.close()
        self.photo.close()


# --------------------------------------------------------------------------- geometry
def poly(P, ring):
    return P[ring, :2].astype(np.float32).reshape(-1, 1, 2)


def triangulate(P):
    """Delaunay triangles over the 468 face points, as index triples."""
    x0, y0 = np.floor(P.min(0)) - 10
    x1, y1 = np.ceil(P.max(0)) + 10
    sub = cv2.Subdiv2D((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    for x, y in P:
        sub.insert((float(x), float(y)))
    T = sub.getTriangleList().reshape(-1, 3, 2)
    T = T[((T[..., 0] >= x0) & (T[..., 0] <= x1) & (T[..., 1] >= y0) & (T[..., 1] <= y1)).all(1)]
    idx = ((T.reshape(-1, 1, 2) - P[None]) ** 2).sum(-1).argmin(1).reshape(-1, 3)
    idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])]
    return np.unique(np.sort(idx, 1), axis=0)


def build_topology(P):
    """Split the mesh into face, mouth-opening and eye-opening triangles."""
    P = P[:, :2].astype(np.float32)
    W = float(np.linalg.norm(P[454] - P[234])) or 1.0
    holes = [(set(MOUTH), MOUTH), (set(EYE_R), EYE_R), (set(EYE_L), EYE_L)]
    is_open = [cv2.contourArea(poly(P, ring)) > W * W * 0.002 for _, ring in holes]
    oval = poly(P, OVAL)
    base, mouth, eyes = [], [], []
    for t in triangulate(P):
        cx, cy = (float(v) for v in P[t].mean(0))
        if cv2.pointPolygonTest(oval, (cx, cy), False) < 0:
            continue

        def hole(i):
            s, ring = holes[i]
            return all(int(v) in s for v in t) and (
                not is_open[i] or cv2.pointPolygonTest(poly(P, ring), (cx, cy), False) >= 0)

        (mouth if hole(0) else eyes if hole(1) or hole(2) else base).append(t)
    arr = lambda L: np.array(L, np.int32).reshape(-1, 3)
    return {'P': P, 'W': W, 'base': arr(base), 'mouth': arr(mouth), 'eyes': arr(eyes)}


def vertex_alpha(topo, feather):
    """1 inside the face, fading to 0 at the face outline."""
    P, W = topo['P'], topo['W']
    a = P[OVAL]
    ab = np.roll(a, -1, axis=0) - a
    ap = P[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-6), 0, 1)
    d = np.linalg.norm(ap - t[..., None] * ab, axis=-1).min(1)
    s = np.clip(d / W / max(feather, 0.01), 0, 1)
    K = s * s * (3 - 2 * s)
    K[OVAL] = 0
    return K.astype(np.float32)


def sample_colors(img, P):
    """Blurred colour (0..1) at each face point, measured relative to the face size."""
    h, w = img.shape[:2]
    x0, y0 = P[:, :2].min(0)
    x1, y1 = P[:, :2].max(0)
    pw, ph = (x1 - x0) * 0.15, (y1 - y0) * 0.15
    x0, y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
    x1, y1 = int(min(w, x1 + pw)), int(min(h, y1 + ph))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.full((N, 3), 0.5, np.float32)
    small = cv2.resize(img[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_AREA)
    small = cv2.blur(small, (3, 3)).astype(np.float32) / 255
    mx = ((P[:, 0] - x0) / (x1 - x0) * 32 - 0.5).astype(np.float32).reshape(-1, 1)
    my = ((P[:, 1] - y0) / (y1 - y0) * 32 - 0.5).astype(np.float32).reshape(-1, 1)
    return cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(N, 3)


def color_gains(dst, src, match, prev):
    g = np.clip((dst + 0.03) / (src + 0.03), 0.4, 2.2)
    g = 1 + (g - 1) * match
    if prev is not None:
        g = prev + (g - prev) * 0.35
    return g.astype(np.float32)


def smooth(cur, prev, base=0.6):
    """Light jitter filter. base=1 turns it off (used when frames are slow, so the face never trails)."""
    if prev is None or base >= 1:
        return cur
    W = float(np.linalg.norm(cur[454, :2] - cur[234, :2])) or 1.0
    a = min(1.0, base + float(np.linalg.norm(cur[1, :2] - prev[1, :2])) / W * 20)
    return prev + (cur - prev) * a


def swap_face(out, src_img, S, T, tris, K, G, strength):
    """Warp src_img's face (points S) onto out at points T, triangle by triangle."""
    h, w = out.shape[:2]
    ov = T[OVAL, :2]
    x0, y0 = (int(v) for v in np.floor(ov.min(0)) - 1)
    x1, y1 = (int(v) for v in np.ceil(ov.max(0)) + 2)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 8 or y1 - y0 < 8 or not len(tris):
        return
    tr = tris[np.argsort(-T[tris, 2].mean(1))]          # far triangles first, near ones on top
    pts = np.round((T[tr, :2] - (x0, y0)) * 16).astype(np.int32)
    ids = np.full((y1 - y0, x1 - x0), -1, np.int32)
    for k in range(len(tr)):
        cv2.fillConvexPoly(ids, pts[k], k, cv2.LINE_8, 4)
    ys, xs = np.nonzero(ids >= 0)
    if not len(xs):
        return
    k = ids[ys, xs]
    t0 = T[tr[:, 0], :2]
    e1 = T[tr[:, 1], :2] - t0
    e2 = T[tr[:, 2], :2] - t0
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    det = np.where(np.abs(det) < 1e-6, 1e-6, det)
    dx = xs + x0 - t0[k, 0]
    dy = ys + y0 - t0[k, 1]
    l1 = (dx * e2[k, 1] - dy * e2[k, 0]) / det[k]
    l2 = (dy * e1[k, 0] - dx * e1[k, 1]) / det[k]
    l0 = 1 - l1 - l2
    v = tr[k]
    bary = lambda A: A[v[:, 0]] * l0[:, None] + A[v[:, 1]] * l1[:, None] + A[v[:, 2]] * l2[:, None]
    src_xy = bary(S[:, :2])
    alpha = np.clip(bary(K[:, None])[:, 0] * strength, 0, 1)[:, None]
    gain = bary(G)
    mapx = np.full(ids.shape, -1, np.float32)
    mapy = np.full(ids.shape, -1, np.float32)
    mapx[ys, xs] = src_xy[:, 0]
    mapy[ys, xs] = src_xy[:, 1]
    warped = cv2.remap(src_img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    face = warped[ys, xs].astype(np.float32) * gain
    roi = out[y0:y1, x0:x1]
    base = roi[ys, xs].astype(np.float32)
    roi[ys, xs] = np.clip(base + (face - base) * alpha, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- photos
class Face:
    def __init__(self, name, img, P):
        self.name, self.img, self.P = name, img, P
        self.cols = sample_colors(img, P)


def load_faces(path, tracker):
    if os.path.isfile(path):
        files = [path]
    else:
        files = sorted(f for f in glob.glob(os.path.join(path, '*')) if f.lower().endswith(IMAGE_EXT))
    faces = []
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None:
            log(f'  ! Could not read {os.path.basename(f)}, skipping')
            continue
        s = min(1.0, 1280 / max(img.shape[:2]))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        found = tracker.detect_photo(img)
        if not found:
            log(f'  ! No face found in {os.path.basename(f)}, skipping')
            continue
        faces.append(Face(os.path.basename(f), img, max(found, key=lambda a: np.ptp(a[:, 0]))))
    return faces


# --------------------------------------------------------------------------- devices
def device_name(dev):
    try:
        with open(f'/sys/class/video4linux/{os.path.basename(dev)}/name') as fh:
            return fh.read().strip()
    except OSError:
        return ''


def find_camera(skip):
    devs = sorted(glob.glob('/dev/video*'), key=lambda d: int(re.sub(r'\D', '', d) or 0))
    for d in devs:
        name = device_name(d)
        low = name.lower()
        if d in skip or name in VIRTUAL_LABELS or any(x in low for x in ('loopback', 'dummy', 'obs')):
            continue
        cap = cv2.VideoCapture(d, cv2.CAP_V4L2)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return d
    return None


def open_camera(spec, width, height, fps, skip):
    if spec is None:
        spec = find_camera(skip)
        if spec is None:
            sys.exit('No webcam found. Plug one in (or pass it through to your VM) and check: ls /dev/video*')
    if isinstance(spec, str) and spec.isdigit():
        spec = int(spec)
    is_file = isinstance(spec, str) and os.path.isfile(spec)
    cap = cv2.VideoCapture(spec) if is_file else cv2.VideoCapture(spec, cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit(f"Couldn't open the camera {spec}. Close other apps using it, or pick one with --camera.")
    if not is_file:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap, spec, is_file


class VirtualCamera:
    """Sends BGR frames to a v4l2loopback device through ffmpeg."""

    def __init__(self, device, w, h, fps):
        ff = shutil.which('ffmpeg')
        if not ff:
            sys.exit('ffmpeg is needed: sudo apt install ffmpeg')
        if not os.path.exists(device):
            sys.exit(f'{device} does not exist. Start with ./livecam.sh, which creates the virtual cameras.')
        self.device = device
        self.p = subprocess.Popen(
            [ff, '-hide_banner', '-loglevel', 'error', '-nostdin',
             '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
             '-f', 'v4l2', '-pix_fmt', 'yuv420p', device],
            stdin=subprocess.PIPE)

    def send(self, frame):
        if self.p.poll() is not None:
            return False
        try:
            self.p.stdin.write(frame.tobytes())
            self.p.stdin.flush()
            return True
        except (BrokenPipeError, ValueError, OSError):
            return False

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


# --------------------------------------------------------------------------- main
def parse_args(argv):
    ap = argparse.ArgumentParser(description='Live Face Swap virtual camera for Linux.',
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=KEYS)
    ap.add_argument('--faces', default=os.path.join(HERE, 'faces'),
                    help='a face photo, or a folder of photos (default: the faces folder)')
    ap.add_argument('--camera', help='your real webcam: /dev/video0, 0, or a video file (default: first webcam found)')
    ap.add_argument('--device', default='/dev/video10', help='virtual camera that gets the swap (default: /dev/video10)')
    ap.add_argument('--share-device', default='/dev/video11',
                    help="virtual camera that gets your plain webcam picture; use '' to turn off (default: /dev/video11)")
    ap.add_argument('--width', type=int, default=640, help='camera width (default 640; use 1280 for a sharper picture on fast computers)')
    ap.add_argument('--height', type=int, default=480, help='camera height (default 480; use 720 with --width 1280)')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--max-faces', type=int, default=1, choices=range(1, 5), help='how many people get the photo (1-4)')
    ap.add_argument('--pair', action='store_true', help='start in swap-2-people mode')
    ap.add_argument('--match', type=float, default=0.8, help='skin match, 0 to 1 (default 0.8)')
    ap.add_argument('--feather', type=float, default=0.14, help='edge blend, 0.02 to 0.3 (default 0.14)')
    ap.add_argument('--strength', type=float, default=1.0, help='swap strength, 0 to 1 (default 1)')
    ap.add_argument('--keep-eyes', action='store_true', help='let your real eyes show through')
    ap.add_argument('--no-keep-mouth', dest='keep_mouth', action='store_false',
                    help="cover your mouth too (by default your real mouth shows when you talk)")
    ap.add_argument('--mirror', action='store_true', help='mirror the virtual camera picture')
    ap.add_argument('--no-preview', dest='preview', action='store_false', help="don't open the preview window")
    ap.add_argument('--max-frames', type=int, default=0, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv=None, tracker_cls=Tracker, sink_cls=VirtualCamera):
    args = parse_args(argv)
    log('Live Face Swap - virtual camera')
    tracker = tracker_cls(max(2, args.max_faces))

    faces = []
    if os.path.exists(args.faces):
        log(f'Loading face photos from {args.faces}')
        faces = load_faces(args.faces, tracker)
    if not faces and not args.pair:
        sys.exit(f'No usable face photos found in {args.faces}.\n'
                 'Put one or more clear, front-facing photos (jpg or png) there, then run this again.\n'
                 'Or start with --pair to swap two people in front of the camera.')
    log(f'  {len(faces)} face(s) ready' + (': ' + ', '.join(f.name for f in faces) if faces else ''))

    skip = {d for d in (args.device, args.share_device) if d}
    cap, cam_spec, is_file = open_camera(args.camera, args.width, args.height, args.fps, skip)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"The camera {cam_spec} didn't send a picture. Close other apps using it and try again.")
    h, w = frame.shape[:2]
    log(f'Real webcam: {cam_spec} {device_name(str(cam_spec)) if not is_file else ""} {w}x{h}')

    cam = sink_cls(args.device, w, h, args.fps)
    log(f"Virtual camera ready: '{device_name(args.device) or 'Live Face Swap'}' on {args.device}")
    share = None
    if args.share_device and os.path.exists(args.share_device):
        share = sink_cls(args.share_device, w, h, args.fps)
        log(f"Your plain webcam is shared as '{device_name(args.share_device) or 'Original Webcam'}' "
            f'on {args.share_device}, so other apps can still use it')
    log('Pick "Live Face Swap" as the camera in your browser or app (refresh the page if it was already open).')
    if args.preview:
        log(KEYS)
    log('Press Ctrl+C in this terminal to stop.')

    st = {'idx': 0, 'pair': args.pair or not faces, 'bypass': False, 'mouth': args.keep_mouth,
          'eyes': args.keep_eyes, 'match': args.match}
    topo, K, prev, prevG, cols, t_last = None, None, [], {}, {}, 0.0

    def use_face(i):
        nonlocal topo, K, prevG
        st['idx'] = i % len(faces)
        topo = build_topology(faces[st['idx']].P)
        K = vertex_alpha(topo, args.feather)
        prevG = {}
        log(f"Face: {faces[st['idx']].name}")

    def triangles():
        parts = [topo['base']]
        if not st['mouth']:
            parts.append(topo['mouth'])
        if not st['eyes']:
            parts.append(topo['eyes'])
        return np.concatenate(parts)

    if faces:
        use_face(0)
    win = 'Live Face Swap - preview'
    preview = args.preview
    frames, t_fps, fps, n = 0, time.monotonic(), 0.0, 0
    period = 1.0 / max(1, args.fps)
    try:
        while True:
            t_frame = time.monotonic()
            if n:
                ok, frame = cap.read()
                if not ok and is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    log('The webcam stopped sending pictures.')
                    break
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
            n += 1
            if share:
                share.send(frame)

            found = sorted(tracker.detect_live(frame), key=lambda a: a[1, 0])
            if len(found) != len(prev):
                prev, prevG, cols = [None] * len(found), {}, {}
            base = 1.0 if t_frame - t_last > 0.07 else 0.6
            t_last = t_frame
            live = [smooth(f, p, base) for f, p in zip(found, prev)]
            prev = live

            def colors(i):
                # skin colour changes slowly: measure every third frame, reuse in between
                if i not in cols or n % 3 == 0:
                    cols[i] = sample_colors(frame, live[i])
                return cols[i]

            out = frame.copy()
            if not st['bypass'] and live:
                if topo is None:
                    topo = build_topology(live[0])
                    K = vertex_alpha(topo, args.feather)
                tris = triangles()
                if st['pair']:
                    if len(live) >= 2:
                        c0, c1 = colors(0), colors(1)
                        for i, (dst, src, cd, cs) in enumerate(((live[0], live[1], c0, c1), (live[1], live[0], c1, c0))):
                            prevG[i] = color_gains(cd, cs, st['match'], prevG.get(i))
                            swap_face(out, frame, src, dst, tris, K, prevG[i], args.strength)
                else:
                    face = faces[st['idx']]
                    for i, f in enumerate(live[:args.max_faces]):
                        prevG[i] = color_gains(colors(i), face.cols, st['match'], prevG.get(i))
                        swap_face(out, face.img, face.P, f, tris, K, prevG[i], args.strength)

            if not cam.send(cv2.flip(out, 1) if args.mirror else out):
                log(f'The virtual camera {args.device} stopped. Run ./livecam.sh again.')
                break

            frames += 1
            now = time.monotonic()
            if now - t_fps >= 1:
                fps, frames, t_fps = frames / (now - t_fps), 0, now

            if preview:
                view = cv2.flip(out, 1)
                status = 'PAUSED (space)' if st['bypass'] else (
                    'Swap 2 people' if st['pair'] else f"Face: {faces[st['idx']].name}")
                if not live:
                    status += ' | looking for a face...'
                elif st['pair'] and len(live) < 2:
                    status += ' | needs 2 faces'
                text = f"{fps:4.0f} fps | {status} | mouth {'mine' if st['mouth'] else 'photo'} | " \
                       f"eyes {'mine' if st['eyes'] else 'photo'} | match {st['match']:.0%}"
                scale = max(0.5, w / 1600)
                cv2.putText(view, text, (12, int(32 * scale) + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(view, text, (12, int(32 * scale) + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
                try:
                    cv2.imshow(win, view)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    log('No screen for the preview window; carrying on without it.')
                    preview, key = False, 255
                if key in (ord('q'), 27):
                    break
                if key in (ord('n'), ord('p')) and faces:
                    st['pair'] = False
                    use_face(st['idx'] + (1 if key == ord('n') else -1))
                elif key == ord('r'):
                    new = load_faces(args.faces, tracker) if os.path.exists(args.faces) else []
                    if new:
                        faces = new
                        use_face(0)
                        log(f'Reloaded {len(faces)} face(s)')
                    else:
                        log('No usable photos in the faces folder')
                elif key == ord('s'):
                    st['pair'] = not st['pair'] or not faces
                    prevG = {}
                elif key == ord('m'):
                    st['mouth'] = not st['mouth']
                elif key == ord('e'):
                    st['eyes'] = not st['eyes']
                elif key in (ord('+'), ord('=')):
                    st['match'] = min(1.0, st['match'] + 0.1)
                elif key in (ord('-'), ord('_')):
                    st['match'] = max(0.0, st['match'] - 0.1)
                elif key == ord(' '):
                    st['bypass'] = not st['bypass']

            if is_file:
                time.sleep(max(0.0, period - (time.monotonic() - t_frame)))
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        log('Stopping...')
        cap.release()
        cam.close()
        if share:
            share.close()
        tracker.close()
        if preview:
            cv2.destroyAllWindows()
    return out


if __name__ == '__main__':
    main()
