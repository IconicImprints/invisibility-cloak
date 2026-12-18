"""Live red-felt invisibility using a clean background and HSV chroma key."""
import argparse
from collections import deque
import math
import sys
import time

import cv2
import numpy as np

WINDOW = "Invisibility Cloak"
MASK = "Cloth mask"
MINT = (185, 255, 65)
WHITE = (245, 247, 250)
DARK = (25, 20, 18)


def cloth_alpha(frame):
    """Detect strong red, clean the mask, and soften its edges for blending."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Red wraps around the ends of OpenCV's 0–179 hue range.
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 200, 25), (3, 255, 255)),
                         cv2.inRange(hsv, (175, 200, 25), (179, 255, 255)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    alpha = mask.astype(np.float32) / 255
    return cv2.GaussianBlur(alpha, (5, 5), 0)


def face_alpha(frame, detector):
    """Detect faces and return a soft alpha mask covering each one."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                      minSize=(60, 60))
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for x, y, w, h in faces:
        cv2.ellipse(mask, (x + w // 2, y + int(h * 0.45)),
                    (int(w * 0.75), int(h * 0.9)), 0, 0, 360, 255, -1)
    alpha = mask.astype(np.float32) / 255
    return cv2.GaussianBlur(alpha, (21, 21), 0)


def track_alpha(shape, bbox):
    """Soft alpha mask covering a tracked box, plus ellipse params for the outline."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    x, y, bw, bh = (int(v) for v in bbox)
    center = (x + bw // 2, y + int(bh * 0.45))
    axes = (int(bw * 0.75), int(bh * 0.9))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    alpha = mask.astype(np.float32) / 255
    return cv2.GaussianBlur(alpha, (21, 21), 0), center, axes


def polygon_samples(points, step=14):
    """Dense ordered points along a closed polygon's edges for tracking."""
    out = []
    n = len(points)
    for i in range(n):
        ax, ay = points[i]
        bx, by = points[(i + 1) % n]
        dist = math.hypot(bx - ax, by - ay)
        parts = max(1, int(dist // step))
        for j in range(parts):
            t = j / parts
            out.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    return out


def outline_alpha(shape, points):
    """Soft alpha mask filling a tracked polygon outline."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    arr = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [arr], 255)
    cv2.polylines(mask, [arr], True, 255, 3)
    return cv2.GaussianBlur(mask.astype(np.float32) / 255, (15, 15), 0)


def make_tracker():
    """Best available OpenCV object tracker, best quality first."""
    for name in ("CSRT", "KCF", "MOSSE", "MIL"):
        factory = getattr(cv2, f"Tracker{name}_create", None)
        if factory is not None:
            return factory()
    raise RuntimeError("No OpenCV tracker available in this build.")


def composite(frame, background, alpha):
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    a = alpha[..., None]
    return np.clip(
        frame * (1 - a) + background * a, 0, 255
    ).astype(np.uint8)


class BackgroundCapture:
    """Bounded capture, driven by frame timestamps without blocking the camera."""
    def __init__(self, countdown=7.0, samples=20):
        self.countdown = countdown
        self.samples = samples
        self.deadline = None
        self.frames = deque(maxlen=samples)
        self.background = None

    @property
    def active(self):
        return self.deadline is not None

    def start(self, now):
        self.deadline = now + self.countdown
        self.frames.clear()

    def update(self, frame, now):
        if not self.active or now < self.deadline:
            return False
        if self.frames and self.frames[0].shape != frame.shape:
            self.frames.clear()
        self.frames.append(frame.copy())
        if len(self.frames) < self.samples:
            return False
        self.background = np.median(np.stack(self.frames), axis=0).astype(np.uint8)
        self.deadline = None
        self.frames.clear()
        return True

    def message(self, now):
        if not self.active:
            return ""
        remaining = self.deadline - now
        if remaining > 0:
            return f"STEP OUT OF FRAME  /  {math.ceil(remaining)}"
        return f"KEEP ROOM EMPTY  /  {len(self.frames)}/{self.samples}"


def chip(frame, text, x, y, scale=0.5, color=MINT):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x, y = max(0, int(x)), max(0, int(y))
    roi = frame[y:min(y + h, frame.shape[0]), x:min(x + w, frame.shape[1])]
    if not roi.size:
        return
    cv2.addWeighted(roi, 0.18, np.full_like(roi, DARK), 0.82, 0, dst=roi)
    cv2.line(frame, (x, y), (x, y + roi.shape[0] - 1), color, 3)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, 1, cv2.LINE_AA)


def visible(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def camera_help(index):
    return (f"Cannot read camera {index}. Close other camera apps or try --camera 1.\n"
            "On macOS, enable Camera access for the launching app in System Settings > "
            "Privacy & Security > Camera, then restart that app.")


def self_test():
    frame = np.full((120, 160, 3), (35, 25, 20), dtype=np.uint8)
    frame[30:90, 40:120] = (0, 0, 220)
    background = np.full_like(frame, (140, 70, 30))
    alpha = cloth_alpha(frame)
    result = composite(frame, background, alpha)
    if not (np.array_equal(result[60, 80], background[60, 80]) and
            np.array_equal(result[5, 5], frame[5, 5])):
        raise RuntimeError("Synthetic cloak check failed.")
    print("PASS: red detection and background compositing; no camera opened.")


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--countdown", type=float, default=7, help="seconds to leave the frame")
    parser.add_argument("--samples", type=int, default=20, help="background frames to combine")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--detect", choices=("draw", "track", "face", "cloth"),
                        default="draw",
                        help="what to hide: draw outline (default), select+track, "
                             "auto face, or red cloth")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.width < 160 or args.height < 120:
        parser.error("camera dimensions must be at least 160 x 120")
    if not math.isfinite(args.countdown) or not 0 <= args.countdown <= 60:
        parser.error("countdown must be between 0 and 60 seconds")
    if not 1 <= args.samples <= 60:
        parser.error("samples must be between 1 and 60")
    camera = None
    try:
        if args.self_test:
            self_test()
            return 0
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        camera = cv2.VideoCapture(args.camera, backend)
        if not camera.isOpened():
            raise RuntimeError(camera_help(args.camera))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        detector = None
        if args.detect == "face":
            cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            detector = cv2.CascadeClassifier(cascade)
            if detector.empty():
                raise RuntimeError(f"Face detector not found: {cascade}")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, args.width, args.height)
        draw_state = {"points": [], "phase": "select", "clicks": []}

        def on_mouse(event, x, y, flags, param):
            if (args.detect == "draw" and draw_state["phase"] == "select"
                    and event == cv2.EVENT_LBUTTONDOWN):
                draw_state["clicks"].append((x, y))

        cv2.setMouseCallback(WINDOW, on_mouse)
        capture = BackgroundCapture(args.countdown, args.samples)
        show_mask = False
        first_frame = True
        tracker = None
        selection_offered = False
        track_lost = False
        outline = None
        draw_samples = None
        draw_prev_gray = None
        draw_outline = None
        previous, fps = time.perf_counter(), 0.0
        if args.detect == "draw":
            print("Automatic setup: step out of frame until READY appears. "
                  "Then click points around your face and press Enter to close "
                  "the outline.")
        elif args.detect == "track":
            print("Automatic setup: step out of frame until READY appears. "
                  "Then drag a box around your face to start tracking.")
        else:
            target = "your face" if args.detect == "face" else "the cloth"
            print(f"Automatic setup: step out of frame until READY appears. "
                  f"Then return and show {target}.")
        print("B: recapture background | M: mask | R: reselect (track mode) | Q/Esc: quit")
        while True:
            ok, original = camera.read()
            if not ok or original is None:
                raise RuntimeError(camera_help(args.camera))
            # Bound processing and background memory even if a camera returns 4K.
            ratio = min(1.0, 1280 / original.shape[1], 720 / original.shape[0])
            if ratio < 1:
                original = cv2.resize(original, (max(1, round(original.shape[1] * ratio)),
                                                max(1, round(original.shape[0] * ratio))))
            frame = original if args.no_mirror else cv2.flip(original, 1)
            now = time.perf_counter()
            if first_frame:
                capture.start(now)
                first_frame = False
            if capture.background is not None and capture.background.shape != frame.shape:
                capture.background = None
                capture.start(now)
            capture.update(frame, now)
            outline = None
            draw_outline = None
            if args.detect == "draw":
                ready = capture.background is not None and not capture.active
                alpha = np.zeros(frame.shape[:2], dtype=np.float32)
                if ready and draw_state["phase"] == "select":
                    fh, fw = frame.shape[:2]
                    try:
                        rx, ry, rw, rh = cv2.getWindowImageRect(WINDOW)
                    except cv2.error:
                        rx, ry, rw, rh = 0, 0, fw, fh
                    for mx, my in draw_state["clicks"]:
                        if rw > 0 and rh > 0:
                            ix = int(round((mx - rx) * fw / rw))
                            iy = int(round((my - ry) * fh / rh))
                            if 0 <= ix < fw and 0 <= iy < fh:
                                draw_state["points"].append((ix, iy))
                    draw_state["clicks"].clear()
                elif (ready and draw_state["phase"] == "tracking"
                      and draw_samples is not None):
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if draw_prev_gray is None or draw_prev_gray.shape != gray.shape:
                        draw_prev_gray = gray
                    else:
                        p1, status, _ = cv2.calcOpticalFlowPyrLK(
                            draw_prev_gray, gray,
                            np.asarray(draw_samples, dtype=np.float32)
                            .reshape(-1, 1, 2), None)
                        pts = p1.reshape(-1, 2)[status.ravel() == 1]
                        inside = ((pts[:, 0] >= 0) & (pts[:, 0] < gray.shape[1])
                                  & (pts[:, 1] >= 0) & (pts[:, 1] < gray.shape[0]))
                        pts = pts[inside]
                        if len(pts) >= 3:
                            draw_samples = pts
                            alpha = outline_alpha(frame.shape, pts)
                            draw_outline = pts
                            track_lost = False
                        else:
                            track_lost = True
                        draw_prev_gray = gray
            elif args.detect == "track":
                ready = capture.background is not None and not capture.active
                if ready and tracker is None and not selection_offered:
                    selection_offered = True
                    roi = cv2.selectROI(WINDOW, frame, fromCenter=False,
                                        showCrosshair=True)
                    if roi[2] > 0 and roi[3] > 0:
                        tracker = make_tracker()
                        tracker.init(frame, roi)
                alpha = np.zeros(frame.shape[:2], dtype=np.float32)
                if tracker is not None:
                    ok_track, bbox = tracker.update(frame)
                    if ok_track:
                        track_lost = False
                        alpha, center, axes = track_alpha(frame.shape, bbox)
                        outline = (center, axes)
                    else:
                        track_lost = True
            elif detector is not None:
                alpha = face_alpha(frame, detector)
            else:
                alpha = cloth_alpha(frame)
            output = frame.copy()
            if capture.background is not None and not capture.active:
                output = composite(frame, capture.background, alpha)
            if outline is not None:
                cv2.ellipse(output, outline[0], outline[1], 0, 0, 360,
                            MINT, 2, cv2.LINE_AA)
            if draw_outline is not None:
                cv2.polylines(output, [draw_outline.astype(np.int32)
                                       .reshape(-1, 1, 2)], True, MINT, 2,
                              cv2.LINE_AA)
            if (args.detect == "draw" and draw_state["phase"] == "select"
                    and capture.background is not None and not capture.active):
                pts = draw_state["points"]
                if pts:
                    arr = np.array(pts, dtype=np.int32)
                    if len(pts) > 1:
                        cv2.polylines(output, [arr], False, MINT, 2, cv2.LINE_AA)
                    for px, py in pts:
                        cv2.circle(output, (px, py), 4, WHITE, -1, cv2.LINE_AA)
                        cv2.circle(output, (px, py), 5, MINT, 1, cv2.LINE_AA)
            current = 1 / max(now - previous, 1e-6)
            fps = current if not fps else 0.9 * fps + 0.1 * current
            previous = now
            h, w = frame.shape[:2]
            chip(output, "INVISIBILITY CLOAK", 20, 20)
            chip(output, f"{fps:04.1f} FPS", max(20, w - 145), 20)
            chip(output, "B RECAPTURE   /   M MASK   /   R RESELECT   /   Q EXIT",
                20, h - 48, scale=0.42)
            if capture.active:
                chip(output, capture.message(now), 20, h // 2)
            elif args.detect == "draw":
                if draw_state["phase"] == "select":
                    chip(output, "CLICK POINTS AROUND YOUR FACE - ENTER CLOSES "
                                "- BKSP UNDO", 20, 66)
                elif track_lost:
                    chip(output, "OUTLINE LOST - PRESS R TO REDRAW", 20, 66)
            elif args.detect == "track":
                if tracker is None:
                    chip(output, "READY / DRAG A BOX AROUND YOUR FACE", 20, 66)
                elif track_lost:
                    chip(output, "TRACK LOST - PRESS R TO RESELECT", 20, 66)
            else:
                chip(output, "READY / LOOK AT CAMERA", 20, 66)
            if show_mask:
                if visible(MASK):
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                else:
                    show_mask = False
            cv2.imshow(WINDOW, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or not visible(WINDOW):
                break
            if key in (ord("b"), ord("B")):
                capture.start(time.perf_counter())
            elif (args.detect == "draw" and draw_state["phase"] == "select"
                  and key in (13, 32) and len(draw_state["points"]) >= 3):
                draw_state["phase"] = "tracking"
                draw_samples = polygon_samples(draw_state["points"])
                draw_prev_gray = None
                track_lost = False
            elif (args.detect == "draw" and draw_state["phase"] == "select"
                  and key == 8 and draw_state["points"]):
                draw_state["points"].pop()
            elif key in (ord("r"), ord("R")) and args.detect in ("track", "draw"):
                tracker = None
                selection_offered = False
                draw_state["phase"] = "select"
                draw_state["points"].clear()
                draw_state["clicks"].clear()
                draw_samples = None
                draw_prev_gray = None
                track_lost = False
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
                if show_mask:
                    cv2.namedWindow(MASK, cv2.WINDOW_NORMAL)
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                elif visible(MASK):
                    cv2.destroyWindow(MASK)
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"Invisibility cloak: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())
