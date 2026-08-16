"""
Real-Time Finger Writing System — HUD Edition
==============================================
Draw on screen using just your hand — powered by OpenCV + MediaPipe, wrapped
in a glowing tactical-HUD interface (think: repulsor-blue holographic
overlays, a scanning hand skeleton, and a targeting reticle for a cursor).

GESTURES
--------
  Index finger only up          -> DRAW    (leaves a glowing trail behind the fingertip)
  Fist (all fingers down)        -> STOP    (pen up, nothing happens)
  Open palm (all fingers up)     -> ERASE   (wipes the canvas as you move)
  Index + middle finger up       -> MOUSE MODE
        - move your hand to move the on-screen reticle
        - quickly pinch (bring index & middle tips together) TWICE within
          ~0.6s to "double-tap" / lock-on whatever the reticle is hovering
          (a color swatch, the Eraser tool, Clear, or Save)

KEYBOARD SHORTCUTS (backup, in case gestures misfire)
------------------------------------------------------
  q / ESC  -> quit
  c        -> clear canvas
  s        -> save current drawing

Run:
    python finger_writing.py
"""

import math
import os
import time
import urllib.request
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CAM_WIDTH, CAM_HEIGHT = 1280, 720
HEADER_HEIGHT = 130                 # top HUD panel height (px)
BRUSH_THICKNESS = 8
ERASER_RADIUS = 45
DOUBLE_TAP_WINDOW = 0.6             # seconds allowed between the two pinches
PINCH_THRESHOLD = 40                # px distance between index & middle tip -> "pinched"
SMOOTHENING = 5                     # higher = smoother/slower cursor movement
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_drawings")

# GPU is entirely optional. Set to False to skip the GPU attempt and go
# straight to CPU (e.g. if you know you're not on Linux and don't want the
# console noise from a failed GPU init attempt every launch).
ENABLE_GPU = True

# Modern MediaPipe Tasks model (the old `mp.solutions.hands` API is deprecated
# and currently broken on many installs — see README troubleshooting).
# Downloaded once, automatically, on first run.
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

COLOR_ORDER = ["Red", "Green", "Blue", "Yellow", "Purple"]
COLORS = {
    "Red":    (0, 0, 255),
    "Green":  (0, 200, 0),
    "Blue":   (255, 0, 0),
    "Yellow": (0, 255, 255),
    "Purple": (255, 0, 255),
}

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]

# Fixed 21-point hand skeleton topology (standard MediaPipe hand layout).
# Hardcoded here rather than pulled from `mp.solutions` since that legacy
# module is unreliable on current installs.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]

# ---------------------------------------------------------------------------
# HUD THEME  (BGR tuples — OpenCV's native color order)
# ---------------------------------------------------------------------------
HUD_CYAN      = (255, 210, 20)    # bright repulsor-blue
HUD_CYAN_DIM  = (150, 110, 15)    # dimmer halo/secondary text
HUD_WHITE     = (255, 255, 255)
HUD_AMBER     = (0, 170, 255)     # accent for "armed"/save actions
HUD_RED       = (60, 60, 235)     # alert accent (unused by default, handy if extended)
HUD_PANEL     = (18, 14, 10)      # near-black panel background


# ---------------------------------------------------------------------------
# HAND-LOGIC HELPERS  (pure functions -> easy to unit test without a camera)
# ---------------------------------------------------------------------------
def get_landmark_list(hand_landmarks, w, h):
    """
    hand_landmarks: a list of 21 landmark objects (as returned per-hand by
    the Tasks API's HandLandmarkerResult.hand_landmarks) -> list of (x, y)
    pixel tuples.
    """
    return [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]


def ensure_model_downloaded():
    """Download the hand landmark model once, on first run, if missing."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (one-time, ~10MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")


def fingers_up(lm_list, handedness_label="Right"):
    """
    Return [thumb, index, middle, ring, pinky] as booleans (True = extended).
    Assumes the frame has already been mirrored (cv2.flip(frame, 1)) before
    being handed to MediaPipe, which is what main() does.
    """
    fingers = []

    # Thumb moves sideways, not up/down, so compare x-coordinates instead.
    if handedness_label == "Right":
        fingers.append(lm_list[4][0] < lm_list[3][0])
    else:
        fingers.append(lm_list[4][0] > lm_list[3][0])

    # Other four fingers: extended if tip is above (smaller y) its pip joint.
    for tip, pip in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
        fingers.append(lm_list[tip][1] < lm_list[pip][1])

    return fingers


def classify_gesture(fingers):
    """
    fingers = [thumb, index, middle, ring, pinky] booleans.
    Returns one of: "DRAW", "MOUSE", "ERASE", "STOP", "NONE"
    """
    thumb, index, middle, ring, pinky = fingers

    if index and not middle and not ring and not pinky:
        return "DRAW"
    if index and middle and not ring and not pinky:
        return "MOUSE"
    if index and middle and ring and pinky:
        return "ERASE"
    if not index and not middle and not ring and not pinky:
        return "STOP"
    return "NONE"


def distance(p1, p2):
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


# ---------------------------------------------------------------------------
# HUD RENDER HELPERS
# ---------------------------------------------------------------------------
def draw_corner_brackets(frame, color, margin=18, length=36, thickness=2):
    """Viewfinder-style brackets in each corner of the frame."""
    h, w = frame.shape[:2]
    corners = [
        (margin, margin, 1, 1),                 # top-left
        (w - margin, margin, -1, 1),             # top-right
        (margin, h - margin, 1, -1),             # bottom-left
        (w - margin, h - margin, -1, -1),        # bottom-right
    ]
    for cx, cy, dx, dy in corners:
        cv2.line(frame, (cx, cy), (cx + dx * length, cy), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * length), color, thickness, cv2.LINE_AA)


def draw_hand_skeleton(overlay, lm_list, core_color, halo_color):
    """Glowing tracking skeleton over the detected hand."""
    for a, b in HAND_CONNECTIONS:
        cv2.line(overlay, lm_list[a], lm_list[b], halo_color, 5, cv2.LINE_AA)
    for a, b in HAND_CONNECTIONS:
        cv2.line(overlay, lm_list[a], lm_list[b], core_color, 1, cv2.LINE_AA)
    for idx in FINGER_TIPS:
        cv2.circle(overlay, lm_list[idx], 8, halo_color, -1, cv2.LINE_AA)
        cv2.circle(overlay, lm_list[idx], 4, core_color, -1, cv2.LINE_AA)
    # small joint dots for the "scanned" look
    for i, p in enumerate(lm_list):
        if i not in FINGER_TIPS:
            cv2.circle(overlay, p, 2, core_color, -1, cv2.LINE_AA)


def draw_reticle(overlay, center, color, radius=24, rotation_deg=0.0, locked=False):
    """Rotating targeting reticle used as the mouse-mode cursor."""
    cv2.circle(overlay, center, radius, color, 2, cv2.LINE_AA)
    cv2.circle(overlay, center, 2, color, -1, cv2.LINE_AA)
    tick_len = 10
    gap = 5
    for ang in (0, 90, 180, 270):
        a = math.radians(ang + rotation_deg)
        x1 = int(center[0] + (radius + gap) * math.cos(a))
        y1 = int(center[1] + (radius + gap) * math.sin(a))
        x2 = int(center[0] + (radius + gap + tick_len) * math.cos(a))
        y2 = int(center[1] + (radius + gap + tick_len) * math.sin(a))
        cv2.line(overlay, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    if locked:
        cv2.circle(overlay, center, radius + 14, color, 2, cv2.LINE_AA)


def draw_scanline(overlay, color, t, h, w):
    """A single soft horizontal scan-line sweeping the frame for ambient motion."""
    y = int((math.sin(t * 0.6) * 0.5 + 0.5) * (h - HEADER_HEIGHT)) + HEADER_HEIGHT
    cv2.line(overlay, (0, y), (w, y), color, 1, cv2.LINE_AA)


def build_toolbar_buttons(width):
    """
    Lay out the header buttons evenly across the toolbar row and return a
    list of dicts describing each button's hit-box, label, and type.
    """
    labels = COLOR_ORDER + ["Eraser", "Clear", "Save"]
    n = len(labels)
    slot_w = width // n
    buttons = []
    for i, label in enumerate(labels):
        x1 = i * slot_w
        x2 = x1 + slot_w
        btype = "color" if label in COLORS else label.lower()  # "eraser"/"clear"/"save"
        buttons.append({"label": label, "type": btype, "x1": x1, "x2": x2})
    return buttons


def draw_toolbar(frame, buttons, current_mode, current_color, hover_x=None, t=0.0):
    h, w = frame.shape[:2]

    # Dark translucent HUD panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, HEADER_HEIGHT), HUD_PANEL, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.line(frame, (0, HEADER_HEIGHT), (w, HEADER_HEIGHT), HUD_CYAN, 2, cv2.LINE_AA)

    # Title strip
    cv2.putText(frame, "F I N G E R   H U D", (24, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, HUD_CYAN, 2, cv2.LINE_AA)
    cv2.putText(frame, "GESTURE INTERFACE :: ONLINE", (24, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN_DIM, 1, cv2.LINE_AA)

    # Blinking status dot, top-right of title strip
    blink_on = int(t * 2) % 2 == 0
    dot_color = HUD_AMBER if blink_on else HUD_CYAN_DIM
    cv2.circle(frame, (w - 30, 26), 6, dot_color, -1, cv2.LINE_AA)
    cv2.putText(frame, "LIVE", (w - 75, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN, 1, cv2.LINE_AA)

    # Button row
    row_top = 68
    row_bottom = HEADER_HEIGHT - 8
    cy = (row_top + row_bottom) // 2

    for btn in buttons:
        cx = (btn["x1"] + btn["x2"]) // 2
        is_hovered = hover_x is not None and btn["x1"] <= hover_x < btn["x2"]

        if btn["type"] == "color":
            color = COLORS[btn["label"]]
            radius = 22
            cv2.circle(frame, (cx, cy), radius, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, HUD_CYAN_DIM, 1, cv2.LINE_AA)
            if current_mode == "DRAW" and current_color == color:
                cv2.circle(frame, (cx, cy), radius + 7, HUD_CYAN, 2, cv2.LINE_AA)
        else:
            box_color = HUD_AMBER if btn["label"] == "Save" else HUD_CYAN_DIM
            x1, y1, x2, y2 = btn["x1"] + 10, row_top, btn["x2"] - 10, row_bottom
            cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_PANEL, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
            # angled corner accents for a HUD-panel feel
            for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y2, -1, -1)]:
                cv2.line(frame, (px, py), (px + dx * 8, py), box_color, 2, cv2.LINE_AA)
                cv2.line(frame, (px, py), (px, py + dy * 8), box_color, 2, cv2.LINE_AA)
            text_color = HUD_AMBER if btn["label"] == "Save" else HUD_CYAN
            cv2.putText(frame, btn["label"].upper(), (x1 + 8, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, text_color, 1, cv2.LINE_AA)

        if is_hovered:
            cv2.rectangle(frame, (btn["x1"] + 2, row_top - 4), (btn["x2"] - 2, row_bottom + 4),
                          HUD_WHITE, 1, cv2.LINE_AA)

    return frame


def button_at(buttons, x, y):
    if y > HEADER_HEIGHT:
        return None
    for btn in buttons:
        if btn["x1"] <= x < btn["x2"]:
            return btn
    return None


def draw_status_panel(frame, gesture, fps, backend_label, status_message, message_active):
    h, w = frame.shape[:2]
    panel_w, panel_h = 260, 70
    x1, y1 = 12, h - panel_h - 12
    x2, y2 = x1 + panel_w, y1 + panel_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), HUD_PANEL, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_CYAN, 1, cv2.LINE_AA)
    for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y2, -1, -1)]:
        cv2.line(frame, (px, py), (px + dx * 10, py), HUD_CYAN, 2, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * 10), HUD_CYAN, 2, cv2.LINE_AA)

    cv2.putText(frame, f"MODE  : {gesture}", (x1 + 12, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, HUD_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS   : {int(fps)}", (x1 + 12, y1 + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, HUD_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"ENGINE: {backend_label}", (x1 + 12, y1 + 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, HUD_CYAN, 1, cv2.LINE_AA)

    if status_message and message_active:
        cv2.putText(frame, status_message, (x2 + 20, y2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, HUD_AMBER, 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------------------------
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    ensure_model_downloaded()

    # GPU is optional (ENABLE_GPU flag above). MediaPipe's Python GPU delegate
    # is only reliably supported on Ubuntu/Linux — on Windows/macOS this will
    # raise, and we fall back to CPU automatically. See README for real GPU
    # acceleration on Windows via WSL2.
    delegate_attempts = []
    if ENABLE_GPU:
        delegate_attempts.append((BaseOptions.Delegate.GPU, "GPU"))
    delegate_attempts.append((BaseOptions.Delegate.CPU, "CPU"))

    landmarker = None
    backend_label = "CPU"
    for delegate, label in delegate_attempts:
        try:
            landmarker = HandLandmarker.create_from_options(
                HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=MODEL_PATH, delegate=delegate),
                    running_mode=RunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=0.75,
                    min_hand_presence_confidence=0.7,
                    min_tracking_confidence=0.7,
                )
            )
            backend_label = label
            print(f"HandLandmarker running on: {label}")
            break
        except Exception as e:
            print(f"{label} delegate unavailable ({e}); trying next option...")

    if landmarker is None:
        print("ERROR: could not initialize HandLandmarker on GPU or CPU.")
        return

    video_start_time = time.time()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("ERROR: could not open webcam. Check camera permissions / index.")
        return

    canvas = None
    buttons = None
    current_color = COLORS["Red"]
    prev_draw_point = None
    smooth_cursor = None
    pinch_tap_times = deque(maxlen=2)
    was_pinched = False
    status_message = ""
    status_message_until = 0
    prev_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            print("ERROR: failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)  # mirror view, feels natural to draw in
        h, w, _ = frame.shape
        t = time.time() - video_start_time

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            buttons = build_toolbar_buttons(w)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(t * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        gesture = "NONE"
        cursor_pos = None
        just_locked = False
        hud_layer = np.zeros_like(frame)  # transparent-ish layer for glow elements

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]  # list of 21 landmarks
            handedness_label = "Right"
            if result.handedness:
                handedness_label = result.handedness[0][0].category_name

            lm_list = get_landmark_list(hand_landmarks, w, h)
            fingers = fingers_up(lm_list, handedness_label)
            gesture = classify_gesture(fingers)

            index_tip = lm_list[8]
            middle_tip = lm_list[12]

            # Always show the scanning skeleton while a hand is tracked
            draw_hand_skeleton(hud_layer, lm_list, HUD_CYAN, HUD_CYAN_DIM)

            # ---------------- DRAW ----------------
            if gesture == "DRAW":
                x, y = index_tip
                cv2.circle(hud_layer, (x, y), BRUSH_THICKNESS + 6, current_color, -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), BRUSH_THICKNESS, current_color, -1, cv2.LINE_AA)
                if y > HEADER_HEIGHT:  # don't scribble over the toolbar
                    if prev_draw_point is None:
                        prev_draw_point = (x, y)
                    cv2.line(canvas, prev_draw_point, (x, y), current_color, BRUSH_THICKNESS)
                    prev_draw_point = (x, y)
                else:
                    prev_draw_point = None
                smooth_cursor = None
                pinch_tap_times.clear()

            # ---------------- ERASE ----------------
            elif gesture == "ERASE":
                x, y = index_tip
                cv2.circle(hud_layer, (x, y), ERASER_RADIUS, HUD_CYAN, 2, cv2.LINE_AA)
                cv2.putText(hud_layer, "ERASE", (x + ERASER_RADIUS + 6, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, HUD_CYAN, 1, cv2.LINE_AA)
                if y > HEADER_HEIGHT:
                    cv2.circle(canvas, (x, y), ERASER_RADIUS, (0, 0, 0), -1)
                prev_draw_point = None
                smooth_cursor = None
                pinch_tap_times.clear()

            # ---------------- MOUSE / SELECT ----------------
            elif gesture == "MOUSE":
                prev_draw_point = None
                raw_x = (index_tip[0] + middle_tip[0]) // 2
                raw_y = (index_tip[1] + middle_tip[1]) // 2

                if smooth_cursor is None:
                    smooth_cursor = (raw_x, raw_y)
                else:
                    sx = smooth_cursor[0] + (raw_x - smooth_cursor[0]) / SMOOTHENING
                    sy = smooth_cursor[1] + (raw_y - smooth_cursor[1]) / SMOOTHENING
                    smooth_cursor = (int(sx), int(sy))

                cursor_pos = smooth_cursor

                pinch_dist = distance(index_tip, middle_tip)
                is_pinched = pinch_dist < PINCH_THRESHOLD

                # rising edge: finger tips just came together -> one "tap"
                if is_pinched and not was_pinched:
                    now = time.time()
                    pinch_tap_times.append(now)
                    if len(pinch_tap_times) == 2 and (pinch_tap_times[1] - pinch_tap_times[0]) <= DOUBLE_TAP_WINDOW:
                        # DOUBLE TAP -> lock on whatever the reticle is over
                        just_locked = True
                        btn = button_at(buttons, cursor_pos[0], cursor_pos[1])
                        if btn:
                            if btn["type"] == "color":
                                current_color = COLORS[btn["label"]]
                                status_message = f"{btn['label'].upper()} ARMED"
                            elif btn["type"] == "eraser":
                                status_message = "SWITCH TO OPEN PALM TO ERASE"
                            elif btn["type"] == "clear":
                                canvas[:] = 0
                                status_message = "CANVAS WIPED"
                            elif btn["type"] == "save":
                                status_message = save_canvas(canvas).upper()
                            status_message_until = time.time() + 1.5
                        pinch_tap_times.clear()

                was_pinched = is_pinched

                reticle_rot = (t * 90) % 360
                draw_reticle(hud_layer, cursor_pos, HUD_AMBER if just_locked else HUD_CYAN,
                             rotation_deg=reticle_rot, locked=just_locked)

            # ---------------- STOP ----------------
            else:
                prev_draw_point = None
                smooth_cursor = None
                pinch_tap_times.clear()

        else:
            prev_draw_point = None
            smooth_cursor = None
            pinch_tap_times.clear()

        # ---- merge canvas onto live frame ----
        canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, inv_mask = cv2.threshold(canvas_gray, 15, 255, cv2.THRESH_BINARY_INV)
        inv_mask_bgr = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, inv_mask_bgr)
        frame = cv2.bitwise_or(frame, canvas)

        # ---- ambient HUD chrome (corner brackets + scanline) into the glow layer ----
        draw_corner_brackets(hud_layer, HUD_CYAN_DIM)
        draw_scanline(hud_layer, HUD_CYAN_DIM, t, h, w)

        # ---- composite the glow layer once (cheap: two full-frame ops total) ----
        frame = cv2.add(frame, hud_layer)

        # ---- toolbar + status panel on top ----
        hover_x = cursor_pos[0] if cursor_pos else None
        frame = draw_toolbar(frame, buttons, gesture, current_color, hover_x, t)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        draw_status_panel(frame, gesture, fps, backend_label, status_message,
                           time.time() < status_message_until)

        cv2.imshow("Finger HUD :: Real-Time Finger Writing System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            canvas[:] = 0
        elif key == ord('s'):
            status_message = save_canvas(canvas).upper()
            status_message_until = time.time() + 1.5

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


def save_canvas(canvas):
    """Save the drawing (strokes on a clean white background) to disk."""
    white_bg = np.full_like(canvas, 255)
    mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 15
    white_bg[mask] = canvas[mask]

    filename = f"drawing_{time.strftime('%Y%m%d_%H%M%S')}.png"
    filepath = os.path.join(SAVE_DIR, filename)
    cv2.imwrite(filepath, white_bg)
    return f"Saved: {filename}"


if __name__ == "__main__":
    main()