# """
# Real-Time Finger Writing System — HUD Edition
# ==============================================
# Draw on screen using just your hand — powered by OpenCV + MediaPipe, wrapped
# in a glowing tactical-HUD interface with an optional "robotic screen" mode
# (face lock-on + system status panel) and a rotating arc-reactor mandala on
# your open palm.

# GESTURES
# --------
#   Index finger only up          -> DRAW    (leaves a glowing trail behind the fingertip)
#   Fist (all fingers down)        -> STOP    (pen up, nothing happens)
#   Open palm (all fingers up)     -> ERASE   (wipes the canvas; palm shows the mandala)
#   Index + middle finger up       -> MOUSE MODE
#         - move your hand to move the on-screen reticle
#         - quickly pinch (bring index & middle tips together) TWICE within
#           ~0.6s to "double-tap" / lock-on whatever the reticle is hovering
#           (a color swatch, Eraser, Clear, Save — or the ROBO / SKEL mode
#           toggles, so every mode is selectable hands-free, like a mouse)

# TOOLBAR OPTIONS (all selectable via the mouse gesture)
# ------------------------------------------------------
#   5 color swatches | ERASER | CLEAR | SAVE | ROBO (robotic screen) | SKEL (skeleton)

# KEYBOARD SHORTCUTS (backup, in case gestures misfire)
# ------------------------------------------------------
#   q / ESC  -> quit          c -> clear canvas       s -> save drawing
#   r        -> toggle robotic screen mode
#   k        -> toggle hand skeleton

# Run:
#     python finger_writing.py
# """

# import math
# import os
# import time
# import urllib.request
# from collections import deque

# import cv2
# import numpy as np
# import mediapipe as mp
# from mediapipe.tasks.python import BaseOptions
# from mediapipe.tasks.python.vision import (
#     HandLandmarker,
#     HandLandmarkerOptions,
#     RunningMode,
# )

# # ---------------------------------------------------------------------------
# # CONFIG
# # ---------------------------------------------------------------------------
# CAM_WIDTH, CAM_HEIGHT = 1280, 720
# HEADER_HEIGHT = 130                 # top HUD panel height (px)
# BRUSH_THICKNESS = 8
# ERASER_RADIUS = 45
# DOUBLE_TAP_WINDOW = 0.6             # seconds allowed between the two pinches
# PINCH_THRESHOLD = 40                # px distance between index & middle tip -> "pinched"
# SMOOTHENING = 5                     # higher = smoother/slower cursor movement
# FACE_DETECT_EVERY_N_FRAMES = 5      # robotic mode: run face detection every Nth frame
# SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_drawings")

# # GPU is entirely optional. Set to False to skip the GPU attempt and go
# # straight to CPU (e.g. if you know you're not on Linux and don't want the
# # console noise from a failed GPU init attempt every launch).
# ENABLE_GPU = True

# # Feature toggles (also switchable live from the toolbar / keyboard)
# ROBO_MODE_DEFAULT = True            # face lock-on + system status panel
# SKELETON_DEFAULT = True             # glowing hand skeleton

# # Modern MediaPipe Tasks model (the old `mp.solutions.hands` API is deprecated
# # and currently broken on many installs — see README troubleshooting).
# # Downloaded once, automatically, on first run.
# MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
# MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# # Haar cascade for robotic-mode face lock-on. Some opencv-python builds
# # (notably 5.0.0 wheels) don't ship the XML data files, which makes
# # CascadeClassifier load empty and detectMultiScale crash with
# # "(-215:Assertion failed) !empty()". So we fall back to downloading the
# # official XML from OpenCV's GitHub once, next to this script.
# CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
# CASCADE_URL = ("https://raw.githubusercontent.com/opencv/opencv/master/"
#                "data/haarcascades/" + CASCADE_FILENAME)
# CASCADE_LOCAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), CASCADE_FILENAME)

# COLOR_ORDER = ["Red", "Green", "Blue", "Yellow", "Purple"]
# COLORS = {
#     "Red":    (0, 0, 255),
#     "Green":  (0, 200, 0),
#     "Blue":   (255, 0, 0),
#     "Yellow": (0, 255, 255),
#     "Purple": (255, 0, 255),
# }

# FINGER_TIPS = [4, 8, 12, 16, 20]
# FINGER_PIPS = [3, 6, 10, 14, 18]

# # Fixed 21-point hand skeleton topology (standard MediaPipe hand layout).
# HAND_CONNECTIONS = [
#     (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
#     (0, 5), (5, 6), (6, 7), (7, 8),          # index
#     (5, 9), (9, 10), (10, 11), (11, 12),     # middle
#     (9, 13), (13, 14), (14, 15), (15, 16),   # ring
#     (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
#     (0, 17),                                 # palm base
# ]

# # ---------------------------------------------------------------------------
# # HUD THEME  (BGR tuples — OpenCV's native color order)
# # ---------------------------------------------------------------------------
# HUD_CYAN      = (255, 210, 20)    # bright repulsor-blue
# HUD_CYAN_DIM  = (150, 110, 15)    # dimmer halo/secondary text
# HUD_WHITE     = (255, 255, 255)
# HUD_AMBER     = (0, 170, 255)     # accent for "armed"/save actions & mandala dots
# HUD_GREEN     = (80, 230, 80)     # robotic-mode terminal green
# HUD_RED       = (60, 60, 235)     # face lock-on box
# HUD_PANEL     = (18, 14, 10)      # near-black panel background


# # ---------------------------------------------------------------------------
# # HAND-LOGIC HELPERS  (pure functions -> easy to unit test without a camera)
# # ---------------------------------------------------------------------------
# def get_landmark_list(hand_landmarks, w, h):
#     """
#     hand_landmarks: a list of 21 landmark objects (as returned per-hand by
#     the Tasks API's HandLandmarkerResult.hand_landmarks) -> list of (x, y)
#     pixel tuples.
#     """
#     return [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]


# def ensure_model_downloaded():
#     """Download the hand landmark model once, on first run, if missing."""
#     if not os.path.exists(MODEL_PATH):
#         print("Downloading hand landmark model (one-time, ~10MB)...")
#         urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
#         print(f"Model saved to {MODEL_PATH}")


# def load_face_cascade():
#     """
#     Load the Haar face cascade robustly, or return None if impossible.

#     Tries, in order:
#       1. The copy bundled inside opencv-python (cv2.data.haarcascades) —
#          present on most 4.x builds, MISSING on some builds incl. 5.0.0.
#       2. A local copy next to this script.
#       3. Downloading the official XML from OpenCV's GitHub (one-time, ~900KB),
#          then loading that.

#     Returns a non-empty cv2.CascadeClassifier, or None. Callers must handle
#     None by skipping face detection — the app must never crash over this.
#     """
#     # 1. bundled with opencv-python (cv2.data may not even exist on some builds)
#     try:
#         bundled = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
#         if os.path.exists(bundled):
#             cascade = cv2.CascadeClassifier(bundled)
#             if not cascade.empty():
#                 return cascade
#     except AttributeError:
#         pass

#     # 2. local copy next to the script (from a previous download)
#     if os.path.exists(CASCADE_LOCAL_PATH):
#         cascade = cv2.CascadeClassifier(CASCADE_LOCAL_PATH)
#         if not cascade.empty():
#             return cascade

#     # 3. download from OpenCV's official repo
#     try:
#         print("Face cascade not found in your OpenCV install — downloading it (one-time, ~900KB)...")
#         urllib.request.urlretrieve(CASCADE_URL, CASCADE_LOCAL_PATH)
#         cascade = cv2.CascadeClassifier(CASCADE_LOCAL_PATH)
#         if not cascade.empty():
#             print(f"Cascade saved to {CASCADE_LOCAL_PATH}")
#             return cascade
#     except Exception as e:
#         print(f"Could not download face cascade ({e}).")

#     print("Face detection unavailable — robotic mode will run without the face lock-on box.")
#     return None


# def fingers_up(lm_list, handedness_label="Right"):
#     """
#     Return [thumb, index, middle, ring, pinky] as booleans (True = extended).
#     Assumes the frame has already been mirrored (cv2.flip(frame, 1)) before
#     being handed to MediaPipe, which is what main() does.
#     """
#     fingers = []

#     # Thumb moves sideways, not up/down, so compare x-coordinates instead.
#     if handedness_label == "Right":
#         fingers.append(lm_list[4][0] < lm_list[3][0])
#     else:
#         fingers.append(lm_list[4][0] > lm_list[3][0])

#     # Other four fingers: extended if tip is above (smaller y) its pip joint.
#     for tip, pip in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
#         fingers.append(lm_list[tip][1] < lm_list[pip][1])

#     return fingers


# def classify_gesture(fingers):
#     """
#     fingers = [thumb, index, middle, ring, pinky] booleans.
#     Returns one of: "DRAW", "MOUSE", "ERASE", "STOP", "NONE"
#     """
#     thumb, index, middle, ring, pinky = fingers

#     if index and not middle and not ring and not pinky:
#         return "DRAW"
#     if index and middle and not ring and not pinky:
#         return "MOUSE"
#     if index and middle and ring and pinky:
#         return "ERASE"
#     if not index and not middle and not ring and not pinky:
#         return "STOP"
#     return "NONE"


# def distance(p1, p2):
#     return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


# def palm_center_and_radius(lm_list):
#     """
#     Approximate palm center as the centroid of wrist + finger MCP knuckles,
#     and a radius from the spread of those points. Used to size the mandala.
#     """
#     idxs = [0, 5, 9, 13, 17]
#     cx = sum(lm_list[i][0] for i in idxs) // len(idxs)
#     cy = sum(lm_list[i][1] for i in idxs) // len(idxs)
#     r = int(max(distance((cx, cy), lm_list[i]) for i in idxs) * 1.35)
#     return (cx, cy), max(r, 40)


# # ---------------------------------------------------------------------------
# # HUD RENDER HELPERS
# # ---------------------------------------------------------------------------
# def draw_corner_brackets(frame, color, margin=18, length=36, thickness=2):
#     """Viewfinder-style brackets in each corner of the frame."""
#     h, w = frame.shape[:2]
#     corners = [
#         (margin, margin, 1, 1),
#         (w - margin, margin, -1, 1),
#         (margin, h - margin, 1, -1),
#         (w - margin, h - margin, -1, -1),
#     ]
#     for cx, cy, dx, dy in corners:
#         cv2.line(frame, (cx, cy), (cx + dx * length, cy), color, thickness, cv2.LINE_AA)
#         cv2.line(frame, (cx, cy), (cx, cy + dy * length), color, thickness, cv2.LINE_AA)


# def draw_hand_skeleton(overlay, lm_list, core_color, halo_color, tip_color=None):
#     """Glowing tracking skeleton over the detected hand."""
#     tip_color = tip_color or core_color
#     for a, b in HAND_CONNECTIONS:
#         cv2.line(overlay, lm_list[a], lm_list[b], halo_color, 5, cv2.LINE_AA)
#     for a, b in HAND_CONNECTIONS:
#         cv2.line(overlay, lm_list[a], lm_list[b], core_color, 1, cv2.LINE_AA)
#     for idx in FINGER_TIPS:
#         cv2.circle(overlay, lm_list[idx], 8, tip_color, -1, cv2.LINE_AA)
#         cv2.circle(overlay, lm_list[idx], 4, HUD_WHITE, -1, cv2.LINE_AA)
#     for i, p in enumerate(lm_list):
#         if i not in FINGER_TIPS:
#             cv2.circle(overlay, p, 2, core_color, -1, cv2.LINE_AA)


# def draw_palm_mandala(overlay, center, radius, t, score=None):
#     """
#     Rotating arc-reactor style mandala centered on the palm:
#     concentric rings, a rotating tick ring, dashed arcs, and an optional
#     tracking-score readout beside it.
#     """
#     cx, cy = center
#     rot = (t * 60) % 360

#     # outer ring + inner ring
#     cv2.circle(overlay, center, radius, HUD_CYAN, 2, cv2.LINE_AA)
#     cv2.circle(overlay, center, int(radius * 0.72), HUD_CYAN_DIM, 1, cv2.LINE_AA)
#     cv2.circle(overlay, center, int(radius * 0.45), HUD_CYAN, 1, cv2.LINE_AA)

#     # rotating tick marks around the outer ring (gear-tooth look)
#     n_ticks = 24
#     for i in range(n_ticks):
#         a = math.radians(i * (360 / n_ticks) + rot)
#         r1, r2 = radius, radius + (10 if i % 3 == 0 else 5)
#         x1 = int(cx + r1 * math.cos(a)); y1 = int(cy + r1 * math.sin(a))
#         x2 = int(cx + r2 * math.cos(a)); y2 = int(cy + r2 * math.sin(a))
#         cv2.line(overlay, (x1, y1), (x2, y2), HUD_CYAN, 2, cv2.LINE_AA)

#     # counter-rotating dashed arc segments on the middle ring
#     for i in range(6):
#         start = i * 60 - rot * 1.5
#         cv2.ellipse(overlay, center, (int(radius * 0.58), int(radius * 0.58)),
#                     0, start, start + 35, HUD_AMBER, 2, cv2.LINE_AA)

#     # spokes
#     for i in range(3):
#         a = math.radians(i * 120 + rot * 0.5)
#         x2 = int(cx + radius * 0.45 * math.cos(a)); y2 = int(cy + radius * 0.45 * math.sin(a))
#         cv2.line(overlay, center, (x2, y2), HUD_CYAN_DIM, 1, cv2.LINE_AA)

#     if score is not None:
#         cv2.putText(overlay, f"{int(score * 100)}%", (cx + radius + 12, cy),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, HUD_WHITE, 2, cv2.LINE_AA)
#         cv2.putText(overlay, "TRACK CONF", (cx + radius + 12, cy + 22),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN_DIM, 1, cv2.LINE_AA)


# def draw_reticle(overlay, center, color, radius=24, rotation_deg=0.0, locked=False):
#     """Rotating targeting reticle used as the mouse-mode cursor."""
#     cv2.circle(overlay, center, radius, color, 2, cv2.LINE_AA)
#     cv2.circle(overlay, center, 2, color, -1, cv2.LINE_AA)
#     tick_len, gap = 10, 5
#     for ang in (0, 90, 180, 270):
#         a = math.radians(ang + rotation_deg)
#         x1 = int(center[0] + (radius + gap) * math.cos(a))
#         y1 = int(center[1] + (radius + gap) * math.sin(a))
#         x2 = int(center[0] + (radius + gap + tick_len) * math.cos(a))
#         y2 = int(center[1] + (radius + gap + tick_len) * math.sin(a))
#         cv2.line(overlay, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
#     if locked:
#         cv2.circle(overlay, center, radius + 14, color, 2, cv2.LINE_AA)


# def draw_scanline(overlay, color, t, h, w):
#     """A single soft horizontal scan-line sweeping the frame for ambient motion."""
#     y = int((math.sin(t * 0.6) * 0.5 + 0.5) * (h - HEADER_HEIGHT)) + HEADER_HEIGHT
#     cv2.line(overlay, (0, y), (w, y), color, 1, cv2.LINE_AA)


# # ---------------------------------------------------------------------------
# # ROBOTIC SCREEN MODE  (face lock-on + system status panel + net graphic)
# # ---------------------------------------------------------------------------
# def draw_face_lockon(overlay, faces, t):
#     """Red targeting box + scan line over each detected face."""
#     for (x, y, fw_, fh_) in faces:
#         cv2.rectangle(overlay, (x, y), (x + fw_, y + fh_), HUD_RED, 2)
#         # corner accents
#         L = 14
#         for (px, py, dx, dy) in [(x, y, 1, 1), (x + fw_, y, -1, 1),
#                                  (x, y + fh_, 1, -1), (x + fw_, y + fh_, -1, -1)]:
#             cv2.line(overlay, (px, py), (px + dx * L, py), HUD_WHITE, 2, cv2.LINE_AA)
#             cv2.line(overlay, (px, py), (px, py + dy * L), HUD_WHITE, 2, cv2.LINE_AA)
#         # sweeping horizontal scan inside the box
#         sy = y + int((math.sin(t * 2.2) * 0.5 + 0.5) * fh_)
#         cv2.line(overlay, (x, sy), (x + fw_, sy), HUD_RED, 1, cv2.LINE_AA)
#         cv2.putText(overlay, "FACIAL RECOGNITION ACTIVE", (x, y - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.45, HUD_RED, 1, cv2.LINE_AA)


# def draw_system_status(frame, w, gesture, faces_count, hand_tracked, backend_label, fps):
#     """Terminal-green SYSTEM STATUS panel, top-right (below the toolbar)."""
#     panel_w, panel_h = 300, 150
#     x1, y1 = w - panel_w - 14, HEADER_HEIGHT + 14
#     x2, y2 = x1 + panel_w, y1 + panel_h

#     overlay = frame.copy()
#     cv2.rectangle(overlay, (x1, y1), (x2, y2), HUD_PANEL, -1)
#     cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
#     cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_GREEN, 1, cv2.LINE_AA)
#     cv2.rectangle(frame, (x1, y1), (x2, y1 + 26), HUD_GREEN, -1)
#     cv2.putText(frame, "SYSTEM STATUS", (x1 + 10, y1 + 19),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

#     lines = [
#         ("NEURAL LINK", "ACTIVE"),
#         ("BIOMETRIC SCAN", "ON"),
#         (f"FACES DETECTED", str(faces_count)),
#         ("HAND TRACKING", "LOCKED" if hand_tracked else "SEARCHING"),
#         (f"ENGINE / FPS", f"{backend_label} / {int(fps)}"),
#     ]
#     for i, (k, v) in enumerate(lines):
#         yy = y1 + 48 + i * 22
#         cv2.putText(frame, k, (x1 + 10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_GREEN, 1, cv2.LINE_AA)
#         cv2.putText(frame, v, (x1 + 190, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_WHITE, 1, cv2.LINE_AA)


# def draw_network_graphic(overlay, h, t):
#     """Small animated node-graph in the bottom-left corner (pure decoration)."""
#     base_x, base_y = 40, h - 260
#     layers = [3, 4, 3]
#     nodes = []
#     for li, n in enumerate(layers):
#         col = []
#         for ni in range(n):
#             x = base_x + li * 70
#             y = base_y + ni * 45 + (0 if n == 4 else 22)
#             col.append((x, y))
#         nodes.append(col)
#     for a_col, b_col in zip(nodes[:-1], nodes[1:]):
#         for a in a_col:
#             for b in b_col:
#                 cv2.line(overlay, a, b, HUD_CYAN_DIM, 1, cv2.LINE_AA)
#     pulse = int(t * 2) % sum(layers)
#     flat = [p for col in nodes for p in col]
#     for i, p in enumerate(flat):
#         color = HUD_AMBER if i == pulse else HUD_CYAN
#         cv2.circle(overlay, p, 6, color, -1, cv2.LINE_AA)


# # ---------------------------------------------------------------------------
# # TOOLBAR
# # ---------------------------------------------------------------------------
# def build_toolbar_buttons(width):
#     """
#     Lay out the header buttons evenly across the toolbar row and return a
#     list of dicts describing each button's hit-box, label, and type.
#     ROBO and SKEL are live mode toggles — selectable with the mouse gesture
#     exactly like every other option.
#     """
#     labels = COLOR_ORDER + ["Eraser", "Clear", "Save", "Robo", "Skel"]
#     n = len(labels)
#     slot_w = width // n
#     buttons = []
#     for i, label in enumerate(labels):
#         x1 = i * slot_w
#         x2 = x1 + slot_w
#         btype = "color" if label in COLORS else label.lower()
#         buttons.append({"label": label, "type": btype, "x1": x1, "x2": x2})
#     return buttons


# def draw_toolbar(frame, buttons, current_mode, current_color, hover_x=None, t=0.0,
#                  robo_on=False, skel_on=True):
#     h, w = frame.shape[:2]

#     overlay = frame.copy()
#     cv2.rectangle(overlay, (0, 0), (w, HEADER_HEIGHT), HUD_PANEL, -1)
#     cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
#     cv2.line(frame, (0, HEADER_HEIGHT), (w, HEADER_HEIGHT), HUD_CYAN, 2, cv2.LINE_AA)

#     cv2.putText(frame, "F I N G E R   H U D", (24, 32),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, HUD_CYAN, 2, cv2.LINE_AA)
#     cv2.putText(frame, "GESTURE INTERFACE :: ONLINE", (24, 55),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN_DIM, 1, cv2.LINE_AA)

#     blink_on = int(t * 2) % 2 == 0
#     dot_color = HUD_AMBER if blink_on else HUD_CYAN_DIM
#     cv2.circle(frame, (w - 30, 26), 6, dot_color, -1, cv2.LINE_AA)
#     cv2.putText(frame, "LIVE", (w - 75, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN, 1, cv2.LINE_AA)

#     row_top = 68
#     row_bottom = HEADER_HEIGHT - 8
#     cy = (row_top + row_bottom) // 2

#     toggle_state = {"robo": robo_on, "skel": skel_on}

#     for btn in buttons:
#         cx = (btn["x1"] + btn["x2"]) // 2
#         is_hovered = hover_x is not None and btn["x1"] <= hover_x < btn["x2"]

#         if btn["type"] == "color":
#             color = COLORS[btn["label"]]
#             radius = 20
#             cv2.circle(frame, (cx, cy), radius, color, -1, cv2.LINE_AA)
#             cv2.circle(frame, (cx, cy), radius, HUD_CYAN_DIM, 1, cv2.LINE_AA)
#             if current_mode == "DRAW" and current_color == color:
#                 cv2.circle(frame, (cx, cy), radius + 6, HUD_CYAN, 2, cv2.LINE_AA)
#         else:
#             is_toggle = btn["type"] in toggle_state
#             toggled_on = toggle_state.get(btn["type"], False)
#             if btn["label"] == "Save":
#                 box_color = HUD_AMBER
#             elif is_toggle and toggled_on:
#                 box_color = HUD_GREEN
#             else:
#                 box_color = HUD_CYAN_DIM
#             x1, y1, x2, y2 = btn["x1"] + 8, row_top, btn["x2"] - 8, row_bottom
#             cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_PANEL, -1)
#             cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
#             for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y2, -1, -1)]:
#                 cv2.line(frame, (px, py), (px + dx * 8, py), box_color, 2, cv2.LINE_AA)
#                 cv2.line(frame, (px, py), (px, py + dy * 8), box_color, 2, cv2.LINE_AA)
#             if btn["label"] == "Save":
#                 text_color = HUD_AMBER
#             elif is_toggle:
#                 text_color = HUD_GREEN if toggled_on else HUD_CYAN_DIM
#             else:
#                 text_color = HUD_CYAN
#             label = btn["label"].upper()
#             if is_toggle:
#                 label += " *" if toggled_on else ""
#             cv2.putText(frame, label, (x1 + 6, cy + 5),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1, cv2.LINE_AA)

#         if is_hovered:
#             cv2.rectangle(frame, (btn["x1"] + 2, row_top - 4), (btn["x2"] - 2, row_bottom + 4),
#                           HUD_WHITE, 1, cv2.LINE_AA)

#     return frame


# def button_at(buttons, x, y):
#     if y > HEADER_HEIGHT:
#         return None
#     for btn in buttons:
#         if btn["x1"] <= x < btn["x2"]:
#             return btn
#     return None


# def draw_status_panel(frame, gesture, fps, backend_label, status_message, message_active):
#     h, w = frame.shape[:2]
#     panel_w, panel_h = 260, 70
#     x1, y1 = 12, h - panel_h - 12
#     x2, y2 = x1 + panel_w, y1 + panel_h

#     overlay = frame.copy()
#     cv2.rectangle(overlay, (x1, y1), (x2, y2), HUD_PANEL, -1)
#     cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
#     cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_CYAN, 1, cv2.LINE_AA)
#     for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y2, -1, -1)]:
#         cv2.line(frame, (px, py), (px + dx * 10, py), HUD_CYAN, 2, cv2.LINE_AA)
#         cv2.line(frame, (px, py), (px, py + dy * 10), HUD_CYAN, 2, cv2.LINE_AA)

#     cv2.putText(frame, f"MODE  : {gesture}", (x1 + 12, y1 + 22),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.48, HUD_CYAN, 1, cv2.LINE_AA)
#     cv2.putText(frame, f"FPS   : {int(fps)}", (x1 + 12, y1 + 42),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.48, HUD_CYAN, 1, cv2.LINE_AA)
#     cv2.putText(frame, f"ENGINE: {backend_label}", (x1 + 12, y1 + 62),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.48, HUD_CYAN, 1, cv2.LINE_AA)

#     if status_message and message_active:
#         cv2.putText(frame, status_message, (x2 + 20, y2 - 8),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, HUD_AMBER, 2, cv2.LINE_AA)


# # ---------------------------------------------------------------------------
# # MAIN APPLICATION
# # ---------------------------------------------------------------------------
# def main():
#     os.makedirs(SAVE_DIR, exist_ok=True)
#     ensure_model_downloaded()

#     # GPU is optional (ENABLE_GPU flag above). MediaPipe's Python GPU delegate
#     # is only reliably supported on Ubuntu/Linux — on Windows/macOS this will
#     # raise, and we fall back to CPU automatically.
#     delegate_attempts = []
#     if ENABLE_GPU:
#         delegate_attempts.append((BaseOptions.Delegate.GPU, "GPU"))
#     delegate_attempts.append((BaseOptions.Delegate.CPU, "CPU"))

#     landmarker = None
#     backend_label = "CPU"
#     for delegate, label in delegate_attempts:
#         try:
#             landmarker = HandLandmarker.create_from_options(
#                 HandLandmarkerOptions(
#                     base_options=BaseOptions(model_asset_path=MODEL_PATH, delegate=delegate),
#                     running_mode=RunningMode.VIDEO,
#                     num_hands=1,
#                     min_hand_detection_confidence=0.75,
#                     min_hand_presence_confidence=0.7,
#                     min_tracking_confidence=0.7,
#                 )
#             )
#             backend_label = label
#             print(f"HandLandmarker running on: {label}")
#             break
#         except Exception as e:
#             print(f"{label} delegate unavailable ({e}); trying next option...")

#     if landmarker is None:
#         print("ERROR: could not initialize HandLandmarker on GPU or CPU.")
#         return

#     # Haar face detector for robotic screen mode. Loaded defensively:
#     # returns None on builds that ship without the XML (e.g. some 5.0.0
#     # wheels), in which case robo mode simply skips the face box.
#     face_cascade = load_face_cascade()

#     video_start_time = time.time()

#     cap = cv2.VideoCapture(0)
#     cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
#     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

#     if not cap.isOpened():
#         print("ERROR: could not open webcam. Check camera permissions / index.")
#         return

#     canvas = None
#     buttons = None
#     current_color = COLORS["Red"]
#     prev_draw_point = None
#     smooth_cursor = None
#     pinch_tap_times = deque(maxlen=2)
#     was_pinched = False
#     status_message = ""
#     status_message_until = 0
#     prev_time = time.time()

#     robo_mode = ROBO_MODE_DEFAULT
#     show_skeleton = SKELETON_DEFAULT
#     cached_faces = []
#     frame_count = 0

#     while True:
#         success, frame = cap.read()
#         if not success:
#             print("ERROR: failed to read frame from webcam.")
#             break

#         frame = cv2.flip(frame, 1)  # mirror view, feels natural to draw in
#         h, w, _ = frame.shape
#         t = time.time() - video_start_time
#         frame_count += 1

#         if canvas is None:
#             canvas = np.zeros((h, w, 3), dtype=np.uint8)
#             buttons = build_toolbar_buttons(w)

#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
#         timestamp_ms = int(t * 1000)
#         result = landmarker.detect_for_video(mp_image, timestamp_ms)

#         # Face detection every Nth frame only (and only if a cascade actually
#         # loaded — never crash the app over a missing XML)
#         if robo_mode and face_cascade is not None and frame_count % FACE_DETECT_EVERY_N_FRAMES == 0:
#             try:
#                 gray_small = cv2.cvtColor(cv2.resize(frame, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
#                 faces_small = face_cascade.detectMultiScale(gray_small, 1.2, 5, minSize=(40, 40))
#                 cached_faces = [(x * 2, y * 2, fw_ * 2, fh_ * 2) for (x, y, fw_, fh_) in faces_small]
#             except cv2.error as e:
#                 print(f"Face detection failed ({e}); disabling face lock-on.")
#                 face_cascade = None
#                 cached_faces = []

#         gesture = "NONE"
#         cursor_pos = None
#         just_locked = False
#         hand_tracked = False
#         track_score = None
#         hud_layer = np.zeros_like(frame)

#         if result.hand_landmarks:
#             hand_tracked = True
#             hand_landmarks = result.hand_landmarks[0]
#             handedness_label = "Right"
#             if result.handedness:
#                 cat = result.handedness[0][0]
#                 handedness_label = cat.category_name
#                 track_score = getattr(cat, "score", None)

#             lm_list = get_landmark_list(hand_landmarks, w, h)
#             fingers = fingers_up(lm_list, handedness_label)
#             gesture = classify_gesture(fingers)

#             index_tip = lm_list[8]
#             middle_tip = lm_list[12]

#             if show_skeleton:
#                 draw_hand_skeleton(hud_layer, lm_list, HUD_CYAN, HUD_CYAN_DIM, tip_color=HUD_AMBER)

#             # ---------------- DRAW ----------------
#             if gesture == "DRAW":
#                 x, y = index_tip
#                 cv2.circle(hud_layer, (x, y), BRUSH_THICKNESS + 6, current_color, -1, cv2.LINE_AA)
#                 cv2.circle(frame, (x, y), BRUSH_THICKNESS, current_color, -1, cv2.LINE_AA)
#                 if y > HEADER_HEIGHT:
#                     if prev_draw_point is None:
#                         prev_draw_point = (x, y)
#                     cv2.line(canvas, prev_draw_point, (x, y), current_color, BRUSH_THICKNESS)
#                     prev_draw_point = (x, y)
#                 else:
#                     prev_draw_point = None
#                 smooth_cursor = None
#                 pinch_tap_times.clear()

#             # ---------------- ERASE (open palm -> mandala) ----------------
#             elif gesture == "ERASE":
#                 x, y = index_tip
#                 palm_c, palm_r = palm_center_and_radius(lm_list)
#                 draw_palm_mandala(hud_layer, palm_c, palm_r, t, score=track_score)
#                 cv2.circle(hud_layer, (x, y), ERASER_RADIUS, HUD_CYAN, 2, cv2.LINE_AA)
#                 if y > HEADER_HEIGHT:
#                     cv2.circle(canvas, (x, y), ERASER_RADIUS, (0, 0, 0), -1)
#                 prev_draw_point = None
#                 smooth_cursor = None
#                 pinch_tap_times.clear()

#             # ---------------- MOUSE / SELECT ----------------
#             elif gesture == "MOUSE":
#                 prev_draw_point = None
#                 raw_x = (index_tip[0] + middle_tip[0]) // 2
#                 raw_y = (index_tip[1] + middle_tip[1]) // 2

#                 if smooth_cursor is None:
#                     smooth_cursor = (raw_x, raw_y)
#                 else:
#                     sx = smooth_cursor[0] + (raw_x - smooth_cursor[0]) / SMOOTHENING
#                     sy = smooth_cursor[1] + (raw_y - smooth_cursor[1]) / SMOOTHENING
#                     smooth_cursor = (int(sx), int(sy))

#                 cursor_pos = smooth_cursor

#                 pinch_dist = distance(index_tip, middle_tip)
#                 is_pinched = pinch_dist < PINCH_THRESHOLD

#                 if is_pinched and not was_pinched:
#                     now = time.time()
#                     pinch_tap_times.append(now)
#                     if len(pinch_tap_times) == 2 and (pinch_tap_times[1] - pinch_tap_times[0]) <= DOUBLE_TAP_WINDOW:
#                         just_locked = True
#                         btn = button_at(buttons, cursor_pos[0], cursor_pos[1])
#                         if btn:
#                             if btn["type"] == "color":
#                                 current_color = COLORS[btn["label"]]
#                                 status_message = f"{btn['label'].upper()} ARMED"
#                             elif btn["type"] == "eraser":
#                                 status_message = "SWITCH TO OPEN PALM TO ERASE"
#                             elif btn["type"] == "clear":
#                                 canvas[:] = 0
#                                 status_message = "CANVAS WIPED"
#                             elif btn["type"] == "save":
#                                 status_message = save_canvas(canvas).upper()
#                             elif btn["type"] == "robo":
#                                 robo_mode = not robo_mode
#                                 status_message = f"ROBOTIC SCREEN {'ONLINE' if robo_mode else 'OFFLINE'}"
#                             elif btn["type"] == "skel":
#                                 show_skeleton = not show_skeleton
#                                 status_message = f"SKELETON {'ON' if show_skeleton else 'OFF'}"
#                             status_message_until = time.time() + 1.5
#                         pinch_tap_times.clear()

#                 was_pinched = is_pinched

#                 reticle_rot = (t * 90) % 360
#                 draw_reticle(hud_layer, cursor_pos, HUD_AMBER if just_locked else HUD_CYAN,
#                              rotation_deg=reticle_rot, locked=just_locked)

#             # ---------------- STOP ----------------
#             else:
#                 prev_draw_point = None
#                 smooth_cursor = None
#                 pinch_tap_times.clear()

#         else:
#             prev_draw_point = None
#             smooth_cursor = None
#             pinch_tap_times.clear()

#         # ---- merge canvas onto live frame ----
#         canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
#         _, inv_mask = cv2.threshold(canvas_gray, 15, 255, cv2.THRESH_BINARY_INV)
#         inv_mask_bgr = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)
#         frame = cv2.bitwise_and(frame, inv_mask_bgr)
#         frame = cv2.bitwise_or(frame, canvas)

#         # ---- ambient HUD chrome ----
#         draw_corner_brackets(hud_layer, HUD_CYAN_DIM)
#         draw_scanline(hud_layer, HUD_CYAN_DIM, t, h, w)

#         # ---- robotic screen mode extras ----
#         if robo_mode:
#             draw_face_lockon(hud_layer, cached_faces, t)
#             draw_network_graphic(hud_layer, h, t)

#         # ---- composite the glow layer once ----
#         frame = cv2.add(frame, hud_layer)

#         # ---- panels (drawn opaque, on top) ----
#         hover_x = cursor_pos[0] if cursor_pos else None
#         frame = draw_toolbar(frame, buttons, gesture, current_color, hover_x, t,
#                              robo_on=robo_mode, skel_on=show_skeleton)

#         curr_time = time.time()
#         fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
#         prev_time = curr_time

#         if robo_mode:
#             draw_system_status(frame, w, gesture, len(cached_faces), hand_tracked,
#                                backend_label, fps)
#         draw_status_panel(frame, gesture, fps, backend_label, status_message,
#                           time.time() < status_message_until)

#         cv2.imshow("Finger HUD :: Real-Time Finger Writing System", frame)

#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q') or key == 27:
#             break
#         elif key == ord('c'):
#             canvas[:] = 0
#         elif key == ord('s'):
#             status_message = save_canvas(canvas).upper()
#             status_message_until = time.time() + 1.5
#         elif key == ord('r'):
#             robo_mode = not robo_mode
#         elif key == ord('k'):
#             show_skeleton = not show_skeleton

#     cap.release()
#     cv2.destroyAllWindows()
#     landmarker.close()


# def save_canvas(canvas):
#     """Save the drawing (strokes on a clean white background) to disk."""
#     white_bg = np.full_like(canvas, 255)
#     mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 15
#     white_bg[mask] = canvas[mask]

#     filename = f"drawing_{time.strftime('%Y%m%d_%H%M%S')}.png"
#     filepath = os.path.join(SAVE_DIR, filename)
#     cv2.imwrite(filepath, white_bg)
#     return f"Saved: {filename}"


# if __name__ == "__main__":
#     main()

"""
Real-Time Finger Writing System — HUD Edition
==============================================
Draw on screen using just your hand — powered by OpenCV + MediaPipe, wrapped
in a glowing tactical-HUD interface with an optional "robotic screen" mode
(face lock-on + system status panel) and a rotating arc-reactor mandala on
your open palm.

GESTURES
--------
  Index finger only up          -> DRAW    (leaves a glowing trail behind the fingertip)
  Fist (all fingers down)        -> STOP    (pen up, nothing happens)
  Open palm (all fingers up)     -> ERASE   (wipes the canvas; palm shows the mandala)
  Index + middle finger up       -> MOUSE MODE
        - move your hand to move the on-screen reticle
        - quickly pinch (bring index & middle tips together) TWICE within
          ~0.6s to "double-tap" / lock-on whatever the reticle is hovering
          (a color swatch, Eraser, Clear, Save — or the ROBO / SKEL mode
          toggles, so every mode is selectable hands-free, like a mouse)

3D OBJECT MODE (toggle "3D" in the toolbar, or press 3)
--------------------------------------------------------
  A selection tray appears on the left with spinning CUBE / SPHERE previews
  and a DEL slot. Then:
    - Mouse gesture + double-tap a tray slot -> place that shape
    - Index finger only                      -> grab and MOVE it (left/right, up/down)
    - Index + thumb spread apart             -> SCALE it (wider = bigger)
    - Mouse gesture + double-tap a shape     -> select it when several are placed

TOOLBAR OPTIONS (all selectable via the mouse gesture)
------------------------------------------------------
  5 color swatches | ERASER | CLEAR | SAVE | ROBO (robotic screen)
  | SKEL (skeleton) | 3D (object mode)

KEYBOARD SHORTCUTS (backup, in case gestures misfire)
------------------------------------------------------
  q / ESC  -> quit          c -> clear canvas       s -> save drawing
  r        -> toggle robotic screen mode
  k        -> toggle hand skeleton
  3        -> toggle 3D object mode
  x        -> delete the selected 3D object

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

from drawing_engine import StrokeEngine
import objects3d as o3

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

# --- Drawing engine tuning (see drawing_engine.py and TUTORIAL.md §6) -------
# One Euro filter: min_cutoff controls smoothing when the hand is nearly
# still (lower = steadier), beta controls how much smoothing is released as
# the hand speeds up (higher = less lag on fast strokes). These defaults were
# tuned by measuring jitter and lag on synthetic traces; see
# tests/test_drawing_engine.py.
DRAW_MIN_CUTOFF = 0.5
DRAW_BETA = 0.05
MAX_STROKE_JUMP = 180               # px; larger leaps = tracking glitch, break the stroke
BEZIER_STEPS = 8                    # samples per curve segment
GESTURE_DEBOUNCE_FRAMES = 2         # consecutive frames needed to change mode

MODE_3D_DEFAULT = False             # start in normal 2D drawing mode
FACE_DETECT_EVERY_N_FRAMES = 5      # robotic mode: run face detection every Nth frame
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_drawings")

# GPU is entirely optional. Set to False to skip the GPU attempt and go
# straight to CPU (e.g. if you know you're not on Linux and don't want the
# console noise from a failed GPU init attempt every launch).
ENABLE_GPU = True

# Feature toggles (also switchable live from the toolbar / keyboard)
ROBO_MODE_DEFAULT = True            # face lock-on + system status panel
SKELETON_DEFAULT = True             # glowing hand skeleton

# Modern MediaPipe Tasks model (the old `mp.solutions.hands` API is deprecated
# and currently broken on many installs — see README troubleshooting).
# Downloaded once, automatically, on first run.
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Haar cascade for robotic-mode face lock-on. Some opencv-python builds
# (notably 5.0.0 wheels) don't ship the XML data files, which makes
# CascadeClassifier load empty and detectMultiScale crash with
# "(-215:Assertion failed) !empty()". So we fall back to downloading the
# official XML from OpenCV's GitHub once, next to this script.
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
CASCADE_URL = ("https://raw.githubusercontent.com/opencv/opencv/master/"
               "data/haarcascades/" + CASCADE_FILENAME)
CASCADE_LOCAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), CASCADE_FILENAME)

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
HUD_AMBER     = (0, 170, 255)     # accent for "armed"/save actions & mandala dots
HUD_GREEN     = (80, 230, 80)     # robotic-mode terminal green
HUD_RED       = (60, 60, 235)     # face lock-on box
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


def load_face_cascade():
    """
    Load the Haar face cascade robustly, or return None if impossible.

    Tries, in order:
      1. The copy bundled inside opencv-python (cv2.data.haarcascades) —
         present on most 4.x builds, MISSING on some builds incl. 5.0.0.
      2. A local copy next to this script.
      3. Downloading the official XML from OpenCV's GitHub (one-time, ~900KB),
         then loading that.

    Returns a non-empty cv2.CascadeClassifier, or None. Callers must handle
    None by skipping face detection — the app must never crash over this.
    """
    # 1. bundled with opencv-python (cv2.data may not even exist on some builds)
    try:
        bundled = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
        if os.path.exists(bundled):
            cascade = cv2.CascadeClassifier(bundled)
            if not cascade.empty():
                return cascade
    except AttributeError:
        pass

    # 2. local copy next to the script (from a previous download)
    if os.path.exists(CASCADE_LOCAL_PATH):
        cascade = cv2.CascadeClassifier(CASCADE_LOCAL_PATH)
        if not cascade.empty():
            return cascade

    # 3. download from OpenCV's official repo
    try:
        print("Face cascade not found in your OpenCV install — downloading it (one-time, ~900KB)...")
        urllib.request.urlretrieve(CASCADE_URL, CASCADE_LOCAL_PATH)
        cascade = cv2.CascadeClassifier(CASCADE_LOCAL_PATH)
        if not cascade.empty():
            print(f"Cascade saved to {CASCADE_LOCAL_PATH}")
            return cascade
    except Exception as e:
        print(f"Could not download face cascade ({e}).")

    print("Face detection unavailable — robotic mode will run without the face lock-on box.")
    return None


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


def palm_center_and_radius(lm_list):
    """
    Approximate palm center as the centroid of wrist + finger MCP knuckles,
    and a radius from the spread of those points. Used to size the mandala.
    """
    idxs = [0, 5, 9, 13, 17]
    cx = sum(lm_list[i][0] for i in idxs) // len(idxs)
    cy = sum(lm_list[i][1] for i in idxs) // len(idxs)
    r = int(max(distance((cx, cy), lm_list[i]) for i in idxs) * 1.35)
    return (cx, cy), max(r, 40)


# ---------------------------------------------------------------------------
# HUD RENDER HELPERS
# ---------------------------------------------------------------------------
def draw_corner_brackets(frame, color, margin=18, length=36, thickness=2):
    """Viewfinder-style brackets in each corner of the frame."""
    h, w = frame.shape[:2]
    corners = [
        (margin, margin, 1, 1),
        (w - margin, margin, -1, 1),
        (margin, h - margin, 1, -1),
        (w - margin, h - margin, -1, -1),
    ]
    for cx, cy, dx, dy in corners:
        cv2.line(frame, (cx, cy), (cx + dx * length, cy), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * length), color, thickness, cv2.LINE_AA)


def draw_hand_skeleton(overlay, lm_list, core_color, halo_color, tip_color=None):
    """Glowing tracking skeleton over the detected hand."""
    tip_color = tip_color or core_color
    for a, b in HAND_CONNECTIONS:
        cv2.line(overlay, lm_list[a], lm_list[b], halo_color, 5, cv2.LINE_AA)
    for a, b in HAND_CONNECTIONS:
        cv2.line(overlay, lm_list[a], lm_list[b], core_color, 1, cv2.LINE_AA)
    for idx in FINGER_TIPS:
        cv2.circle(overlay, lm_list[idx], 8, tip_color, -1, cv2.LINE_AA)
        cv2.circle(overlay, lm_list[idx], 4, HUD_WHITE, -1, cv2.LINE_AA)
    for i, p in enumerate(lm_list):
        if i not in FINGER_TIPS:
            cv2.circle(overlay, p, 2, core_color, -1, cv2.LINE_AA)


def draw_palm_mandala(overlay, center, radius, t, score=None):
    """
    Rotating arc-reactor style mandala centered on the palm:
    concentric rings, a rotating tick ring, dashed arcs, and an optional
    tracking-score readout beside it.
    """
    cx, cy = center
    rot = (t * 60) % 360

    # outer ring + inner ring
    cv2.circle(overlay, center, radius, HUD_CYAN, 2, cv2.LINE_AA)
    cv2.circle(overlay, center, int(radius * 0.72), HUD_CYAN_DIM, 1, cv2.LINE_AA)
    cv2.circle(overlay, center, int(radius * 0.45), HUD_CYAN, 1, cv2.LINE_AA)

    # rotating tick marks around the outer ring (gear-tooth look)
    n_ticks = 24
    for i in range(n_ticks):
        a = math.radians(i * (360 / n_ticks) + rot)
        r1, r2 = radius, radius + (10 if i % 3 == 0 else 5)
        x1 = int(cx + r1 * math.cos(a)); y1 = int(cy + r1 * math.sin(a))
        x2 = int(cx + r2 * math.cos(a)); y2 = int(cy + r2 * math.sin(a))
        cv2.line(overlay, (x1, y1), (x2, y2), HUD_CYAN, 2, cv2.LINE_AA)

    # counter-rotating dashed arc segments on the middle ring
    for i in range(6):
        start = i * 60 - rot * 1.5
        cv2.ellipse(overlay, center, (int(radius * 0.58), int(radius * 0.58)),
                    0, start, start + 35, HUD_AMBER, 2, cv2.LINE_AA)

    # spokes
    for i in range(3):
        a = math.radians(i * 120 + rot * 0.5)
        x2 = int(cx + radius * 0.45 * math.cos(a)); y2 = int(cy + radius * 0.45 * math.sin(a))
        cv2.line(overlay, center, (x2, y2), HUD_CYAN_DIM, 1, cv2.LINE_AA)

    if score is not None:
        cv2.putText(overlay, f"{int(score * 100)}%", (cx + radius + 12, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, HUD_WHITE, 2, cv2.LINE_AA)
        cv2.putText(overlay, "TRACK CONF", (cx + radius + 12, cy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN_DIM, 1, cv2.LINE_AA)


def draw_reticle(overlay, center, color, radius=24, rotation_deg=0.0, locked=False):
    """Rotating targeting reticle used as the mouse-mode cursor."""
    cv2.circle(overlay, center, radius, color, 2, cv2.LINE_AA)
    cv2.circle(overlay, center, 2, color, -1, cv2.LINE_AA)
    tick_len, gap = 10, 5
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


# ---------------------------------------------------------------------------
# ROBOTIC SCREEN MODE  (face lock-on + system status panel + net graphic)
# ---------------------------------------------------------------------------
def draw_face_lockon(overlay, faces, t):
    """Red targeting box + scan line over each detected face."""
    for (x, y, fw_, fh_) in faces:
        cv2.rectangle(overlay, (x, y), (x + fw_, y + fh_), HUD_RED, 2)
        # corner accents
        L = 14
        for (px, py, dx, dy) in [(x, y, 1, 1), (x + fw_, y, -1, 1),
                                 (x, y + fh_, 1, -1), (x + fw_, y + fh_, -1, -1)]:
            cv2.line(overlay, (px, py), (px + dx * L, py), HUD_WHITE, 2, cv2.LINE_AA)
            cv2.line(overlay, (px, py), (px, py + dy * L), HUD_WHITE, 2, cv2.LINE_AA)
        # sweeping horizontal scan inside the box
        sy = y + int((math.sin(t * 2.2) * 0.5 + 0.5) * fh_)
        cv2.line(overlay, (x, sy), (x + fw_, sy), HUD_RED, 1, cv2.LINE_AA)
        cv2.putText(overlay, "FACIAL RECOGNITION ACTIVE", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, HUD_RED, 1, cv2.LINE_AA)


def draw_system_status(frame, w, gesture, faces_count, hand_tracked, backend_label, fps):
    """Terminal-green SYSTEM STATUS panel, top-right (below the toolbar)."""
    panel_w, panel_h = 300, 150
    x1, y1 = w - panel_w - 14, HEADER_HEIGHT + 14
    x2, y2 = x1 + panel_w, y1 + panel_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), HUD_PANEL, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_GREEN, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x1, y1), (x2, y1 + 26), HUD_GREEN, -1)
    cv2.putText(frame, "SYSTEM STATUS", (x1 + 10, y1 + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    lines = [
        ("NEURAL LINK", "ACTIVE"),
        ("BIOMETRIC SCAN", "ON"),
        (f"FACES DETECTED", str(faces_count)),
        ("HAND TRACKING", "LOCKED" if hand_tracked else "SEARCHING"),
        (f"ENGINE / FPS", f"{backend_label} / {int(fps)}"),
    ]
    for i, (k, v) in enumerate(lines):
        yy = y1 + 48 + i * 22
        cv2.putText(frame, k, (x1 + 10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_GREEN, 1, cv2.LINE_AA)
        cv2.putText(frame, v, (x1 + 190, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_WHITE, 1, cv2.LINE_AA)


def draw_network_graphic(overlay, h, t):
    """Small animated node-graph in the bottom-left corner (pure decoration)."""
    base_x, base_y = 40, h - 260
    layers = [3, 4, 3]
    nodes = []
    for li, n in enumerate(layers):
        col = []
        for ni in range(n):
            x = base_x + li * 70
            y = base_y + ni * 45 + (0 if n == 4 else 22)
            col.append((x, y))
        nodes.append(col)
    for a_col, b_col in zip(nodes[:-1], nodes[1:]):
        for a in a_col:
            for b in b_col:
                cv2.line(overlay, a, b, HUD_CYAN_DIM, 1, cv2.LINE_AA)
    pulse = int(t * 2) % sum(layers)
    flat = [p for col in nodes for p in col]
    for i, p in enumerate(flat):
        color = HUD_AMBER if i == pulse else HUD_CYAN
        cv2.circle(overlay, p, 6, color, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# TOOLBAR
# ---------------------------------------------------------------------------
def build_toolbar_buttons(width):
    """
    Lay out the header buttons evenly across the toolbar row and return a
    list of dicts describing each button's hit-box, label, and type.
    ROBO and SKEL are live mode toggles — selectable with the mouse gesture
    exactly like every other option.
    """
    labels = COLOR_ORDER + ["Eraser", "Clear", "Save", "Robo", "Skel", "3D"]
    n = len(labels)
    buttons = []
    for i, label in enumerate(labels):
        # Compute edges from the full width rather than accumulating a
        # floor-divided slot width. Otherwise, whenever the button count
        # doesn't divide the frame width evenly, the remainder becomes a dead
        # strip at the right edge where taps silently do nothing.
        x1 = i * width // n
        x2 = (i + 1) * width // n
        btype = "color" if label in COLORS else label.lower()
        buttons.append({"label": label, "type": btype, "x1": x1, "x2": x2})
    return buttons


def draw_toolbar(frame, buttons, current_mode, current_color, hover_x=None, t=0.0,
                 robo_on=False, skel_on=True, mode3d_on=False):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, HEADER_HEIGHT), HUD_PANEL, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.line(frame, (0, HEADER_HEIGHT), (w, HEADER_HEIGHT), HUD_CYAN, 2, cv2.LINE_AA)

    cv2.putText(frame, "F I N G E R   H U D", (24, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, HUD_CYAN, 2, cv2.LINE_AA)
    cv2.putText(frame, "GESTURE INTERFACE :: ONLINE", (24, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN_DIM, 1, cv2.LINE_AA)

    blink_on = int(t * 2) % 2 == 0
    dot_color = HUD_AMBER if blink_on else HUD_CYAN_DIM
    cv2.circle(frame, (w - 30, 26), 6, dot_color, -1, cv2.LINE_AA)
    cv2.putText(frame, "LIVE", (w - 75, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_CYAN, 1, cv2.LINE_AA)

    row_top = 68
    row_bottom = HEADER_HEIGHT - 8
    cy = (row_top + row_bottom) // 2

    toggle_state = {"robo": robo_on, "skel": skel_on, "3d": mode3d_on}

    for btn in buttons:
        cx = (btn["x1"] + btn["x2"]) // 2
        is_hovered = hover_x is not None and btn["x1"] <= hover_x < btn["x2"]

        if btn["type"] == "color":
            color = COLORS[btn["label"]]
            radius = 20
            cv2.circle(frame, (cx, cy), radius, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, HUD_CYAN_DIM, 1, cv2.LINE_AA)
            if current_mode == "DRAW" and current_color == color:
                cv2.circle(frame, (cx, cy), radius + 6, HUD_CYAN, 2, cv2.LINE_AA)
        else:
            is_toggle = btn["type"] in toggle_state
            toggled_on = toggle_state.get(btn["type"], False)
            if btn["label"] == "Save":
                box_color = HUD_AMBER
            elif is_toggle and toggled_on:
                box_color = HUD_GREEN
            else:
                box_color = HUD_CYAN_DIM
            x1, y1, x2, y2 = btn["x1"] + 8, row_top, btn["x2"] - 8, row_bottom
            cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_PANEL, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
            for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y2, -1, -1)]:
                cv2.line(frame, (px, py), (px + dx * 8, py), box_color, 2, cv2.LINE_AA)
                cv2.line(frame, (px, py), (px, py + dy * 8), box_color, 2, cv2.LINE_AA)
            if btn["label"] == "Save":
                text_color = HUD_AMBER
            elif is_toggle:
                text_color = HUD_GREEN if toggled_on else HUD_CYAN_DIM
            else:
                text_color = HUD_CYAN
            label = btn["label"].upper()
            if is_toggle:
                label += " *" if toggled_on else ""
            cv2.putText(frame, label, (x1 + 6, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1, cv2.LINE_AA)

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
    # raise, and we fall back to CPU automatically.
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

    # Haar face detector for robotic screen mode. Loaded defensively:
    # returns None on builds that ship without the XML (e.g. some 5.0.0
    # wheels), in which case robo mode simply skips the face box.
    face_cascade = load_face_cascade()

    video_start_time = time.time()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("ERROR: could not open webcam. Check camera permissions / index.")
        return

    canvas = None
    canvas_alpha = None      # single-channel coverage mask, preserves anti-aliasing
    buttons = None
    current_color = COLORS["Red"]
    stroke = StrokeEngine(min_cutoff=DRAW_MIN_CUTOFF, beta=DRAW_BETA,
                          max_jump=MAX_STROKE_JUMP, bezier_steps=BEZIER_STEPS)
    stable_gesture = "NONE"
    pending_gesture = "NONE"
    pending_count = 0
    smooth_cursor = None
    pinch_tap_times = deque(maxlen=2)
    was_pinched = False
    status_message = ""
    status_message_until = 0
    prev_time = time.time()

    robo_mode = ROBO_MODE_DEFAULT
    show_skeleton = SKELETON_DEFAULT
    mode_3d = MODE_3D_DEFAULT
    scene = o3.Scene3D()
    tray = None
    active_kind = None
    prev_frame_t = 0.0
    cached_faces = []
    frame_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            print("ERROR: failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)  # mirror view, feels natural to draw in
        h, w, _ = frame.shape
        t = time.time() - video_start_time
        frame_count += 1

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            canvas_alpha = np.zeros((h, w), dtype=np.uint8)
            buttons = build_toolbar_buttons(w)
            tray = o3.build_tray(HEADER_HEIGHT, h)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(t * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # Face detection every Nth frame only (and only if a cascade actually
        # loaded — never crash the app over a missing XML)
        if robo_mode and face_cascade is not None and frame_count % FACE_DETECT_EVERY_N_FRAMES == 0:
            try:
                gray_small = cv2.cvtColor(cv2.resize(frame, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
                faces_small = face_cascade.detectMultiScale(gray_small, 1.2, 5, minSize=(40, 40))
                cached_faces = [(x * 2, y * 2, fw_ * 2, fh_ * 2) for (x, y, fw_, fh_) in faces_small]
            except cv2.error as e:
                print(f"Face detection failed ({e}); disabling face lock-on.")
                face_cascade = None
                cached_faces = []

        gesture = "NONE"
        cursor_pos = None
        just_locked = False
        hand_tracked = False
        track_score = None
        hud_layer = np.zeros_like(frame)

        if result.hand_landmarks:
            hand_tracked = True
            hand_landmarks = result.hand_landmarks[0]
            handedness_label = "Right"
            if result.handedness:
                cat = result.handedness[0][0]
                handedness_label = cat.category_name
                track_score = getattr(cat, "score", None)

            lm_list = get_landmark_list(hand_landmarks, w, h)
            fingers = fingers_up(lm_list, handedness_label)
            raw_gesture = classify_gesture(fingers)

            # Debounce: a mode only changes after it's been seen for N
            # consecutive frames. Without this, a single misread frame while
            # writing chops the stroke in half.
            if raw_gesture == stable_gesture:
                pending_gesture, pending_count = raw_gesture, 0
            elif raw_gesture == pending_gesture:
                pending_count += 1
                if pending_count >= GESTURE_DEBOUNCE_FRAMES:
                    stable_gesture, pending_count = raw_gesture, 0
            else:
                pending_gesture, pending_count = raw_gesture, 1
            gesture = stable_gesture

            index_tip = lm_list[8]
            middle_tip = lm_list[12]

            if show_skeleton:
                draw_hand_skeleton(hud_layer, lm_list, HUD_CYAN, HUD_CYAN_DIM, tip_color=HUD_AMBER)

            # ================= 3D OBJECT MODE =================
            # Uses its own classifier so enabling 3D can never change how
            # ordinary 2D drawing behaves.
            if mode_3d:
                stroke.lift()
                g3 = o3.classify_3d_gesture(fingers)
                gesture = {"MOVE": "MOVE", "SCALE": "SCALE",
                           "MOUSE": "MOUSE", "IDLE": "STOP"}[g3]
                thumb_tip = lm_list[4]

                if g3 == "MOVE":
                    x, y = index_tip
                    if y > HEADER_HEIGHT:
                        # grab whatever is under the fingertip, else keep the
                        # current selection and drag that
                        picked = scene.pick(x, y)
                        target = picked or scene.selected
                        if target is not None:
                            target.move_to(x, y)
                    cv2.circle(hud_layer, index_tip, 10, HUD_AMBER, 2, cv2.LINE_AA)
                    cv2.circle(hud_layer, index_tip, 3, HUD_WHITE, -1, cv2.LINE_AA)
                    smooth_cursor = None
                    pinch_tap_times.clear()

                elif g3 == "SCALE":
                    if scene.selected is not None:
                        spread = distance(thumb_tip, index_tip)
                        scene.selected.set_size(o3.spread_to_size(spread))
                        o3.draw_scale_indicator(hud_layer, thumb_tip, index_tip,
                                                scene.selected, HUD_CYAN, HUD_AMBER)
                    smooth_cursor = None
                    pinch_tap_times.clear()

                elif g3 == "MOUSE":
                    raw_x = (index_tip[0] + middle_tip[0]) // 2
                    raw_y = (index_tip[1] + middle_tip[1]) // 2
                    if smooth_cursor is None:
                        smooth_cursor = (raw_x, raw_y)
                    else:
                        sx = smooth_cursor[0] + (raw_x - smooth_cursor[0]) / SMOOTHENING
                        sy = smooth_cursor[1] + (raw_y - smooth_cursor[1]) / SMOOTHENING
                        smooth_cursor = (int(sx), int(sy))
                    cursor_pos = smooth_cursor

                    is_pinched = distance(index_tip, middle_tip) < PINCH_THRESHOLD
                    if is_pinched and not was_pinched:
                        pinch_tap_times.append(time.time())
                        if len(pinch_tap_times) == 2 and \
                                (pinch_tap_times[1] - pinch_tap_times[0]) <= DOUBLE_TAP_WINDOW:
                            just_locked = True
                            item = o3.tray_item_at(tray, *cursor_pos)
                            btn = button_at(buttons, *cursor_pos)
                            if item:
                                if item["kind"] == "delete":
                                    scene.delete_selected()
                                    status_message = "OBJECT DELETED"
                                else:
                                    active_kind = item["kind"]
                                    scene.spawn(active_kind, w // 2, h // 2)
                                    status_message = f"{active_kind.upper()} PLACED"
                                status_message_until = time.time() + 1.5
                            elif btn:
                                if btn["type"] == "3d":
                                    mode_3d = False
                                    status_message = "3D MODE OFF"
                                elif btn["type"] == "clear":
                                    scene.clear()
                                    status_message = "SCENE CLEARED"
                                elif btn["type"] == "robo":
                                    robo_mode = not robo_mode
                                    status_message = f"ROBOTIC SCREEN {'ONLINE' if robo_mode else 'OFFLINE'}"
                                elif btn["type"] == "skel":
                                    show_skeleton = not show_skeleton
                                    status_message = f"SKELETON {'ON' if show_skeleton else 'OFF'}"
                                elif btn["type"] == "save":
                                    status_message = save_canvas(canvas, canvas_alpha).upper()
                                status_message_until = time.time() + 1.5
                            else:
                                # double-tap on empty space picks an object
                                if scene.pick(*cursor_pos):
                                    status_message = "OBJECT SELECTED"
                                    status_message_until = time.time() + 1.0
                            pinch_tap_times.clear()
                    was_pinched = is_pinched
                    draw_reticle(hud_layer, cursor_pos,
                                 HUD_AMBER if just_locked else HUD_CYAN,
                                 rotation_deg=(t * 90) % 360, locked=just_locked)
                else:
                    smooth_cursor = None
                    pinch_tap_times.clear()

            # ---------------- DRAW ----------------
            elif gesture == "DRAW":
                x, y = index_tip
                if y > HEADER_HEIGHT:
                    # Feed the raw fingertip to the stroke engine; it returns
                    # smoothed, curve-interpolated segments to draw.
                    for a, b in stroke.update((x, y), t):
                        cv2.line(canvas, a, b, current_color, BRUSH_THICKNESS, cv2.LINE_AA)
                        cv2.line(canvas_alpha, a, b, 255, BRUSH_THICKNESS, cv2.LINE_AA)
                    # Round caps stop the "sausage link" look at segment joins.
                    if stroke.p_prev is not None:
                        r = BRUSH_THICKNESS // 2
                        cv2.circle(canvas, stroke.p_prev, r, current_color, -1, cv2.LINE_AA)
                        cv2.circle(canvas_alpha, stroke.p_prev, r, 255, -1, cv2.LINE_AA)
                    nib = stroke.p_prev or (x, y)
                else:
                    stroke.lift()          # over the toolbar = pen up
                    nib = (x, y)
                # Nib indicator follows the SMOOTHED point, so what you see is
                # exactly where ink lands.
                cv2.circle(hud_layer, nib, BRUSH_THICKNESS + 6, current_color, -1, cv2.LINE_AA)
                cv2.circle(hud_layer, nib, BRUSH_THICKNESS + 10, HUD_WHITE, 1, cv2.LINE_AA)
                smooth_cursor = None
                pinch_tap_times.clear()

            # ---------------- ERASE (open palm -> mandala) ----------------
            elif gesture == "ERASE":
                x, y = index_tip
                palm_c, palm_r = palm_center_and_radius(lm_list)
                draw_palm_mandala(hud_layer, palm_c, palm_r, t, score=track_score)
                cv2.circle(hud_layer, (x, y), ERASER_RADIUS, HUD_CYAN, 2, cv2.LINE_AA)
                if y > HEADER_HEIGHT:
                    cv2.circle(canvas, (x, y), ERASER_RADIUS, (0, 0, 0), -1)
                    cv2.circle(canvas_alpha, (x, y), ERASER_RADIUS, 0, -1)
                stroke.lift()
                smooth_cursor = None
                pinch_tap_times.clear()

            # ---------------- MOUSE / SELECT ----------------
            elif gesture == "MOUSE":
                stroke.lift()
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

                if is_pinched and not was_pinched:
                    now = time.time()
                    pinch_tap_times.append(now)
                    if len(pinch_tap_times) == 2 and (pinch_tap_times[1] - pinch_tap_times[0]) <= DOUBLE_TAP_WINDOW:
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
                                canvas_alpha[:] = 0
                                status_message = "CANVAS WIPED"
                            elif btn["type"] == "save":
                                status_message = save_canvas(canvas, canvas_alpha).upper()
                            elif btn["type"] == "robo":
                                robo_mode = not robo_mode
                                status_message = f"ROBOTIC SCREEN {'ONLINE' if robo_mode else 'OFFLINE'}"
                            elif btn["type"] == "skel":
                                show_skeleton = not show_skeleton
                                status_message = f"SKELETON {'ON' if show_skeleton else 'OFF'}"
                            elif btn["type"] == "3d":
                                mode_3d = True
                                status_message = "3D MODE ON - PICK A SHAPE"
                            status_message_until = time.time() + 1.5
                        pinch_tap_times.clear()

                was_pinched = is_pinched

                reticle_rot = (t * 90) % 360
                draw_reticle(hud_layer, cursor_pos, HUD_AMBER if just_locked else HUD_CYAN,
                             rotation_deg=reticle_rot, locked=just_locked)

            # ---------------- STOP ----------------
            else:
                stroke.lift()
                smooth_cursor = None
                pinch_tap_times.clear()

        else:
            # No hand in frame: pen up, and reset the debounce so a
            # re-entering hand doesn't inherit a stale mode.
            stroke.lift()
            stable_gesture = pending_gesture = "NONE"
            pending_count = 0
            smooth_cursor = None
            pinch_tap_times.clear()

        # ---- merge canvas onto live frame (premultiplied alpha) ----
        # The old approach thresholded the canvas to a hard binary mask, which
        # threw away every anti-aliased edge pixel and left strokes visibly
        # jagged. canvas_alpha tracks true coverage, so edges blend properly.
        inv_alpha3 = cv2.cvtColor(cv2.bitwise_not(canvas_alpha), cv2.COLOR_GRAY2BGR)
        frame = cv2.multiply(frame, inv_alpha3, scale=1.0 / 255.0)
        frame = cv2.add(frame, canvas)

        # ---- 3D scene (drawn into the glow layer so it emits light) ----
        if mode_3d:
            scene.update(max(t - prev_frame_t, 0.0))
            o3.draw_scene(hud_layer, scene, HUD_CYAN, HUD_AMBER, t)
        prev_frame_t = t

        # ---- ambient HUD chrome ----
        draw_corner_brackets(hud_layer, HUD_CYAN_DIM)
        draw_scanline(hud_layer, HUD_CYAN_DIM, t, h, w)

        # ---- robotic screen mode extras ----
        if robo_mode:
            draw_face_lockon(hud_layer, cached_faces, t)
            draw_network_graphic(hud_layer, h, t)

        # ---- composite the glow layer once ----
        frame = cv2.add(frame, hud_layer)

        # ---- panels (drawn opaque, on top) ----
        hover_x = cursor_pos[0] if cursor_pos else None
        if mode_3d:
            hover_item = o3.tray_item_at(tray, *cursor_pos) if cursor_pos else None
            o3.draw_tray(frame, tray, active_kind, HUD_PANEL, HUD_CYAN, HUD_AMBER,
                         hover_item, t)
        frame = draw_toolbar(frame, buttons, gesture, current_color, hover_x, t,
                             robo_on=robo_mode, skel_on=show_skeleton,
                             mode3d_on=mode_3d)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time

        if robo_mode:
            draw_system_status(frame, w, gesture, len(cached_faces), hand_tracked,
                               backend_label, fps)
        draw_status_panel(frame, gesture, fps, backend_label, status_message,
                          time.time() < status_message_until)

        cv2.imshow("Finger HUD :: Real-Time Finger Writing System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            canvas[:] = 0
            canvas_alpha[:] = 0
        elif key == ord('s'):
            status_message = save_canvas(canvas, canvas_alpha).upper()
            status_message_until = time.time() + 1.5
        elif key == ord('r'):
            robo_mode = not robo_mode
        elif key == ord('k'):
            show_skeleton = not show_skeleton
        elif key == ord('3'):
            mode_3d = not mode_3d
        elif key == ord('x'):
            scene.delete_selected()

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


def save_canvas(canvas, canvas_alpha=None):
    """
    Save the drawing (strokes on a clean white background) to disk.
    Uses the alpha coverage mask when available so exported strokes keep
    their anti-aliased edges instead of coming out jagged.
    """
    white_bg = np.full_like(canvas, 255)
    if canvas_alpha is not None:
        a3 = cv2.cvtColor(canvas_alpha, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        white_bg = (white_bg * (1 - a3) + canvas.astype(np.float32) * a3).astype(np.uint8)
    else:
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 15
        white_bg[mask] = canvas[mask]

    filename = f"drawing_{time.strftime('%Y%m%d_%H%M%S')}.png"
    filepath = os.path.join(SAVE_DIR, filename)
    cv2.imwrite(filepath, white_bg)
    return f"Saved: {filename}"


if __name__ == "__main__":
    main()