# Real-Time Finger Writing System ✋✍️

Draw in the air and see it appear on screen — a virtual pen powered by your
webcam, OpenCV, and MediaPipe hand tracking. No touchscreen, no stylus, just
your hand.

## How it works

MediaPipe Hands tracks 21 landmarks on your hand every frame. The script
checks which fingers are extended and classifies that into a gesture, then
reacts accordingly.

| Gesture | Hand shape | Action |
|---|---|---|
| ✍️ **Draw** | Only index finger up | Draws a trail following your fingertip |
| ✊ **Stop** | Fist (all fingers down) | Pen up — nothing happens |
| 🖐️ **Erase** | Open palm (all fingers up) | Wipes the canvas wherever your fingertip moves |
| ✌️ **Mouse mode** | Index + middle finger up | Moves an on-screen cursor. Pinch the two tips together **twice quickly** (within ~0.6s) to "double-tap" and click a toolbar button |

The toolbar at the top has 5 colors, an **Eraser** shortcut, **Clear**
(wipes everything), and **Save** (exports your drawing as a PNG).

Keyboard backups, in case a gesture misfires: `q`/`Esc` quit, `c` clear,
`s` save.

## Setup

This needs a real webcam, so it must run on your own machine — it won't work
inside a sandboxed/cloud notebook without camera access.

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
python finger_writing.py
```

Tested against `opencv-python` 4.8+ and `mediapipe` 0.10+. If MediaPipe
fails to install, make sure you're on Python 3.9–3.11 (MediaPipe doesn't
yet support every latest Python version on every OS).

## Tuning

All the constants that control feel are at the top of `finger_writing.py`:

- `BRUSH_THICKNESS` / `ERASER_RADIUS` — pen and eraser size
- `PINCH_THRESHOLD` — how close index+middle tips must get to count as a pinch
- `DOUBLE_TAP_WINDOW` — max time between the two pinches to count as a double-tap
- `SMOOTHENING` — higher = smoother but laggier cursor in mouse mode
- `min_detection_confidence` / `min_tracking_confidence` (in `main()`) — raise
  these if you get false hand detections, lower them if tracking drops out

## Tips for reliable tracking

- Good, even lighting on your hand helps a lot — avoid strong backlight.
- Keep your whole hand in frame; MediaPipe struggles if fingers are cropped off.
- The "Draw" and "Erase" gestures look similar in a rush — make sure your
  ring and pinky are clearly up (open palm) or clearly down (index only).
- Saved drawings land in `saved_drawings/` as timestamped PNGs on a white
  background.

## Possible extensions

- Multi-hand support (currently locked to 1 hand for stability)
- Variable brush size based on pinch distance
- Undo (keep a stack of canvas snapshots)
- Shape recognition (turn rough circles/lines into perfect shapes)
- Export strokes as SVG instead of a raster PNG
