"""
3D object layer — selection tray, placement, scaling and movement.

This module adds wireframe 3D objects (cube / sphere) that you pick from a
tray, then manipulate with your hand. It is deliberately self-contained and
free of OpenCV *capture* code so the maths can be unit tested (see
tests/test_objects3d.py).

WHAT'S ACTUALLY 3D HERE
----------------------
Each shape stores vertices in **object space** (centred on the origin, unit
sized). Every frame we:

  1. scale by the object's size
  2. rotate around Y and X (spin animation + user tilt)
  3. translate to the object's world position, with a camera distance in z
  4. project to 2D with a perspective divide:  x' = f*x/z
  5. draw edges, dimmed by depth so far edges recede

That's the whole classical graphics pipeline in miniature — the same
model → view → projection chain a GPU runs, just done by hand in numpy-free
Python because we only have a few dozen vertices.

GESTURES (only active while 3D mode is on)
------------------------------------------
  Index only, thumb tucked   -> MOVE   : object follows your fingertip
                                          (move left/right, up/down)
  Index + thumb extended     -> SCALE  : thumb-to-index distance sets size
  Index + middle             -> MOUSE  : tray / toolbar selection (unchanged)
  Fist                       -> IDLE
  Open palm                  -> IDLE (erase is disabled in 3D mode)

Note these are classified by `classify_3d_gesture()`, NOT by the 2D
`classify_gesture()`. Keeping them separate means enabling 3D mode can't
change how ordinary drawing behaves.
"""

import math

# ---------------------------------------------------------------------------
# TUNING
# ---------------------------------------------------------------------------
CAMERA_DISTANCE = 600.0     # how far the camera sits from z=0 (world units)
FOCAL_LENGTH = 600.0        # larger = flatter / more telephoto
SPIN_SPEED = 35.0           # degrees per second of idle rotation

MIN_SIZE = 25.0             # smallest object radius (world units)
MAX_SIZE = 260.0            # largest object radius
SCALE_MIN_SPREAD = 30.0     # thumb-index distance (px) mapped to MIN_SIZE
SCALE_MAX_SPREAD = 260.0    # thumb-index distance (px) mapped to MAX_SIZE

PICK_RADIUS_FACTOR = 1.3    # how close the fingertip must be to grab a shape

SHAPE_KINDS = ("cube", "sphere")


# ---------------------------------------------------------------------------
# GEOMETRY  (object space: centred on origin, roughly unit sized)
# ---------------------------------------------------------------------------
def cube_geometry():
    """8 corners, 12 edges."""
    verts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                verts.append((sx, sy, sz))
    edges = []
    for i in range(8):
        for j in range(i + 1, 8):
            # neighbours differ in exactly one coordinate
            diff = sum(1 for a, b in zip(verts[i], verts[j]) if a != b)
            if diff == 1:
                edges.append((i, j))
    return verts, edges


def sphere_geometry(stacks=6, slices=12):
    """
    Latitude/longitude wireframe. Vertex count is kept low on purpose —
    this is drawn with CPU line calls every frame, so a 500-vertex sphere
    would be a real FPS cost for no visual gain at HUD line weights.
    """
    verts = []
    ring_start = []
    for i in range(1, stacks):                 # skip the two poles for now
        phi = math.pi * i / stacks             # 0..pi from north pole
        y = math.cos(phi)
        r = math.sin(phi)
        ring_start.append(len(verts))
        for j in range(slices):
            theta = 2 * math.pi * j / slices
            verts.append((r * math.cos(theta), y, r * math.sin(theta)))
    north = len(verts); verts.append((0.0, 1.0, 0.0))
    south = len(verts); verts.append((0.0, -1.0, 0.0))

    edges = []
    n_rings = stacks - 1
    for ri in range(n_rings):
        s = ring_start[ri]
        for j in range(slices):                # horizontal ring
            edges.append((s + j, s + (j + 1) % slices))
        if ri + 1 < n_rings:                   # vertical connectors
            s2 = ring_start[ri + 1]
            for j in range(slices):
                edges.append((s + j, s2 + j))
    for j in range(slices):                    # caps
        edges.append((north, ring_start[0] + j))
        edges.append((south, ring_start[n_rings - 1] + j))
    return verts, edges


GEOMETRY = {
    "cube": cube_geometry(),
    "sphere": sphere_geometry(),
}


# ---------------------------------------------------------------------------
# TRANSFORM + PROJECTION
# ---------------------------------------------------------------------------
def rotate_y(p, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = p
    return (c * x + s * z, y, -s * x + c * z)


def rotate_x(p, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = p
    return (x, c * y - s * z, s * y + c * z)


def project(p, screen_x, screen_y, focal=FOCAL_LENGTH, cam_dist=CAMERA_DISTANCE):
    """
    Perspective-project a camera-space point to screen pixels.

    Returns (x_px, y_px, depth). Depth is the z distance from the camera and
    is used for painter-style dimming. Points at or behind the camera are
    clamped to a tiny positive z so the divide never explodes.
    """
    x, y, z = p
    zc = z + cam_dist
    if zc < 1.0:
        zc = 1.0
    return (int(round(screen_x + focal * x / zc)),
            int(round(screen_y - focal * y / zc)),   # screen y grows downward
            zc)


# ---------------------------------------------------------------------------
# SHAPE
# ---------------------------------------------------------------------------
class Shape3D:
    """One placed object: a kind, a screen position, a size and a rotation."""

    def __init__(self, kind, x, y, size=70.0):
        if kind not in SHAPE_KINDS:
            raise ValueError(f"unknown shape kind: {kind}")
        self.kind = kind
        self.x = float(x)
        self.y = float(y)
        self.size = float(clamp(size, MIN_SIZE, MAX_SIZE))
        self.spin = 0.0          # animated yaw
        self.tilt = -18.0        # fixed pitch, so cubes read as 3D not square

    def set_size(self, size):
        self.size = float(clamp(size, MIN_SIZE, MAX_SIZE))

    def move_to(self, x, y):
        self.x, self.y = float(x), float(y)

    def screen_radius(self):
        """
        Approximate on-screen radius in px, for hit-testing and tray layout.
        A point at distance `size` from the centre projects to
        focal*size/cam_dist px.
        """
        return FOCAL_LENGTH * self.size / CAMERA_DISTANCE

    def projected(self):
        """Return (points, edges) with points as (x_px, y_px, depth)."""
        verts, edges = GEOMETRY[self.kind]
        pts = []
        for v in verts:
            p = (v[0] * self.size, v[1] * self.size, v[2] * self.size)
            p = rotate_y(p, self.spin)
            p = rotate_x(p, self.tilt)
            pts.append(project(p, self.x, self.y))
        return pts, edges

    def contains(self, px, py):
        r = self.screen_radius() * PICK_RADIUS_FACTOR
        return math.hypot(px - self.x, py - self.y) <= r


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# ---------------------------------------------------------------------------
# SCENE
# ---------------------------------------------------------------------------
class Scene3D:
    """Holds the placed shapes and which one is currently selected."""

    def __init__(self, max_shapes=8):
        self.shapes = []
        self.selected = None
        self.max_shapes = max_shapes

    def spawn(self, kind, x, y, size=70.0):
        """Add a shape and make it the selected one (oldest evicted if full)."""
        shape = Shape3D(kind, x, y, size)
        self.shapes.append(shape)
        if len(self.shapes) > self.max_shapes:
            dropped = self.shapes.pop(0)
            if self.selected is dropped:
                self.selected = None
        self.selected = shape
        return shape

    def pick(self, x, y):
        """
        Select the topmost shape under a point, or None. Iterates in reverse
        so the most recently placed shape wins when shapes overlap.
        """
        for shape in reversed(self.shapes):
            if shape.contains(x, y):
                self.selected = shape
                return shape
        return None

    def delete_selected(self):
        if self.selected in self.shapes:
            self.shapes.remove(self.selected)
        self.selected = self.shapes[-1] if self.shapes else None

    def clear(self):
        self.shapes.clear()
        self.selected = None

    def update(self, dt):
        """Advance the idle spin animation."""
        for s in self.shapes:
            s.spin = (s.spin + SPIN_SPEED * dt) % 360


# ---------------------------------------------------------------------------
# GESTURES  (3D mode only — deliberately separate from the 2D classifier)
# ---------------------------------------------------------------------------
def classify_3d_gesture(fingers):
    """
    fingers = [thumb, index, middle, ring, pinky] booleans.
    Returns "SCALE", "MOVE", "MOUSE" or "IDLE".

    The thumb is what distinguishes MOVE from SCALE, which is why 3D mode
    needs its own classifier: the 2D one ignores the thumb entirely.
    """
    thumb, index, middle, ring, pinky = fingers
    if index and middle and not ring and not pinky:
        return "MOUSE"
    if index and not middle and not ring and not pinky:
        return "SCALE" if thumb else "MOVE"
    return "IDLE"


def spread_to_size(spread_px):
    """
    Map thumb-to-index tip distance onto an object size, linearly between
    the configured spread and size ranges, clamped at both ends.
    """
    t = (spread_px - SCALE_MIN_SPREAD) / (SCALE_MAX_SPREAD - SCALE_MIN_SPREAD)
    t = clamp(t, 0.0, 1.0)
    return MIN_SIZE + t * (MAX_SIZE - MIN_SIZE)


# ---------------------------------------------------------------------------
# TRAY LAYOUT
# ---------------------------------------------------------------------------
def build_tray(header_height, frame_height, slot=96, margin=16):
    """
    Vertical selection tray down the left edge, below the toolbar.
    Returns a list of {kind, x1, y1, x2, y2} hit-boxes.
    """
    items = []
    y = header_height + margin
    for kind in SHAPE_KINDS:
        items.append({"kind": kind, "x1": margin, "y1": y,
                      "x2": margin + slot, "y2": y + slot})
        y += slot + margin
    items.append({"kind": "delete", "x1": margin, "y1": y,
                  "x2": margin + slot, "y2": y + slot})
    return items


def tray_item_at(tray, x, y):
    for item in tray:
        if item["x1"] <= x < item["x2"] and item["y1"] <= y < item["y2"]:
            return item
    return None


# ---------------------------------------------------------------------------
# RENDERING  (needs cv2; kept at the bottom so the maths above stays portable)
# ---------------------------------------------------------------------------
import cv2  # noqa: E402  (intentionally imported after the pure-maths section)


def _shade(color, factor):
    """Scale a BGR colour toward black. Used for depth cueing."""
    return tuple(int(clamp(c * factor, 0, 255)) for c in color)


def draw_shape(overlay, shape, color, accent, selected=False, t=0.0):
    """
    Render one wireframe shape with depth-cued edges.

    Edges are sorted far-to-near and drawn with brightness proportional to
    depth, so the back of the object recedes. This is the painter's
    algorithm — the cheapest possible way to fake occlusion without a
    z-buffer, and it's enough for wireframes.
    """
    pts, edges = shape.projected()
    if not pts:
        return

    depths = [p[2] for p in pts]
    dmin, dmax = min(depths), max(depths)
    dspan = max(dmax - dmin, 1e-6)

    ordered = sorted(edges, key=lambda e: -(pts[e[0]][2] + pts[e[1]][2]))
    for i, j in ordered:
        a, b = pts[i], pts[j]
        mid_depth = (a[2] + b[2]) / 2
        near = 1.0 - (mid_depth - dmin) / dspan       # 1 = closest, 0 = farthest
        factor = 0.32 + 0.68 * near
        thickness = 2 if near > 0.55 else 1
        cv2.line(overlay, (a[0], a[1]), (b[0], b[1]),
                 _shade(color, factor), thickness, cv2.LINE_AA)

    # vertices as small nodes, brighter when nearer
    for p in pts:
        near = 1.0 - (p[2] - dmin) / dspan
        if near > 0.5:
            cv2.circle(overlay, (p[0], p[1]), 2, _shade(accent, 0.5 + 0.5 * near),
                       -1, cv2.LINE_AA)

    if selected:
        r = int(shape.screen_radius() * 1.35)
        cx, cy = int(shape.x), int(shape.y)
        rot = (t * 70) % 360
        # rotating dashed selection ring
        for k in range(4):
            start = k * 90 + rot
            cv2.ellipse(overlay, (cx, cy), (r, r), 0, start, start + 55,
                        accent, 2, cv2.LINE_AA)
        # corner brackets
        L = max(10, r // 4)
        for (dx, dy) in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            px, py = cx + dx * r, cy + dy * r
            cv2.line(overlay, (px, py), (px - dx * L, py), accent, 2, cv2.LINE_AA)
            cv2.line(overlay, (px, py), (px, py - dy * L), accent, 2, cv2.LINE_AA)


def draw_scene(overlay, scene, color, accent, t=0.0):
    """
    Draw every shape, farthest-first. All shapes share z=0 here, so we sort
    by size as a proxy: bigger reads as nearer, so it should paint last.
    """
    for shape in sorted(scene.shapes, key=lambda s: s.size):
        draw_shape(overlay, shape, color, accent,
                   selected=(shape is scene.selected), t=t)


def draw_tray(frame, tray, active_kind, panel_color, line_color, accent,
              hover_item=None, t=0.0):
    """Selection tray with live-rotating preview icons of each shape."""
    for item in tray:
        x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        is_active = item["kind"] == active_kind
        is_hover = hover_item is item

        sub = frame[y1:y2, x1:x2]
        if sub.size:
            dark = sub.copy()
            dark[:] = panel_color
            cv2.addWeighted(dark, 0.72, sub, 0.28, 0, sub)

        border = accent if is_active else line_color
        cv2.rectangle(frame, (x1, y1), (x2, y2), border, 2 if is_active else 1, cv2.LINE_AA)
        for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y2, -1, -1)):
            cv2.line(frame, (px, py), (px + dx * 10, py), border, 2, cv2.LINE_AA)
            cv2.line(frame, (px, py), (px, py + dy * 10), border, 2, cv2.LINE_AA)

        if item["kind"] == "delete":
            cv2.line(frame, (cx - 16, cy - 16), (cx + 16, cy + 16), line_color, 2, cv2.LINE_AA)
            cv2.line(frame, (cx + 16, cy - 16), (cx - 16, cy + 16), line_color, 2, cv2.LINE_AA)
            label = "DEL"
        else:
            icon = Shape3D(item["kind"], cx, cy, size=26)
            icon.spin = (t * 45) % 360
            draw_shape(frame, icon, line_color, accent)
            label = item["kind"].upper()

        cv2.putText(frame, label, (x1 + 6, y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    accent if is_active else line_color, 1, cv2.LINE_AA)

        if is_hover:
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3),
                          (255, 255, 255), 1, cv2.LINE_AA)


def draw_scale_indicator(overlay, thumb_tip, index_tip, shape, color, accent):
    """Visual feedback while scaling: a measured line between thumb and index."""
    cv2.line(overlay, thumb_tip, index_tip, accent, 2, cv2.LINE_AA)
    for p in (thumb_tip, index_tip):
        cv2.circle(overlay, p, 7, accent, -1, cv2.LINE_AA)
        cv2.circle(overlay, p, 11, color, 1, cv2.LINE_AA)
    mx = (thumb_tip[0] + index_tip[0]) // 2
    my = (thumb_tip[1] + index_tip[1]) // 2
    pct = int(round((shape.size - MIN_SIZE) / (MAX_SIZE - MIN_SIZE) * 100))
    cv2.putText(overlay, f"SIZE {pct}%", (mx + 14, my - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
