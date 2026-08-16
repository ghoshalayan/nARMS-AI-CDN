"""
Drawing engine — the part that turns noisy fingertip positions into clean strokes.

Three problems have to be solved for handwriting to look right:

1. JITTER — the raw landmark wobbles a few px every frame even when your
   hand is still. A plain EMA fixes jitter but adds lag when you move fast,
   which rounds off corners and makes letters mushy. Solution: the
   **One Euro filter** (Casiez et al., CHI 2012), which adapts its cutoff to
   hand speed — heavy smoothing when slow (kills jitter), light smoothing
   when fast (kills lag).

2. ANGULAR POLYLINES — connecting raw samples with straight segments makes
   curves look faceted. Solution: **quadratic Bézier through midpoints**, the
   standard trick in drawing apps — every segment is a curve, and the curve
   is C1-continuous with its neighbours.

3. TELEPORT STREAKS — if tracking drops and re-acquires elsewhere, a straight
   line rips across the canvas. Solution: a **jump guard** that breaks the
   stroke instead of connecting implausible distances.

All of it is pure, camera-free logic, so it can be unit tested (see
tests/test_drawing_engine.py).
"""

import math


class OneEuroFilter:
    """
    Adaptive low-pass filter for noisy signals (Casiez, Roussel & Vogel, 2012).

    min_cutoff : lower  -> more smoothing when the hand is still (less jitter)
    beta       : higher -> less smoothing when the hand moves fast (less lag)
    """

    def __init__(self, min_cutoff=0.5, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def __call__(self, x, t):
        x = float(x)
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x

        dt = t - self.t_prev
        if dt <= 0:
            dt = 1e-3
        self.t_prev = t

        # 1. filter the derivative (speed estimate)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        self.dx_prev = dx_hat

        # 2. speed-adaptive cutoff, then filter the value
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat


class PointFilter:
    """One Euro filter applied independently to x and y."""

    def __init__(self, min_cutoff=0.5, beta=0.05):
        self.fx = OneEuroFilter(min_cutoff, beta)
        self.fy = OneEuroFilter(min_cutoff, beta)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, point, t):
        return (int(round(self.fx(point[0], t))), int(round(self.fy(point[1], t))))


def midpoint(p1, p2):
    return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)


def quad_bezier_points(p0, p1, p2, steps=8):
    """
    Sample a quadratic Bézier: p0 -> p2 with control point p1.
    Used to render each stroke segment as a curve rather than a facet.
    """
    pts = []
    for i in range(steps + 1):
        s = i / steps
        inv = 1 - s
        x = inv * inv * p0[0] + 2 * inv * s * p1[0] + s * s * p2[0]
        y = inv * inv * p0[1] + 2 * inv * s * p1[1] + s * s * p2[1]
        pts.append((int(round(x)), int(round(y))))
    return pts


class StrokeEngine:
    """
    Converts a stream of raw fingertip samples into smooth stroke segments.

    Call `update(raw_point, t)` each frame while drawing, and `lift()` when
    the pen goes up (gesture changed, hand lost, or finger over the toolbar).

    `update` returns a list of point-pairs to draw as connected line
    segments, already smoothed and curve-interpolated — or an empty list if
    there's nothing to draw yet this frame.
    """

    def __init__(self, min_cutoff=0.5, beta=0.05, max_jump=180, bezier_steps=8):
        self.filter = PointFilter(min_cutoff, beta)
        self.max_jump = max_jump
        self.bezier_steps = bezier_steps
        self.p_prev = None          # previous filtered sample
        self.mid_prev = None        # previous midpoint (curve anchor)

    def lift(self):
        """Pen up: end the current stroke and reset the filter state."""
        self.filter.reset()
        self.p_prev = None
        self.mid_prev = None

    def update(self, raw_point, t):
        p = self.filter(raw_point, t)

        # First sample of a new stroke — nothing to connect to yet.
        if self.p_prev is None:
            self.p_prev = p
            self.mid_prev = p
            return []

        # Jump guard: an implausible leap means tracking glitched, not that
        # the user drew a line across the screen. Break the stroke.
        d = math.hypot(p[0] - self.p_prev[0], p[1] - self.p_prev[1])
        if d > self.max_jump:
            self.filter.reset()
            filtered_restart = self.filter(raw_point, t)
            self.p_prev = filtered_restart
            self.mid_prev = filtered_restart
            return []

        # Quadratic Bézier through midpoints: curve from the previous midpoint
        # to the new midpoint, bending around the actual sample p_prev.
        mid = midpoint(self.p_prev, p)
        curve = quad_bezier_points(self.mid_prev, self.p_prev, mid, self.bezier_steps)
        segments = list(zip(curve[:-1], curve[1:]))

        self.mid_prev = mid
        self.p_prev = p
        return segments
