# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport overlay: path, dots, keys, labels, speed graph and ease pad."""
import math
import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from . import core, ghosts
from .state import S

KEY = (1.0, 0.86, 0.32, 1.0)
KEY_SEL = (1.0, 1.0, 1.0, 1.0)
H_IN = (0.36, 0.66, 1.0, 1.0)
H_OUT = (1.0, 0.58, 0.24, 1.0)
INK = (0.055, 0.06, 0.085, 0.88)
TEXT = (0.93, 0.94, 0.97, 1.0)
MUTED = (0.62, 0.65, 0.73, 1.0)
AXES = ((1.0, 0.27, 0.34, 1.0), (0.55, 0.86, 0.16, 1.0), (0.22, 0.56, 1.0, 1.0))

_STOPS = np.array((0.0, 0.5, 1.0, 1.5, 2.0))
_RAMP = np.array(((0.20, 0.35, 1.0), (0.12, 0.72, 0.98), (0.25, 0.92, 0.55),
                  (1.0, 0.80, 0.20), (1.0, 0.24, 0.28)))


def speed_colors(v, avg):
    r = np.asarray(v) / avg if avg > 1e-9 else np.zeros(len(v))
    return np.stack([np.interp(r, _STOPS, _RAMP[:, i]) for i in range(3)], 1)


def scale():
    return bpy.context.preferences.system.ui_scale


# ------------------------------------------------------------------ 2D shapes

class Shapes:
    """Collects anti-aliased 2D shapes and draws them in one batch."""

    def __init__(self):
        self.v, self.c = [], []

    def _fan(self, centres, ring, colors, soft=1.0):
        """Same convex outline (n, 2) stamped at every centre, with a soft edge."""
        centres = np.asarray(centres, float).reshape(-1, 2)
        ok = np.isfinite(centres).all(1)
        colors = np.broadcast_to(np.asarray(colors, float), (len(centres), 4))[ok]
        centres = centres[ok]
        if not len(centres):
            return
        n = len(ring)
        nxt = np.roll(ring, -1, 0)
        mid = ring.mean(0)
        def grow(p):
            d = p - mid
            return p + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6) * soft
        o, on = grow(ring), grow(nxt)
        tri = np.concatenate((
            np.stack((np.broadcast_to(mid, ring.shape), ring, nxt), 1).reshape(-1, 2),
            np.stack((ring, o, on), 1).reshape(-1, 2),
            np.stack((ring, on, nxt), 1).reshape(-1, 2)))
        a = np.concatenate((np.ones(3 * n), np.tile((1.0, 0, 0), n), np.tile((1.0, 0, 1.0), n)))
        self.v.append((centres[:, None] + tri[None]).reshape(-1, 2))
        col = np.repeat(colors[:, None], len(tri), 1)
        col[..., 3] *= a
        self.c.append(col.reshape(-1, 4))

    def circles(self, centres, r, colors, seg=16):
        t = np.linspace(0, 2 * math.pi, seg, endpoint=False)
        self._fan(centres, np.stack((np.cos(t), np.sin(t)), 1) * r, colors)

    def diamonds(self, centres, r, colors):
        self._fan(centres, np.array(((r, 0), (0, r), (-r, 0), (0, -r)), float), colors)

    def rect(self, x0, y0, x1, y1, color, radius=5.0):
        radius = min(radius, abs(x1 - x0) / 2, abs(y1 - y0) / 2)
        pts = []
        for cx, cy, s in ((x1 - radius, y1 - radius, 0), (x0 + radius, y1 - radius, 1),
                          (x0 + radius, y0 + radius, 2), (x1 - radius, y0 + radius, 3)):
            for k in range(5):
                t = (s + k / 4) * math.pi / 2
                pts.append((cx + math.cos(t) * radius, cy + math.sin(t) * radius))
        self._fan(((0, 0),), np.array(pts), color)

    def line(self, pts, width, color):
        """Polyline; `color` is one colour or one per point."""
        p = np.asarray(pts, float)
        if len(p) < 2:
            return
        col = np.broadcast_to(np.asarray(color, float), (len(p), 4))
        a, b = p[:-1], p[1:]
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        a, b, ca, cb = a[ok], b[ok], col[:-1][ok], col[1:][ok]
        if not len(a):
            return
        d = b - a
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        nrm = np.stack((-d[:, 1], d[:, 0]), 1)
        w = width / 2
        clear = np.array((1, 1, 1, 0.0))
        for o0, o1, m0, m1 in ((-w, w, 1, 1), (w, w + 1, 1, clear), (-w - 1, -w, clear, 1)):
            q = np.stack((a + nrm * o0, b + nrm * o0, b + nrm * o1,
                          a + nrm * o0, b + nrm * o1, a + nrm * o1), 1)
            c = np.stack((ca * m0, cb * m0, cb * m1, ca * m0, cb * m1, ca * m1), 1)
            self.v.append(q.reshape(-1, 2))
            self.c.append(c.reshape(-1, 4))

    def flush(self):
        if not self.v:
            return
        v = np.concatenate(self.v).astype(np.float32)
        c = np.concatenate(self.c).astype(np.float32)
        self.v, self.c = [], []
        sh = gpu.shader.from_builtin('SMOOTH_COLOR')
        # The builtin takes 3D positions on some backends.
        v3 = np.zeros((len(v), 3), np.float32)
        v3[:, :2] = v
        batch = batch_for_shader(sh, 'TRIS', {"pos": v3, "color": c})
        gpu.state.blend_set('ALPHA')
        sh.bind()
        batch.draw(sh)


def text(x, y, s, size=11, color=TEXT, align='LEFT'):
    blf.size(0, size * scale())
    w, _h = blf.dimensions(0, s)
    if align == 'CENTER':
        x -= w / 2
    elif align == 'RIGHT':
        x -= w
    blf.color(0, *color)
    blf.position(0, round(x), round(y), 0)
    blf.draw(0, s)
    return w


def text_width(s, size=11):
    blf.size(0, size * scale())
    return blf.dimensions(0, s)[0]


# --------------------------------------------------------------------- layout

def project(region, rv3d, pts):
    """World -> region pixels; points behind the view become NaN."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    m = np.array(rv3d.perspective_matrix)
    w = pts @ m[3, :3] + m[3, 3]
    xy = pts @ m[:2, :3].T + m[:2, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (xy / w[:, None] * 0.5 + 0.5) * (region.width, region.height)
    out[w < 1e-4] = np.nan
    return out


class PathData:
    """Everything about one path that does not depend on the view."""

    def __init__(self, target, scene, cfg):
        self.keys = self.all_keys = target.frames()
        f0, f1 = float(self.keys[0]), float(self.keys[-1])
        if cfg.use_range:
            c = scene.frame_current
            lo, hi = max(f0, c - cfg.range_before), min(f1, c + cfg.range_after)
            if hi > lo:
                f0, f1 = lo, hi
        if f1 <= f0:
            f1 = f0 + 1e-3
        self.f0, self.f1 = f0, f1
        self.keys = self.keys[(self.keys >= f0 - 1e-3) & (self.keys <= f1 + 1e-3)]
        self.sel = set(target.selected())
        self.frames, self.pos, self.v = core.sample(target, f0, f1, cfg.samples)
        span = f1 - f0
        steps = np.linalg.norm(np.diff(self.pos, axis=0), axis=1)
        self.length = float(steps.sum())
        self.avg = self.length / span
        vv = np.concatenate((self.v[:1], (self.v[1:] + self.v[:-1]) / 2, self.v[-1:]))
        self.vert_v = vv
        self.colors = speed_colors(vv, self.avg)
        whole = np.arange(math.ceil(f0 - 1e-3), math.floor(f1 + 1e-3) + 1, dtype=float)
        self.dot_f = whole
        self.dot_p = self.at(whole)
        self.key_p = self.at(self.keys)
        self.key_v = self._speeds(target)
        self.handles = self._handles(target)

    def at(self, frames):
        return np.stack([np.interp(frames, self.frames, self.pos[:, i]) for i in range(3)], 1)

    def _speeds(self, target):
        """Speed arriving at and leaving every key."""
        h, k = 0.002, self.keys
        first, last = self.all_keys[0], self.all_keys[-1]
        M, own = np.array(target.matrix())[:3, :3], target.owner
        val = np.empty((3, len(k), 3))
        for i, fc in enumerate(target.curves()):
            for j, off in enumerate((-h, 0.0, h)):
                val[j, :, i] = [fc.evaluate(f + off) for f in k.tolist()] if fc \
                    else own.location[i]
        inn = np.linalg.norm((val[1] - val[0]) @ M.T, axis=1) / h
        out = np.linalg.norm((val[2] - val[1]) @ M.T, axis=1) / h
        return [(float(a) if f > first + 1e-3 else None, float(b) if f < last - 1e-3 else None)
                for f, a, b in zip(k, inn, out)]

    def _handles(self, target):
        """[(key index, side, world position)] for every side that can bend."""
        n, own = len(self.all_keys), target.owner
        base = np.tile(np.array(own.location, float), (n, 1))
        off = np.zeros((2, n, 3))
        bez = np.zeros((2, n), bool)
        for ax, fc in enumerate(target.curves()):
            if fc is None or not len(fc.keyframe_points):
                continue
            kps = fc.keyframe_points
            co, hl, hr = (np.empty(len(kps) * 2, np.float32) for _ in range(3))
            kps.foreach_get("co", co)
            kps.foreach_get("handle_left", hl)
            kps.foreach_get("handle_right", hr)
            co, hl, hr = co.reshape(-1, 2), hl.reshape(-1, 2), hr.reshape(-1, 2)
            line = np.array([k.interpolation == 'LINEAR' for k in kps])
            is_b = line | np.array([k.interpolation == 'BEZIER' for k in kps])
            # A straight stretch behaves like handles one third of the way along.
            third = np.diff(co[:, 1]) / 3
            hr[:-1, 1] = np.where(line[:-1], co[:-1, 1] + third, hr[:-1, 1])
            hl[1:, 1] = np.where(line[:-1], co[1:, 1] - third, hl[1:, 1])
            base[:, ax] = [fc.evaluate(f) for f in self.all_keys.tolist()]
            idx = np.clip(np.searchsorted(self.all_keys, co[:, 0] - 5e-3), 0, n - 1)
            off[0, idx, ax] = hl[:, 1] - co[:, 1]
            off[1, idx, ax] = hr[:, 1] - co[:, 1]
            bez[1, idx] |= is_b
            bez[0, idx[1:]] |= is_b[:-1]
        bez[0, 0] = bez[1, -1] = False
        M = np.array(target.matrix())
        world = (base + off) @ M[:3, :3].T + M[:3, 3]
        first = int(np.searchsorted(self.all_keys, self.keys[0] - 1e-3)) if len(self.keys) else 0
        return [(i, side, world[s, first + i]) for i in range(len(self.keys))
                for s, side in ((0, 'IN'), (1, 'OUT')) if bez[s, first + i]]


def path_data(target, scene, cfg):
    sig = (core.signature(target), cfg.samples, cfg.use_range,
           (scene.frame_current, cfg.range_before, cfg.range_after) if cfg.use_range else None)
    hit = S.path_cache.get(target.id)
    if hit and hit[0] == sig:
        return hit[1]
    data = PathData(target, scene, cfg)
    S.path_cache[target.id] = (sig, data)
    return data


def fmt_speed(v, unit):
    v *= unit
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def key_label(pair, unit):
    a, b = pair
    if a is None or b is None or abs(a - b) <= 0.02 * max(a, b, 1e-6):
        return fmt_speed(b if b is not None else (a or 0.0), unit) + " m/s"
    return f"{fmt_speed(a, unit)} > {fmt_speed(b, unit)} m/s"


def stretch(v, zoom, back=False):
    """Handle offset in pixels -> where its grip is shown, and back again.

    Between keys that are close together handles are only a few pixels long. They are
    magnified up to a comfortable length; past that they grow one to one.
    """
    n = float(np.hypot(*v))
    if zoom <= 1 or n < 1e-9:
        return v
    top = 150 * scale()
    if back:
        m = n / zoom if n <= top else n - top + top / zoom
    else:
        m = n * zoom if n * zoom <= top else n - top / zoom + top
    return v * (m / n)


class Layout:
    """Screen positions of one path in one region. Used for drawing and for picking."""

    def __init__(self, target, data, region, rv3d, cfg, scene):
        self.target, self.data = target, data
        self.path = project(region, rv3d, data.pos)
        self.dots = project(region, rv3d, data.dot_p)
        self.keys = project(region, rv3d, data.key_p)
        # Selected keys show handles, and so do both ends of the path. Showing them all
        # would cover the frame dots.
        self.labels = []
        if cfg.show_labels:
            unit, u = core.speed_unit(scene), scale()
            used = []
            for i, p in enumerate(self.keys):
                if not np.isfinite(p).all() or not (-50 < p[0] < region.width + 50):
                    continue
                s = key_label(data.key_v[i], unit)
                w = text_width(s) + 14 * u
                below = self._valley(data.keys[i], p, 14 * u)
                x0, y0 = p[0] - w / 2, p[1] + (-34 if below else 15) * u
                rect = (x0, y0, x0 + w, y0 + 19 * u)
                clash = any(rect[0] < r[2] and rect[2] > r[0] and rect[1] < r[3]
                            and rect[3] > r[1] for r in used)
                if clash and not (len(data.sel) == 1 and data.keys[i] in data.sel):
                    continue            # crowded view: keep the picture readable
                used.append(rect)
                self.labels.append((i, rect, s))
        self.handles = []            # (key index, side, pixel, world, is stub, zoom)
        if cfg.show_handles:
            self._place_handles(region, rv3d)

    def _zoom(self, i, side):
        """How much to magnify a handle so that keys close together stay editable."""
        held = S.grip
        if held and held[:3] == (self.target.id, i, side):
            return held[3]                       # steady while it is being dragged
        j = i + 1 if side == 'OUT' else i - 1
        if not 0 <= j < len(self.keys):
            return 1.0
        gap = np.hypot(*(self.keys[j] - self.keys[i]))
        return min(max(105 * scale() / max(gap, 1e-3), 1.0), 60.0) if np.isfinite(gap) else 1.0

    def _covered(self, p):
        """True where a key, another handle or a speed label would hide a grip."""
        u = scale()
        taken = list(self.keys) + [h[2] for h in self.handles]
        return any(np.hypot(*(p - q)) < 15 * u for q in taken) or \
            any(r[0] - 5 * u < p[0] < r[2] + 5 * u and r[1] - 5 * u < p[1] < r[3] + 5 * u
                for _i, r, _s in self.labels)

    def _place_handles(self, region, rv3d):
        d, u = self.data, scale()
        world = {(i, side): p for i, side, p in d.handles}
        for (i, side), p in world.items():
            k = d.keys[i]
            if not (k in d.sel or k == d.all_keys[0] or k == d.all_keys[-1]):
                continue
            key, o = d.key_p[i], self.keys[i]
            px = project(region, rv3d, [p])[0]
            if not (np.isfinite(o).all() and np.isfinite(px).all()):
                continue
            z = self._zoom(i, side)
            stub = bool(np.linalg.norm(p - key) < 1e-5) or np.hypot(*(px - o)) * z < 9 * u
            if stub:
                # No length: the object stands still here. Offer a grip where the path leaves.
                j, back = (i + 1, 'IN') if side == 'OUT' else (i - 1, 'OUT')
                if not 0 <= j < len(d.keys):
                    continue
                aim = world.get((j, back), d.key_p[j]) - key
                if np.linalg.norm(aim) < 1e-5:
                    aim = d.key_p[j] - key
                reach = np.linalg.norm(aim)
                if reach < 1e-5:
                    continue
                probe = project(region, rv3d, [key + aim * 0.01])[0]
                per = np.hypot(*(probe - o)) / 0.01 * z      # pixels for the whole aim
                if not np.isfinite(per) or per < 1e-3:
                    continue
                # Sit between two frame dots rather than on top of one.
                tries = key + aim * np.minimum(np.arange(36, 60, 3) * u / per, 0.6)[:, None]
                at = np.array([o + stretch(q - o, z) for q in project(region, rv3d, tries)])
                dots = self.dots[np.isfinite(self.dots).all(1)]
                n = 3
                if len(dots) and np.isfinite(at).all():
                    n = int(np.hypot(*(at[:, None] - dots[None]).transpose(2, 0, 1))
                            .min(1).round(1).argmax())
                p, px = tries[n], at[n]
            elif z > 1:
                true = px
                for k in (1.0,) if S.grip else (1.0, 1.35, 1.7, 2.1):
                    px = o + stretch(true - o, z * k)
                    if not self._covered(px):
                        z *= k
                        break
                else:
                    px = o + stretch(true - o, z)
            if np.isfinite(px).all() and np.hypot(*(px - o)) > 9 * u:
                self.handles.append((i, side, px, p, stub, z))

    def _valley(self, frame, p, reach):
        """True where the path rises on every side of a key, so a label above would hide it."""
        fr, path = self.data.frames, self.path
        j = int(np.argmin(np.abs(fr - frame)))
        sides = []
        for step in (-1, 1):
            k = j + step
            while 0 <= k < len(path) and np.hypot(*(path[k] - p)) < reach:
                k += step
            if 0 <= k < len(path) and np.isfinite(path[k]).all():
                sides.append(path[k][1] - p[1] > reach * 0.35)
        return bool(sides) and all(sides)


def active_key(layouts):
    """The one selected key that carries the axis arrows."""
    found = [(ti, i) for ti, lay in enumerate(layouts)
             for i, k in enumerate(lay.data.keys) if k in lay.data.sel]
    return found[0] if len(found) == 1 else None


def axis_arrows(region, rv3d, origin):
    """[(axis, tip in pixels)] around a world position."""
    u = scale()
    o = project(region, rv3d, [origin])[0]
    out = []
    if not np.isfinite(o).all():
        return o, out
    unit = np.eye(3)
    probe = project(region, rv3d, origin + unit * 0.01)
    d = (probe - o) / 0.01
    big = np.nanmax(np.linalg.norm(d, axis=1)) if np.isfinite(d).any() else 0
    if big < 1e-6:
        return o, out
    for ax in range(3):
        v = d[ax] / big * 62 * u
        if np.isfinite(v).all() and np.hypot(*v) > 16 * u:
            out.append((ax, o + v))
    return o, out


def graph_rect(region):
    u = scale()
    w = min(360 * u, region.width * 0.42)
    x1 = region.width - 14 * u - panel_overlap(region)
    return (x1 - w, 36 * u, x1, 126 * u)


def pad_rect(region):
    u = scale()
    x = 14 * u + tool_overlap(region)
    return (x, 36 * u, x + 190 * u, 286 * u)


def _overlap(region, kind):
    """Width of a sidebar that floats over the viewport."""
    if not bpy.context.preferences.system.use_region_overlap:
        return 0
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D' and any(r == region for r in area.regions):
                return max([r.width for r in area.regions if r.type == kind and r.width > 1]
                           or [0])
    return 0


def panel_overlap(region):
    return _overlap(region, 'UI')


def tool_overlap(region):
    return _overlap(region, 'TOOLS')


PAD_CHIPS = ("Linear", "Ease In", "Ease Out", "Ease In Out", "Expo In Out", "Back Out")


def pad_parts(region):
    """-> plot rect and preset chips [(name, rect)] of the ease pad."""
    u = scale()
    x0, y0, x1, y1 = pad_rect(region)
    plot = (x0 + 28 * u, y1 - 172 * u, x1 - 28 * u, y1 - 38 * u)
    chips, w = [], (x1 - x0 - 24 * u) / 2
    for n, name in enumerate(PAD_CHIPS):
        cx = x0 + 8 * u + (n % 2) * (w + 8 * u)
        cy = y0 + 8 * u + (2 - n // 2) * 19 * u
        chips.append((name, (cx, cy, cx + w, cy + 16 * u)))
    return plot, chips


# -------------------------------------------------------------------- drawing

def _config(context):
    sc = context.scene
    cfg = getattr(sc, "dekiflow", None)
    sp = context.space_data
    if not cfg or not cfg.enabled or not sp or not sp.overlay.show_overlays:
        return None
    return cfg


def build(context, region, rv3d, cfg):
    out = []
    for n, t in enumerate(core.gather(context)[:24]):
        data = path_data(t, context.scene, cfg)
        if n and data.length < 1e-4:
            continue                         # keyed but never moves: only a pile of diamonds
        out.append(Layout(t, data, region, rv3d, cfg, context.scene))
    return out


def draw_3d():
    context = bpy.context
    cfg = _config(context)
    if not cfg:
        return
    region = context.region
    gpu.state.blend_set('ALPHA')
    if cfg.ghosts:
        ghosts.draw(context, cfg)
    gpu.state.depth_test_set('NONE' if cfg.in_front else 'LESS_EQUAL')
    sh = gpu.shader.from_builtin('POLYLINE_SMOOTH_COLOR')
    sh.bind()
    sh.uniform_float("viewportSize", (region.width, region.height))
    for t in core.gather(context)[:24]:
        d = path_data(t, context.scene, cfg)
        col = np.ones((len(d.pos), 4), np.float32)
        col[:, :3] = d.colors if cfg.color_mode == 'SPEED' else tuple(cfg.color)
        for width, alpha in ((cfg.width * 4.5, 0.10), (cfg.width * 2.4, 0.18), (cfg.width, 1.0)):
            if alpha < 1 and not cfg.glow:
                continue
            c = col.copy()
            c[:, 3] = alpha
            sh.uniform_float("lineWidth", width * scale())
            batch_for_shader(sh, 'LINE_STRIP',
                             {"pos": d.pos.astype(np.float32), "color": c}).draw(sh)
    for fr, pos in S.traces.values():
        c = np.ones((len(pos), 4), np.float32)
        steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        if len(steps):
            c[:, :3] = speed_colors(np.append(steps, steps[-1]), steps.mean())
        c[:, 3] = 0.8
        sh.uniform_float("lineWidth", cfg.width * 0.8 * scale())
        batch_for_shader(sh, 'LINE_STRIP',
                         {"pos": pos.astype(np.float32), "color": c}).draw(sh)
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')


def draw_2d():
    context = bpy.context
    cfg = _config(context)
    if not cfg:
        return
    region, rv3d = context.region, context.region_data
    if rv3d is None:
        return
    layouts = build(context, region, rv3d, cfg)
    u, sh = scale(), Shapes()
    hover = S.hover if S.mouse and S.mouse[0] == region.as_pointer() else None

    for fr, pos in S.traces.values():
        sh.circles(project(region, rv3d, pos), 1.8 * u, (1, 1, 1, 0.75), 8)

    for ti, lay in enumerate(layouts):
        d = lay.data
        on = hover[0] if hover and hover[1] == ti else None
        if on == 'SEG':
            m = (d.frames >= hover[2] - 1e-3) & (d.frames <= hover[3] + 1e-3)
            sh.line(lay.path[m], (cfg.width + 5) * u, (1, 1, 1, 0.22))
        if cfg.show_arrows:
            _arrows(sh, lay, u)
        if cfg.show_dots:
            # Shrink dots where frames crowd together, so the colour stays visible.
            gap = np.hypot(*np.diff(lay.dots, axis=0).T) if len(lay.dots) > 1 else np.ones(1)
            gap = float(np.nanmedian(gap)) if np.isfinite(gap).any() else 10.0
            k = min(max(gap / (9 * u), 0.35), 1.0)
            c = np.ones((len(lay.dots), 4))
            c[:, :3] = 0.35 * c[:, :3] + 0.65 if S.editing else 0.92
            sh.circles(lay.dots, 3.4 * k * u, (0.04, 0.05, 0.08, 0.75 * k), 12)
            sh.circles(lay.dots, 2.3 * k * u, c, 12)
        if on == 'DOT':
            p = lay.dots[hover[2]]
            sh.circles([p], 7 * u, (1, 1, 1, 0.3))
            sh.circles([p], 4.5 * u, (1, 1, 1, 1))
        if S.editing:
            for i, side, p, _w, stub, _z in lay.handles:
                hot = on == 'HANDLE' and hover[2:4] == (i, side)
                col = H_IN if side == 'IN' else H_OUT
                sh.line((lay.keys[i], p), 1.4 * u, (*col[:3], 0.35 if stub else 0.75))
                sh.circles([p], (7.5 if hot else 6.2) * u, INK)
                sh.circles([p], (6 if hot else 4.8) * u, col)
                if stub and not hot:                   # hollow: nothing bends here yet
                    sh.circles([p], 2.2 * u, INK)
        for i, p in enumerate(lay.keys):
            sel = d.keys[i] in d.sel
            hot = on == 'KEY' and hover[2] == i
            r = (8.5 if hot else 7) * u
            if sel and S.editing:
                sh.circles([p], r + 5 * u, (1, 0.75, 0.25, 0.28), 24)
            sh.diamonds([p], r + 1.6 * u, (0.05, 0.05, 0.07, 0.9))
            sh.diamonds([p], r, KEY_SEL if sel and S.editing else KEY)
        now = context.scene.frame_current_final
        if d.f0 <= now <= d.f1:
            p = project(region, rv3d, d.at(np.array([now])))[0]
            sh.circles([p], 11 * u, (1, 1, 1, 0.16), 24)
            if not S.editing:
                sh.circles([p], 4 * u, (1, 1, 1, 0.95))

    labels = []
    if S.editing:
        ak = active_key(layouts)
        if ak and not S.dragging:
            lay = layouts[ak[0]]
            o, tips = axis_arrows(region, rv3d, lay.data.key_p[ak[1]])
            for ax, tip in tips:
                hot = hover and hover[0] == 'AXIS' and hover[2] == ax
                sh.line((o, tip), (3 if hot else 2) * u, AXES[ax])
                sh.circles([tip], (8.5 if hot else 7) * u, AXES[ax], 20)
                labels.append((tip[0], tip[1] - 3.5 * u, "XYZ"[ax], 10, (0.05, 0.05, 0.05, 1),
                               'CENTER'))
        if S.axis:
            o, dv = np.array(S.axis[0]), np.array(S.axis[1])
            pr = project(region, rv3d, [o + dv * k for k in np.linspace(-200, 200, 401)])
            sh.line(pr, 1.2 * u, (1, 1, 1, 0.35))
        for ti, lay in enumerate(layouts):
            for i, r, s in lay.labels:
                hot = hover and hover[:3] == ('LABEL', ti, i)
                typing = S.typing and S.typing[0] == lay.target.id and \
                    abs(S.typing[1] - lay.data.keys[i]) < 1e-3
                v = max(x for x in lay.data.key_v[i] if x is not None) \
                    if any(x is not None for x in lay.data.key_v[i]) else 0
                tint = speed_colors([v], lay.data.avg)[0]
                sh.rect(*r, (1.0, 0.78, 0.3, 1) if hot or typing else INK, 6 * u)
                if not (hot or typing):
                    sh.rect(r[0] + 5 * u, r[1] + 1.5 * u, r[2] - 5 * u, r[1] + 3.2 * u,
                            (*tint, 0.95), 1)
                dark = (0.08, 0.06, 0.02, 1)
                labels.append(((r[0] + r[2]) / 2, r[1] + 6 * u,
                               (S.typing[2] + "|") if typing else s, 11,
                               dark if hot or typing else TEXT, 'CENTER'))
                p = lay.keys[i]
                drop = 46 if r[1] < p[1] else 22
                labels.append((p[0], p[1] - drop * u, f"{lay.data.keys[i]:g}", 9, MUTED,
                               'CENTER'))
    if S.box:
        x0, y0, x1, y1 = S.box
        sh.rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), (1, 0.8, 0.35, 0.10), 2)
        sh.line(((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)), 1, (1, 0.8, 0.35, 0.8))
    sh.flush()
    for x, y, s, size, col, al in labels:
        if math.isfinite(x) and math.isfinite(y):
            text(x, y, s, size, col, al)

    if cfg.show_graph and layouts and region.width > 500 * u:
        _graph(context, region, layouts[0], u)
    if S.editing and S.pad_open:
        _pad(region, hover, u)
    if S.editing:
        _hint(region, u)
    gpu.state.blend_set('NONE')


def _arrows(sh, lay, u):
    p = lay.path
    seg = np.hypot(*np.diff(p, axis=0).T)
    seg[~np.isfinite(seg)] = 0
    cum = np.concatenate(([0], np.cumsum(seg)))
    step = 110 * u
    for s in np.arange(step * 0.6, cum[-1], step):
        i = min(int(np.searchsorted(cum, s)), len(p) - 1)
        a, b = p[i - 1], p[i]
        d = b - a
        n = np.hypot(*d)
        if not np.isfinite(n) or n < 1e-6:
            continue
        d = d / n
        side = np.array((-d[1], d[0]))
        c = (*lay.data.colors[i], 1)
        tip = b + d * 5 * u
        sh.line((tip - (d - side * 0.8) * 9 * u, tip, tip - (d + side * 0.8) * 9 * u), 2.2 * u, c)


def _graph(context, region, lay, u):
    """Speed over time for the active path. Click it to scrub."""
    x0, y0, x1, y1 = graph_rect(region)
    d, sh = lay.data, Shapes()
    sh.rect(x0, y0, x1, y1, INK, 8 * u)
    gx0, gx1, gy0, gy1 = x0 + 10 * u, x1 - 10 * u, y0 + 9 * u, y1 - 24 * u
    top = max(float(np.percentile(d.vert_v, 99)) * 1.12, d.avg * 1.3, 1e-9)

    def X(f):
        return gx0 + (np.asarray(f, float) - d.f0) / (d.f1 - d.f0) * (gx1 - gx0)

    def Y(v):
        return gy0 + np.clip(np.asarray(v, float) / top, 0, 1) * (gy1 - gy0)
    ya = float(Y(d.avg))
    sh.line(((gx0, ya), (gx1, ya)), 1, (1, 1, 1, 0.16))
    step = max(1, len(d.frames) // 500)
    xs, ys = X(d.frames[::step]), Y(d.vert_v[::step])
    col = np.ones((len(xs), 4))
    col[:, :3] = d.colors[::step]
    fill = col.copy()
    fill[:, 3] = 0.16
    a, b = np.stack((xs, ys), 1), np.stack((xs, np.full(len(xs), gy0)), 1)
    sh.v.append(np.stack((b[:-1], b[1:], a[1:], b[:-1], a[1:], a[:-1]), 1).reshape(-1, 2))
    sh.c.append(np.stack((fill[:-1], fill[1:], fill[1:], fill[:-1], fill[1:], fill[:-1]),
                         1).reshape(-1, 4))
    sh.line(a, 2 * u, col)
    for k in d.keys:
        sh.diamonds([(float(X(k)), gy0)], 4 * u, KEY_SEL if k in d.sel else KEY)
    now = context.scene.frame_current_final
    if d.f0 <= now <= d.f1:
        sh.line(((float(X(now)), gy0), (float(X(now)), gy1 + 4 * u)), 1.5 * u, (1, 1, 1, 0.85))
    sh.flush()
    unit = core.speed_unit(context.scene)
    text(x0 + 10 * u, y1 - 16 * u, lay.target.label[:22], 11, TEXT)
    peak = float(d.vert_v.max())
    text(x1 - 10 * u, y1 - 16 * u,
         f"avg {fmt_speed(d.avg, unit)}   peak {fmt_speed(peak, unit)} m/s", 10, MUTED, 'RIGHT')


def _pad(region, hover, u):
    x0, y0, x1, y1 = pad_rect(region)
    (px0, py0, px1, py1), chips = pad_parts(region)
    sh = Shapes()
    sh.rect(x0, y0, x1, y1, INK, 8 * u)
    sh.rect(px0, py0, px1, py1, (1, 1, 1, 0.05), 3 * u)
    e, w, h = S.pad_ease, px1 - px0, py1 - py0

    def P(x, y):
        return (px0 + x * w, py0 + y * h)
    sh.line((P(0, 0), P(1, 1)), 1, (1, 1, 1, 0.12))
    ex, ey = core.ease_xy(e, 64)
    slope = np.gradient(ey) / np.maximum(np.gradient(ex), 1e-4)
    col = np.ones((64, 4))
    col[:, :3] = speed_colors(slope, 1.0)
    sh.line(np.stack((px0 + ex * w, py0 + ey * h), 1), 2.6 * u, col)
    for n, (a, b, c) in enumerate(((P(0, 0), P(e[0], e[1]), H_OUT),
                                   (P(1, 1), P(e[2], e[3]), H_IN))):
        hot = hover and hover[0] == 'PAD' and hover[2] == n
        sh.line((a, b), 1.4 * u, (*c[:3], 0.8))
        sh.circles([b], (7 if hot else 5.5) * u, c)
    for name, r in chips:
        hot = hover and hover[0] == 'CHIP' and hover[2] == name
        sh.rect(*r, (1, 0.78, 0.3, 1) if hot else (1, 1, 1, 0.09), 4 * u)
    sh.flush()
    text(x0 + 10 * u, y1 - 18 * u, "Ease Pad", 11)
    text(x1 - 10 * u, y1 - 18 * u, "E to close", 9, MUTED, 'RIGHT')
    for name, r in chips:
        hot = hover and hover[0] == 'CHIP' and hover[2] == name
        text((r[0] + r[2]) / 2, r[1] + 4.5 * u, name, 9.5,
             (0.08, 0.06, 0.02, 1) if hot else TEXT, 'CENTER')


def _hint(region, u):
    s = S.message or S.hint
    if not s:
        return
    left, right = tool_overlap(region), panel_overlap(region)
    w = text_width(s, 11) + 24 * u
    cx = left + (region.width - left - right) / 2
    sh = Shapes()
    sh.rect(cx - w / 2, 7 * u, cx + w / 2, 29 * u, INK, 8 * u)
    sh.flush()
    text(cx, 14 * u, s, 11, TEXT, 'CENTER')
