# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport overlay: path, dots, keys, labels, speed graph and ease pad."""
import math
from functools import lru_cache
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

def _round(seg):
    t = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    return np.stack((np.cos(t), np.sin(t)), 1)


DIAMOND = np.array(((1, 0), (0, 1), (-1, 0), (0, -1)), float)
_CORNER = np.array([(math.cos((s + k / 4) * math.pi / 2), math.sin((s + k / 4) * math.pi / 2))
                    for s in range(4) for k in range(5)])
_stamps = {}


def _stamp(unit):
    """A filled outline with a soft edge: directions, 1 on the outer ring, opacity, triangles."""
    n = len(unit)
    if n not in _stamps:
        i = np.arange(n)
        j, o = (i + 1) % n, n
        tris = np.concatenate((np.stack((np.full(n, 2 * n), i, j), 1),
                               np.stack((i, i + o, j + o), 1), np.stack((i, j + o, j), 1)))
        edge = np.repeat((0.0, 1.0, 0.0), (n, n, 1)).astype(np.float32)
        at = np.concatenate((unit, unit, ((0, 0),))).astype(np.float32)
        _stamps[n] = (at, edge, 1.0 - edge, tris.reshape(-1).astype(np.int32))
    return _stamps[n]


_QUAD = np.array((0, 1, 2, 0, 2, 3), np.int32)


class Shapes:
    """Collects anti-aliased 2D shapes and draws them in one batch."""

    def __init__(self):
        self.v, self.c, self.i = [], [], []
        self.n = 0

    def stamp(self, centres, layers):
        """The same shapes on every centre, finished one centre at a time.

        layers: [(unit outline, radius, colour)]; radius and colour may be one per centre.
        """
        centres = np.asarray(centres, float).reshape(-1, 2)
        ok = np.isfinite(centres).all(1)
        if ok.any():
            self._add(*self._stamped(centres, layers, ok))

    def pins(self, a, b, width, colors, layers):
        """A line from `a` to `b` with shapes on its far end, one pin after the other."""
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        if ok.any():
            v, c = self._bands(a[ok], b[ok], width, colors[ok], colors[ok])
            v2, c2, i2 = self._stamped(b, layers, ok)
            self._add(v + v2, c + c2, [_QUAD] * len(v) + i2)

    def _add(self, v, c, tris):
        """Parts (copy, vertex, xy) with colours and triangles, drawn one copy at a time."""
        count, part, start = len(v[0]), [], 0
        for a, t in zip(v, tris):
            part.append(t + start)
            start += a.shape[1]
        part = np.concatenate(part)
        self.i.append((part[None] + np.arange(count, dtype=np.int32)[:, None] * start
                       + self.n).reshape(-1))
        self.v.append(np.concatenate(v, 1).reshape(-1, 2))
        self.c.append(np.concatenate(c, 1).reshape(-1, 4))
        self.n += count * start

    def raw(self, v, c):
        """Plain triangles."""
        self.v.append(v.reshape(-1, 2))
        self.c.append(c.reshape(-1, 4))
        self.i.append(np.arange(self.n, self.n + len(self.v[-1]), dtype=np.int32))
        self.n += len(self.v[-1])

    @staticmethod
    def _stamped(centres, layers, ok):
        vs, cs, tris, at, n = [], [], [], centres[ok].astype(np.float32), len(centres)
        for unit, r, color in layers:
            way, edge, alpha, tri = _stamp(unit)
            r = np.broadcast_to(np.asarray(r, np.float32), (n,))[ok]
            col = np.broadcast_to(np.asarray(color, np.float32), (n, 4))[ok]
            vs.append(at[:, None] + way[None] * (r[:, None] + edge[None])[..., None])
            tris.append(tri)
            c = np.repeat(col[:, None], len(way), 1)
            c[..., 3] *= alpha
            cs.append(c)
        return vs, cs, tris

    def circles(self, centres, r, colors, seg=16):
        self.stamp(centres, ((circle(seg), r, colors),))

    def diamonds(self, centres, r, colors):
        self.stamp(centres, ((DIAMOND, r, colors),))

    def rect(self, x0, y0, x1, y1, color, radius=5.0):
        self.rects(((x0, y0, x1, y1),), (color,), (radius,))

    def rects(self, boxes, colors, radii):
        b = np.asarray(boxes, float).reshape(-1, 4)
        if not len(b):
            return
        x0, y0, x1, y1 = b.T
        r = np.minimum(np.asarray(radii, float),
                       np.minimum(np.abs(x1 - x0), np.abs(y1 - y0)) / 2)
        cx = np.stack((x1 - r, x0 + r, x0 + r, x1 - r), 1).repeat(5, 1)
        cy = np.stack((y1 - r, y1 - r, y0 + r, y0 + r), 1).repeat(5, 1)
        ring = np.stack((cx, cy), 2) + _CORNER[None] * r[:, None, None]
        self._outlines(ring, colors)

    def polygon(self, points, color):
        self._outlines(np.asarray(points, float)[None], (color,))

    def _outlines(self, ring, colors):
        """Convex outlines (shape, point, 2) with a soft edge."""
        n, mid = ring.shape[1], ring.mean(1, keepdims=True)
        out = ring - mid
        out = ring + out / np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6)
        nxt, onxt = np.roll(ring, -1, 1), np.roll(out, -1, 1)
        v = np.concatenate((np.stack((np.broadcast_to(mid, ring.shape), ring, nxt), 2),
                            np.stack((ring, out, onxt), 2),
                            np.stack((ring, onxt, nxt), 2)), 1)
        a = np.concatenate((np.ones(3 * n), np.tile((1.0, 0, 0), n), np.tile((1.0, 0, 1.0), n)))
        c = np.repeat(np.asarray(colors, float).reshape(-1, 1, 4), 9 * n, 1)
        c[..., 3] *= a
        self.raw(v, c)

    def line(self, pts, width, color):
        """Polyline; `color` is one colour or one per point."""
        p = np.asarray(pts, float)
        if len(p) < 2:
            return
        col = np.broadcast_to(np.asarray(color, float), (len(p), 4))
        self.segments(p[:-1], p[1:], width, col[:-1], col[1:])

    def segments(self, a, b, width, ca, cb):
        """Separate lines, one per row."""
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        if not ok.any():
            return
        for v, c in zip(*self._bands(a[ok], b[ok], width, ca[ok], cb[ok])):
            self._add([v], [c], [_QUAD])

    @staticmethod
    def _bands(a, b, width, ca, cb):
        """Core and both soft edges of every line."""
        d = b - a
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        nrm = np.stack((-d[:, 1], d[:, 0]), 1)
        w, vs, cs = width / 2, [], []
        clear = np.array((1, 1, 1, 0.0))
        for o0, o1, m0, m1 in ((-w, w, 1, 1), (w, w + 1, 1, clear), (-w - 1, -w, clear, 1)):
            vs.append(np.stack((a + nrm * o0, b + nrm * o0, b + nrm * o1, a + nrm * o1), 1))
            cs.append(np.stack((ca * m0, cb * m0, cb * m1, ca * m1), 1))
        return vs, cs

    def batch(self):
        """Everything collected so far as one GPU batch, or None."""
        if not self.v:
            return None
        v, c, i = (np.concatenate(a) for a in (self.v, self.c, self.i))
        self.__init__()
        # The builtin takes 3D positions on some backends.
        v3 = np.zeros((len(v), 3), np.float32)
        v3[:, :2] = v
        return batch_for_shader(gpu.shader.from_builtin('SMOOTH_COLOR'), 'TRIS',
                                {"pos": v3, "color": c.astype(np.float32, copy=False)},
                                indices=i.reshape(-1, 3))

    def flush(self):
        show(self.batch())


@lru_cache(None)
def circle(seg):
    return _round(seg)


def show(batch):
    if batch:
        sh = gpu.shader.from_builtin('SMOOTH_COLOR')
        gpu.state.blend_set('ALPHA')
        sh.bind()
        batch.draw(sh)


def cached(name, region, token, make):
    """Reuse what `make` returned for as long as everything in `token` stays the same."""
    key = (name, region.as_pointer())
    hit = S.gpu_cache.get(key)
    if hit and hit[0] == token:
        return hit[1]
    if len(S.gpu_cache) > 64:
        S.gpu_cache.clear()                 # viewports that were closed meanwhile
    out = make()
    S.gpu_cache[key] = (token, out)
    return out


def text(x, y, s, size=11, color=TEXT, align='LEFT'):
    w = text_width(s, size) if align != 'LEFT' else 0
    blf.size(0, size * scale())
    if align == 'CENTER':
        x -= w / 2
    elif align == 'RIGHT':
        x -= w
    blf.color(0, *color)
    blf.position(0, round(x), round(y), 0)
    blf.draw(0, s)


def text_width(s, size=11):
    return _width(s, size * scale())


@lru_cache(8192)
def _width(s, size):
    blf.size(0, size)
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


class CurveData:
    """What the curves of one path say, before parents or the rig pose are applied."""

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
        self.is_sel = np.array([k in self.sel for k in self.keys.tolist()], bool)
        self.frames, self.loc = core.sample_local(target, f0, f1, cfg.samples)
        self.dot_f = np.arange(math.ceil(f0 - 1e-3), math.floor(f1 + 1e-3) + 1, dtype=float)
        if target.turns:
            target.aim(self.loc)
        self._near_keys(target)
        self._handles(target)

    def _near_keys(self, target):
        """Values just before, at and after every key."""
        h, rest, fcs = target.space().step, target.rest(), target.curves()
        self.around = np.empty((3, len(self.keys), len(fcs)))
        for i, fc in enumerate(fcs):
            for j, off in enumerate((-h, 0.0, h)):
                self.around[j, :, i] = [fc.evaluate(f + off) for f in self.keys.tolist()] \
                    if fc else rest[i]

    def _handles(self, target):
        """Offset of every handle, and which sides can bend."""
        n = len(self.all_keys)
        base = np.tile(np.array(target.rest(), float), (n, 1))
        off = np.zeros((2, *base.shape))
        bez = np.zeros((2, n), bool)
        linear, bezier = (core.enum_value("interpolation", k) for k in ('LINEAR', 'BEZIER'))
        for ax, fc in enumerate(target.curves()):
            if fc is None or not len(fc.keyframe_points):
                continue
            kps = fc.keyframe_points
            co, hl, hr = (np.empty(len(kps) * 2, np.float32) for _ in range(3))
            kps.foreach_get("co", co)
            kps.foreach_get("handle_left", hl)
            kps.foreach_get("handle_right", hr)
            co, hl, hr = co.reshape(-1, 2), hl.reshape(-1, 2), hr.reshape(-1, 2)
            kind = core.key_array(fc, "interpolation")
            line = kind == linear
            is_b = line | (kind == bezier)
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
        self.base, self.off, self.bends = base, off, bez


class PathData:
    """Everything about one path that does not depend on the view."""

    def __init__(self, c, space):
        self.space = space
        self.keys, self.all_keys, self.sel, self.is_sel = c.keys, c.all_keys, c.sel, c.is_sel
        self.f0, self.f1, self.frames, self.dot_f = c.f0, c.f1, c.frames, c.dot_f
        self.pos, steps = space.world(c.loc), space.gaps(c.loc)
        self.v = steps / np.maximum(np.diff(c.frames), 1e-9)
        self.length = float(steps.sum())
        self.avg = self.length / (self.f1 - self.f0)
        vv = np.concatenate((self.v[:1], (self.v[1:] + self.v[:-1]) / 2, self.v[-1:]))
        self.vert_v = vv
        self.colors = speed_colors(vv, self.avg)
        self.dot_p = self.at(self.dot_f)
        self.key_p = self.at(self.keys)
        self.key_v = self._speeds(c, space)
        self.key_tint = speed_colors(
            [max([x for x in p if x is not None] or [0]) for p in self.key_v], self.avg)
        # [(key index, side, world position)] for every side that can bend
        # Rotations have none: a tip on a sphere cannot be pulled towards a handle.
        bends = c.bends if space.pivot is None else np.zeros_like(c.bends)
        world = [space.grips(c.base, off) for off in c.off] if bends.any() else None
        first = int(np.searchsorted(self.all_keys, self.keys[0] - 1e-3)) if len(self.keys) else 0
        self.handles = [(i, side, world[s][first + i]) for i in range(len(self.keys))
                        for s, side in ((0, 'IN'), (1, 'OUT')) if bends[s, first + i]]
        # Selected keys show handles, and so do both ends of the path. Showing them all
        # would cover the frame dots.
        ends = (self.all_keys[0], self.all_keys[-1])
        self.shown = [h for h in self.handles if self.is_sel[h[0]] or self.keys[h[0]] in ends]
        self.lines = {}              # ready-made GPU batches of the path itself
        self._texts = None

    def at(self, frames):
        return np.stack([np.interp(frames, self.frames, self.pos[:, i]) for i in range(3)], 1)

    def _speeds(self, c, space):
        """Speed arriving at and leaving every key."""
        first, last, val = self.all_keys[0], self.all_keys[-1], c.around
        inn = space.between(val[0], val[1]) / space.step
        out = space.between(val[1], val[2]) / space.step
        return [(float(a) if f > first + 1e-3 else None, float(b) if f < last - 1e-3 else None)
                for f, a, b in zip(self.keys, inn, out)]

    def texts(self, unit):
        if not self._texts or self._texts[0] != unit:
            self._texts = (unit, [key_label(p, *unit) for p in self.key_v])
        return self._texts[1]


def path_data(target, scene, cfg):
    """The path of a target, or None while it has no keys."""
    sig = (core.signature(target), cfg.samples, cfg.use_range,
           (scene.frame_current, cfg.range_before, cfg.range_after) if cfg.use_range else None)
    hit = S.path_cache.get(target.id)
    if hit and hit[0] == sig:
        world = target.space()
        if hit[2] == world.key:
            return hit[3]
        curves = hit[1]                      # only the parent or the rig moved
    elif not target.has_keys():
        return None
    else:
        curves = CurveData(target, scene, cfg)
        world = target.space()
    data = PathData(curves, world)
    S.path_cache[target.id] = (sig, curves, world.key, data)
    return data


def fmt_speed(v, unit, name=""):
    v *= unit
    if name == "\u00b0/s":                      # curves are too coarse for tiny angles
        return "0" if v < 0.3 else f"{v:.0f}" if v >= 10 else f"{v:.1f}"
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def key_label(pair, unit, name=" m/s"):
    a, b = pair
    if a is not None and b is not None and abs(a - b) > 0.02 * max(a, b, 1e-6):
        one, two = fmt_speed(a, unit, name), fmt_speed(b, unit, name)
        if one != two:
            return f"{one} > {two}{name}"
    return fmt_speed(b if b is not None else (a or 0.0), unit, name) + name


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


CROWD = 24                       # handles on screen before they stop avoiding each other


class Layout:
    """Screen positions of one path in one region. Used for drawing and for picking."""

    def __init__(self, target, data, region, rv3d, cfg, scene):
        self.target, self.data = target, data
        self.path = project(region, rv3d, data.pos)
        self.dots = project(region, rv3d, data.dot_p)
        self.keys = project(region, rv3d, data.key_p)
        # Where a rotation turns around; None for a path in space.
        self.pivot = None if data.space.pivot is None else \
            project(region, rv3d, [data.space.pivot])[0]
        self.labels = []
        if cfg.show_labels:
            self._place_labels(region, target.unit(scene))
        self.label_box = np.array([r for _i, r, _s in self.labels], float).reshape(-1, 4)
        self.handles = []            # (key index, side, pixel, world, is stub, zoom)
        if cfg.show_handles:
            self._place_handles(region, rv3d)
        self.grips = np.array([h[2] for h in self.handles], float).reshape(-1, 2)

    def _place_labels(self, region, unit):
        d, u, used = self.data, scale(), []
        texts, lone = d.texts(unit), len(d.sel) == 1

        def clash(r):
            # Newest first: crowded labels nearly always hit their neighbour.
            return any(r[0] < q[2] and r[2] > q[0] and r[1] < q[3] and r[3] > q[1]
                       for q in reversed(used))
        ok = np.isfinite(self.keys).all(1)
        ok[ok] = (self.keys[ok, 0] > -50) & (self.keys[ok, 0] < region.width + 50)
        for i in np.flatnonzero(ok).tolist():
            s, (px, py) = texts[i], self.keys[i].tolist()
            w, must = text_width(s) + 14 * u, lone and d.is_sel[i]
            rects = [(px - w / 2, py + o * u, px + w / 2, py + o * u + 19 * u) for o in (15, -34)]
            free = [must or not clash(r) for r in rects]
            if not any(free):
                continue                    # crowded view: keep the picture readable
            below = self._valley(d.keys[i], self.keys[i], 14 * u)
            if free[below]:
                used.append(rects[below])
                self.labels.append((i, rects[below], s))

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
        u, b = scale(), self.label_box
        if (np.hypot(*(self.keys - p).T) < 15 * u).any() or \
                any(math.hypot(p[0] - h[2][0], p[1] - h[2][1]) < 15 * u for h in self.handles):
            return True
        return bool(((b[:, 0] - 5 * u < p[0]) & (p[0] < b[:, 2] + 5 * u) &
                     (b[:, 1] - 5 * u < p[1]) & (p[1] < b[:, 3] + 5 * u)).any())

    def _place_handles(self, region, rv3d):
        d, u = self.data, scale()
        if not d.shown:
            return
        world = {(i, side): p for i, side, p in d.handles}
        pixels = project(region, rv3d, [h[2] for h in d.shown])
        if len(d.shown) > CROWD:
            return self._place_many(pixels)
        for (i, side, p), px in zip(d.shown, pixels):
            key, o = d.key_p[i], self.keys[i]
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

    def _place_many(self, px):
        """Many keys selected: place all handles at once, without looking for clear spots."""
        d, u, top = self.data, scale(), 150 * scale()
        i = np.array([h[0] for h in d.shown])
        j = i + np.array([1 if h[1] == 'OUT' else -1 for h in d.shown])
        inside = (j >= 0) & (j < len(self.keys))
        o = self.keys[i]
        gap = np.hypot(*(self.keys[j.clip(0, len(self.keys) - 1)] - o).T)
        with np.errstate(invalid='ignore'):
            zoom = np.clip(105 * u / np.maximum(gap, 1e-3), 1.0, 60.0)
        zoom[~inside | ~np.isfinite(gap)] = 1.0
        if S.grip and S.grip[0] == self.target.id:       # steady while it is being dragged
            zoom[[h[:2] == S.grip[1:3] for h in d.shown]] = S.grip[3]
        v = px - o
        n = np.maximum(np.hypot(*v.T), 1e-9)
        to = np.where(zoom <= 1, n, np.where(n * zoom <= top, n * zoom, n - top / zoom + top))
        at = o + v * (to / n)[:, None]
        ok = np.isfinite(at).all(1) & (to > 9 * u) & (n > 1e-6)
        self.handles = [(*d.shown[k][:2], at[k], d.shown[k][2], False, float(zoom[k]))
                        for k in np.flatnonzero(ok).tolist()]

    def _valley(self, frame, p, reach):
        """True where the path rises on every side of a key, so a label above would hide it."""
        fr, path = self.data.frames, self.path
        j = int(np.searchsorted(fr, frame))
        if j and (j == len(fr) or frame - fr[j - 1] <= fr[j] - frame):
            j -= 1
        sides = []
        for step in (-1, 1):
            k = self._leave(j + step, step, p, reach)
            if 0 <= k < len(path) and np.isfinite(path[k]).all():
                sides.append(path[k][1] - p[1] > reach * 0.35)
        return bool(sides) and all(sides)

    def _leave(self, k, step, p, reach):
        """First sample from `k` on that is at least `reach` pixels away."""
        size = 32
        while 0 <= k < len(self.path):
            part = self.path[k:k + size] if step > 0 else \
                self.path[max(k - size + 1, 0):k + 1][::-1]
            out = ~(np.hypot(part[:, 0] - p[0], part[:, 1] - p[1]) < reach)
            if out.any():
                return k + step * int(out.argmax())
            k += step * len(part)
            size *= 4
        return k


def layout(target, data, region, rv3d, cfg, scene):
    """The Layout for this view, kept until the path, the view or a setting changes."""
    key = (target.id, region.as_pointer())
    token = (data, tuple(tuple(r) for r in rv3d.perspective_matrix), region.width, region.height,
             scale(), target.unit(scene), cfg.show_labels, cfg.show_handles, S.grip)
    hit = S.layout_cache.get(key)
    if hit and hit[0] == token:
        return hit[1]
    if len(S.layout_cache) > 96:
        S.layout_cache.clear()
    lay = Layout(target, data, region, rv3d, cfg, scene)
    S.layout_cache[key] = (token, lay)
    return lay


def active_key(layouts):
    """The one selected key that carries the axis arrows."""
    found = [(ti, int(i)) for ti, lay in enumerate(layouts) if lay.pivot is None
             for i in np.flatnonzero(lay.data.is_sel)[:2]]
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

def hidden(context, cfg):
    """True while the animation plays and the user asked for a clean view."""
    return cfg.hide_playing and context.screen is not None and context.screen.is_animation_playing


def _config(context):
    sc = context.scene
    cfg = getattr(sc, "dekiflow", None)
    sp = context.space_data
    if not cfg or not cfg.enabled or not sp or not sp.overlay.show_overlays or \
            hidden(context, cfg):
        return None
    return cfg


def build(context, region, rv3d, cfg):
    out = []
    for n, t in enumerate(core.gather(context)[:24]):
        data = path_data(t, context.scene, cfg)
        if data is None or (n and data.length < 1e-4):
            continue                         # keyed but never moves: only a pile of diamonds
        out.append(layout(t, data, region, rv3d, cfg, context.scene))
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
    flat = None if cfg.color_mode == 'SPEED' else tuple(cfg.color)
    for t in core.gather(context)[:24]:
        d = path_data(t, context.scene, cfg)
        if d is None:
            continue
        for width, alpha in ((cfg.width * 4.5, 0.10), (cfg.width * 2.4, 0.18), (cfg.width, 1.0)):
            if alpha < 1 and not cfg.glow:
                continue
            hit = d.lines.get(alpha)
            if not hit or hit[0] != flat:
                c = np.full((len(d.pos), 4), alpha, np.float32)
                c[:, :3] = flat or d.colors
                hit = d.lines[alpha] = (flat, batch_for_shader(
                    sh, 'LINE_STRIP', {"pos": d.pos.astype(np.float32), "color": c}))
            sh.uniform_float("lineWidth", width * scale())
            hit[1].draw(sh)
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
    if S.traces:
        for fr, pos in S.traces.values():
            sh.circles(project(region, rv3d, pos), 1.8 * u, (1, 1, 1, 0.75), 8)
        sh.flush()

    now = context.scene.frame_current_final
    look = (cfg.width, cfg.show_arrows, cfg.show_dots, S.editing, u)
    for ti, lay in enumerate(layouts):
        d = lay.data
        on = hover if hover and len(hover) > 1 and hover[1] == ti else None
        show(cached(('path', ti), region, (lay, look, on), lambda: _path(lay, cfg, on, u)))
        if d.f0 <= now <= d.f1:
            p = project(region, rv3d, d.at(np.array([now])))[0]
            if lay.pivot is not None:
                sh.line((lay.pivot, p), 2 * u, (1, 1, 1, 0.55))
            sh.circles([p], 11 * u, (1, 1, 1, 0.16), 24)
            if not S.editing:
                sh.circles([p], 4 * u, (1, 1, 1, 0.95))
            sh.flush()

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
            pr = project(region, rv3d, o + dv * np.linspace(-200, 200, 401)[:, None])
            sh.line(pr, 1.2 * u, (1, 1, 1, 0.35))
        sh.flush()
        hot = hover if hover and hover[0] == 'LABEL' else None
        boxes, words = cached('labels', region, (tuple(layouts), hot, S.typing, u),
                              lambda: _labels(layouts, hot, u))
        show(boxes)
        labels += words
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


def _path(lay, cfg, hover, u):
    """Dots, handles and keys of one path."""
    d, sh, on = lay.data, Shapes(), hover[0] if hover else None
    if on == 'SEG':
        m = (d.frames >= hover[2] - 1e-3) & (d.frames <= hover[3] + 1e-3)
        sh.line(lay.path[m], (cfg.width + 5) * u, (1, 1, 1, 0.22))
    if lay.pivot is not None:                          # spokes, so the arc reads as a turn
        far = np.repeat(lay.pivot[None], len(lay.keys), 0)
        tint = np.tile((1, 1, 1, 0.16), (len(far), 1))
        sh.segments(far, lay.keys, 1.2 * u, tint, tint)
        sh.circles([lay.pivot], 3.4 * u, (1, 1, 1, 0.5), 16)
    if cfg.show_arrows:
        _arrows(sh, lay, u)
    if cfg.show_dots:
        # Shrink dots where frames crowd together, so the colour stays visible.
        gap = np.hypot(*np.diff(lay.dots, axis=0).T) if len(lay.dots) > 1 else np.ones(1)
        gap = float(np.nanmedian(gap)) if np.isfinite(gap).any() else 10.0
        k = min(max(gap / (9 * u), 0.35), 1.0)
        tone = 1.0 if S.editing else 0.92
        sh.circles(lay.dots, 3.4 * k * u, (0.04, 0.05, 0.08, 0.75 * k), 12)
        sh.circles(lay.dots, 2.3 * k * u, (tone, tone, tone, 1), 12)
    if on == 'DOT' and hover[2] < len(lay.dots):
        p = lay.dots[hover[2]]
        sh.stamp([p], ((circle(16), 7 * u, (1, 1, 1, 0.3)), (circle(16), 4.5 * u, (1, 1, 1, 1))))
    if S.editing and lay.handles:
        side = np.array([h[1] == 'OUT' for h in lay.handles])
        stub = np.array([h[4] for h in lay.handles])
        hot = np.array([on == 'HANDLE' and hover[2:4] == h[:2] for h in lay.handles])
        col = np.where(side[:, None], H_OUT, H_IN)
        stem = col.copy()
        stem[:, 3] = np.where(stub, 0.35, 0.75)
        layers = [(circle(16), np.where(hot, 7.5, 6.2) * u, INK),
                  (circle(16), np.where(hot, 6, 4.8) * u, col)]
        hole = stub & ~hot                             # hollow: nothing bends here yet
        if hole.any():
            ink = np.zeros((len(hole), 4)) + INK
            ink[~hole, 3] = 0
            layers.append((circle(16), np.where(hole, 2.2 * u, 0), ink))
        sh.pins(lay.keys[[h[0] for h in lay.handles]], lay.grips, 1.4 * u, stem, layers)
    if len(lay.keys):
        r, lit = np.full(len(lay.keys), 7.0 * u), d.is_sel & bool(S.editing)
        if on == 'KEY' and hover[2] < len(r):
            r[hover[2]] = 8.5 * u
        col = np.where(lit[:, None], KEY_SEL, KEY)
        rim = np.zeros((len(r), 4)) + (0.05, 0.05, 0.07, 0.9)
        layers = [(DIAMOND, r + 1.6 * u, rim), (DIAMOND, r, col)]
        if lit.any():
            halo = np.zeros((len(r), 4)) + (1, 0.75, 0.25, 0.28)
            halo[~lit, 3] = 0
            layers.insert(0, (circle(24), np.where(lit, r + 5 * u, 0), halo))
        sh.stamp(lay.keys, layers)
    return sh.batch()


def _labels(layouts, hover, u):
    """-> batch with the boxes, [text] of the speed labels."""
    sh, words, boxes, colors, radii = Shapes(), [], [], [], []
    for ti, lay in enumerate(layouts):
        for i, r, s in lay.labels:
            typing = S.typing and S.typing[0] == lay.target.id and \
                abs(S.typing[1] - lay.data.keys[i]) < 1e-3
            lit = typing or (hover and hover[:3] == ('LABEL', ti, i))
            boxes.append(r)
            colors.append((1.0, 0.78, 0.3, 1) if lit else INK)
            radii.append(6 * u)
            if not lit:
                boxes.append((r[0] + 5 * u, r[1] + 1.5 * u, r[2] - 5 * u, r[1] + 3.2 * u))
                colors.append((*lay.data.key_tint[i], 0.95))
                radii.append(1)
            words.append(((r[0] + r[2]) / 2, r[1] + 6 * u, (S.typing[2] + "|") if typing else s,
                          11, (0.08, 0.06, 0.02, 1) if lit else TEXT, 'CENTER'))
            p = lay.keys[i]
            words.append((p[0], p[1] - (46 if r[1] < p[1] else 22) * u,
                          f"{lay.data.keys[i]:g}", 9, MUTED, 'CENTER'))
    sh.rects(boxes, colors, radii)
    return sh.batch(), words


def _arrows(sh, lay, u):
    p = lay.path
    seg = np.hypot(*np.diff(p, axis=0).T)
    seg[~np.isfinite(seg)] = 0
    cum = np.concatenate(([0], np.cumsum(seg)))
    step = 110 * u
    i = np.searchsorted(cum, np.arange(step * 0.6, cum[-1], step)).clip(1, len(p) - 1)
    d = p[i] - p[i - 1]
    n = np.hypot(*d.T)
    ok = np.isfinite(n) & (n > 1e-6)
    i, d = i[ok], d[ok] / n[ok, None]
    side = np.stack((-d[:, 1], d[:, 0]), 1)
    c = np.ones((len(i), 4))
    c[:, :3] = lay.data.colors[i]
    tip = p[i] + d * 5 * u
    for s in (-0.8, 0.8):
        sh.segments(tip - (d + side * s) * 9 * u, tip, 2.2 * u, c, c)


def _graph(context, region, lay, u):
    """Speed over time for the active path. Click it to scrub."""
    rect, d = graph_rect(region), lay.data
    x0, y0, x1, y1 = rect
    show(cached('graph', region, (d, rect, u), lambda: _curve(d, rect, u)))
    gx0, gx1, gy0, gy1 = x0 + 10 * u, x1 - 10 * u, y0 + 9 * u, y1 - 24 * u
    now = context.scene.frame_current_final
    if d.f0 <= now <= d.f1:
        x, sh = gx0 + (now - d.f0) / (d.f1 - d.f0) * (gx1 - gx0), Shapes()
        sh.line(((x, gy0), (x, gy1 + 4 * u)), 1.5 * u, (1, 1, 1, 0.85))
        sh.flush()
    unit, name = lay.target.unit(context.scene)
    text(x0 + 10 * u, y1 - 16 * u, lay.target.label[:22], 11, TEXT)
    peak = float(d.vert_v.max())
    text(x1 - 10 * u, y1 - 16 * u,
         f"avg {fmt_speed(d.avg, unit, name)}   peak {fmt_speed(peak, unit, name)}{name}",
         10, MUTED, 'RIGHT')


def _curve(d, rect, u):
    """The speed graph without its playhead."""
    x0, y0, x1, y1 = rect
    sh = Shapes()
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
    sh.raw(np.stack((b[:-1], b[1:], a[1:], b[:-1], a[1:], a[:-1]), 1),
           np.stack((fill[:-1], fill[1:], fill[1:], fill[:-1], fill[1:], fill[:-1]), 1))
    sh.line(a, 2 * u, col)
    sh.diamonds(np.stack((X(d.keys), np.full(len(d.keys), gy0)), 1), 4 * u,
                np.where(d.is_sel[:, None], KEY_SEL, KEY))
    return sh.batch()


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
