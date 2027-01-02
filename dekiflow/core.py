# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve maths. No drawing, no UI.

A stretch between two location keys is a cubic Bezier in (time, x, y, z). When the
three channels share the same handle *times*, the xyz part (the shape) and the time
part (the timing) are independent: moving handle times changes speed and leaves the
path untouched, exactly. Everything here is built on that.
"""
import math
import bpy
import numpy as np
from mathutils import Matrix, Vector
from . import space
from .state import S

EPS = 1e-3
# Shortest handle when sliding a frame, as a fraction of the stretch. Shorter ones make the speed spike at the key.
LIMITS = (0.05, 0.95)
AUTO = {'AUTO', 'AUTO_CLAMPED', 'VECTOR'}
SELECT = ("select_control_point", "select_left_handle", "select_right_handle")


# ------------------------------------------------------------------ f-curves

def bag(idb, create=False):
    """The F-curve collection used by a data-block, on legacy and layered actions."""
    ad = idb.animation_data
    if not ad or not ad.action:
        return None
    act = ad.action
    if hasattr(act, "layers") and (act.is_action_layered or not hasattr(act, "fcurves")):
        handle = ad.action_slot_handle
        for layer in act.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    if cb.slot_handle == handle:
                        return cb.fcurves
        return None
    return act.fcurves


# Rigs have thousands of curves, so remember where each one sits in its collection.
_index = {}


def forget():
    """Call when curves may have been added, removed or reordered."""
    _index.clear()


def curve_index(idb, coll):
    """{data path: {array index: position in the collection}}."""
    act = idb.animation_data.action
    state = (act.as_pointer(), idb.animation_data.action_slot_handle
             if hasattr(idb.animation_data, "action_slot_handle") else 0, len(coll))
    hit = _index.get(idb.name_full)
    if hit and hit[0] == state:
        return hit[1]
    where = {}
    for n, fc in enumerate(coll):
        where.setdefault(fc.data_path, {})[fc.array_index] = n
    _index[idb.name_full] = (state, where)
    return where


def key_array(fc, name, kind=np.int32):
    a = np.empty(len(fc.keyframe_points), dtype=kind)
    fc.keyframe_points.foreach_get(name, a)
    return a


def enum_value(prop, name):
    return bpy.types.Keyframe.bl_rna.properties[prop].enum_items[name].value


def key_frames(fc):
    n = len(fc.keyframe_points)
    a = np.empty(n * 2, dtype=np.float32)
    fc.keyframe_points.foreach_get("co", a)
    return a[::2].astype(np.float64)


def kp_index(fc, frame):
    if fc is None or not len(fc.keyframe_points):
        return -1
    f = key_frames(fc)
    i = int(np.argmin(np.abs(f - frame)))
    return i if abs(f[i] - frame) < EPS * 5 else -1


def kp_at(fc, frame):
    i = kp_index(fc, frame)
    return fc.keyframe_points[i] if i >= 0 else None


def smooth_type(kp):
    """ALIGNED if both sides have the same slope, otherwise FREE."""
    c, l, r = kp.co, kp.handle_left, kp.handle_right
    ldx, rdx = c.x - l.x, r.x - c.x
    ok = False
    if ldx > 1e-5 and rdx > 1e-5:
        a, b = (c.y - l.y) / ldx, (r.y - c.y) / rdx
        ok = abs(a - b) <= 1e-3 * max(abs(a), abs(b), 1e-3)
    t = 'ALIGNED' if ok else 'FREE'
    lc, rc = l.copy(), r.copy()
    kp.handle_left_type = t
    kp.handle_right_type = t
    kp.handle_left, kp.handle_right = lc, rc


def freeze(kp):
    if kp.handle_left_type in AUTO or kp.handle_right_type in AUTO:
        smooth_type(kp)


def split_insert(fc, frame):
    """Insert a key without changing the curve (de Casteljau)."""
    kps = fc.keyframe_points
    n = len(kps)
    val = fc.evaluate(frame)
    fr = key_frames(fc)
    i = int(np.searchsorted(fr, frame))
    inside = 0 < i < n
    interp = kps[i - 1].interpolation if inside else (kps[0].interpolation if n else 'BEZIER')
    pts = None
    if inside and interp == 'BEZIER':
        freeze(kps[i - 1])
        freeze(kps[i])
        a, b = kps[i - 1], kps[i]
        p = [Vector(a.co), Vector(a.handle_right), Vector(b.handle_left), Vector(b.co)]
        clamp_handles(p)
        lo, hi = 0.0, 1.0
        for _ in range(50):
            u = (lo + hi) / 2
            x = bez(p[0].x, p[1].x, p[2].x, p[3].x, u)
            lo, hi = (u, hi) if x < frame else (lo, u)
        q0, q1, q2 = (p[j].lerp(p[j + 1], u) for j in range(3))
        r0, r1 = q0.lerp(q1, u), q1.lerp(q2, u)
        pts = (q0, r0, r0.lerp(r1, u), r1, q2)
    kp = kps.insert(frame, val, options={'FAST'})
    kp.interpolation = interp
    j = kp_index(fc, frame)
    if pts:
        a, m, b = kps[j - 1], kps[j], kps[j + 1]
        a.handle_right, b.handle_left = pts[0], pts[4]
        m.handle_left_type = m.handle_right_type = 'FREE'
        m.co = (frame, pts[2].y)
        m.handle_left, m.handle_right = pts[1], pts[3]
        smooth_type(m)
    else:
        m = kps[j]
        gaps = [abs(kps[k].co.x - frame) for k in (j - 1, j + 1) if 0 <= k < len(kps)]
        d = min(gaps) / 3 if gaps else 1.0
        m.handle_left_type = m.handle_right_type = 'AUTO_CLAMPED' if not inside else 'FREE'
        m.handle_left, m.handle_right = (frame - d, val), (frame + d, val)
    fc.update()
    return kp_at(fc, frame)


def bez(a, b, c, d, u):
    v = 1 - u
    return v * v * v * a + 3 * v * v * u * b + 3 * v * u * u * c + u * u * u * d


def clamp_handles(p):
    """Blender shortens handles that overlap in time; do the same."""
    T = p[3].x - p[0].x
    l1, l2 = abs(p[1].x - p[0].x), abs(p[3].x - p[2].x)
    if l1 + l2 > T and l1 + l2 > 0:
        k = T / (l1 + l2)
        p[1] = p[0] + (p[1] - p[0]) * k
        p[2] = p[3] + (p[2] - p[3]) * k


# ------------------------------------------------------------------- targets

class Target:
    """The location of an object or pose bone. Held by name, so undo cannot leave
    dangling pointers."""
    __slots__ = ("obj_name", "bone")
    turns = False                            # True for the rotation of something

    def __init__(self, obj_name, bone=""):
        self.obj_name, self.bone = obj_name, bone

    @property
    def id(self):
        return (self.obj_name, self.bone)

    @property
    def label(self):
        return self.bone or self.obj_name

    @property
    def obj(self):
        return bpy.data.objects.get(self.obj_name)

    @property
    def owner(self):
        o = self.obj
        return o.pose.bones.get(self.bone) if (o and self.bone and o.pose) else o

    @property
    def prop(self):
        return "location", 3

    def rest(self):
        """Value of the channels that have no curve."""
        return getattr(self.owner, self.prop[0])

    def space(self):
        return space.Place(self.matrix())

    def path(self, prop=None):
        prop = prop or self.prop[0]
        return self.owner.path_from_id(prop) if self.bone else prop

    def unit(self, scene):
        """Factor and name of the speed shown to the user."""
        return speed_unit(scene), " m/s"

    def curves(self, prop=None, n=None):
        o = self.obj
        if prop is None:
            prop, n = self.prop if o and self.owner else (None, 3)
        if o is None or self.owner is None:
            return [None] * n
        coll, path = bag(o), self.path(prop)
        if not coll:
            return [None] * n
        for _try in range(2):
            out = [None] * n
            for axis, pos in curve_index(o, coll).get(path, {}).items():
                if axis < n:
                    out[axis] = coll[pos]
            if all(fc is None or (fc.array_index == i and fc.data_path == path)
                   for i, fc in enumerate(out)):
                break
            forget()                         # reordered since we last looked
        return out

    def full_curves(self):
        """The curves, with every channel present."""
        fcs = self.curves()
        if None in fcs:
            coll, path, rest = bag(self.obj), self.path(), self.rest()
            first = next(iter(self.frames()), None)
            for i in range(len(fcs)):
                if fcs[i] is None:
                    fc = coll.new(path, index=i)
                    if first is not None:
                        fc.keyframe_points.insert(first, rest[i], options={'FAST'})
                        fc.update()
            fcs = self.curves()
        return fcs

    def has_keys(self):
        return any(fc is not None and len(fc.keyframe_points) for fc in self.curves())

    def editable(self):
        o = self.obj
        if not o or not o.animation_data or not o.animation_data.action:
            return False
        if not o.animation_data.action.is_editable:
            return False
        return not any(fc and fc.lock for fc in self.curves())

    def frames(self):
        arr = [key_frames(fc) for fc in self.curves() if fc and len(fc.keyframe_points)]
        if not arr:
            return np.empty(0)
        f = np.sort(np.concatenate(arr))
        keep = np.ones(len(f), bool)
        keep[1:] = np.diff(f) > EPS * 5
        return f[keep]

    def selected(self):
        sel = []
        for fc in self.curves():
            if fc:
                sel += key_frames(fc)[key_array(fc, "select_control_point", bool)].tolist()
        if not sel:
            return []
        fr = self.frames()
        s = np.sort(sel)
        i = np.searchsorted(s, fr)
        near = np.minimum(np.abs(fr - s[i.clip(0, len(s) - 1)]), np.abs(fr - s[(i - 1).clip(0)]))
        return fr[near < EPS * 5].tolist()

    def select(self, frames, extend=False):
        frames = np.sort(np.array(list(frames), float))
        for fc in self.curves():
            if fc and len(fc.keyframe_points):
                fr = key_frames(fc)
                on = np.zeros(len(fr), bool)
                if len(frames):
                    i = np.searchsorted(frames, fr)
                    on = np.minimum(np.abs(fr - frames[i.clip(0, len(frames) - 1)]),
                                    np.abs(fr - frames[(i - 1).clip(0)])) < EPS * 5
                if extend:
                    on = on | key_array(fc, "select_control_point", bool)
                for name in SELECT:
                    fc.keyframe_points.foreach_set(name, on)

    def matrix(self):
        """Maps location-channel values to world space (at the current frame)."""
        o, own = self.obj, self.owner
        if self.bone:
            b, mw = own.bone, o.matrix_world
            simple = (b.use_local_location and b.use_inherit_rotation
                      and b.inherit_scale == 'FULL')
            if not simple:
                return mw @ own.matrix @ own.matrix_basis.inverted_safe()
            if own.parent:
                return (mw @ own.parent.matrix @ own.parent.bone.matrix_local.inverted_safe()
                        @ b.matrix_local)
            return mw @ b.matrix_local
        delta = Matrix.Translation(o.delta_location)
        if o.parent is None:
            return delta
        if o.parent_type == 'OBJECT':
            return o.parent.matrix_world @ o.matrix_parent_inverse @ delta
        return o.matrix_world @ o.matrix_basis.inverted_safe() @ delta

    def values(self, frame):
        rest = self.rest()
        return Vector([fc.evaluate(frame) if fc else rest[i]
                       for i, fc in enumerate(self.curves())])

    def ensure_key(self, frame):
        for fc in self.full_curves():
            if kp_at(fc, frame) is None:
                split_insert(fc, frame)

    def update(self):
        for fc in self.curves():
            if fc:
                fc.update()
        o = self.obj
        if o and o.animation_data and o.animation_data.action:
            o.animation_data.action.update_tag()
            o.update_tag(refresh={'TIME'})


class Rotation(Target):
    """The rotation of an object or pose bone, shown as the arc of its tip."""
    __slots__ = ()
    turns = True

    @property
    def id(self):
        return (self.obj_name, self.bone, 'ROTATION')

    @property
    def prop(self):
        return ("rotation_quaternion", 4) if self.owner.rotation_mode == 'QUATERNION' \
            else ("rotation_euler", 3)

    def unit(self, scene):
        return math.degrees(scene.render.fps / scene.render.fps_base), "\u00b0/s"

    def locks(self):
        return tuple(self.owner.lock_rotation)

    def space(self):
        own, m = self.owner, self.matrix()
        tip = S.tips.get(self.id, (1, (0.0, 1.0, 0.0)))[1]
        size = getattr(getattr(bpy.context.scene, "dekiflow", None), "arc_size", 1.0)
        delta = None
        if not self.bone:
            d = own.delta_rotation_quaternion if own.rotation_mode == 'QUATERNION' \
                else own.delta_rotation_euler.to_quaternion()
            delta = d.normalized() if abs(d.w) < 1 - 1e-12 else None
        return space.Turn(m, m @ own.location, own.rotation_mode,
                          [x * size for x in tip], delta)

    def aim(self, values):
        """Choose which tip draws the arc, from sampled channel values."""
        own, held = self.owner, S.tips.get(self.id)
        if S.dragging and held:
            return
        if self.bone:
            size, first = own.bone.length, 1
        else:
            box = np.abs(np.array(own.bound_box) * np.array(own.scale)).max() \
                if own.type not in {'CAMERA', 'LIGHT', 'EMPTY'} else 0.0
            size, first = (float(box) * 1.15 if box > 1e-6 else 1.0), None
        S.tips[self.id] = space.best_tip(space.rotations(values, own.rotation_mode), size,
                                         held and held[0], first)


def target(tid):
    """Target from its id."""
    return Rotation(*tid[:2]) if len(tid) > 2 else Target(*tid)


def still(t):
    """True if the keys of a target never change its value."""
    return not any(np.ptp(_pairs(fc, name)[1::2]) > 1e-5 for fc in t.curves()
                   if fc and len(fc.keyframe_points) for name in ("co", "handle_right"))


def choose(name, bone, has, channel):
    """The location or the rotation of something, whichever should be shown, or None."""
    place, turn = Target(name, bone), Rotation(name, bone)
    place = place if has(place) and place.has_keys() else None
    turn = turn if turn.owner.rotation_mode != 'AXIS_ANGLE' and has(turn) and \
        turn.has_keys() else None
    if not (place and turn):
        return place or turn
    if channel != 'AUTO':
        return turn if channel == 'ROTATION' else place
    # Keyed on both: show what moves, and do not change our mind halfway through an edit.
    turns = S.auto.get((name, bone)) if S.editing else None
    if turns is None:
        turns = still(place) and not still(turn)
        if S.editing:
            S.auto[(name, bone)] = turns
    return turn if turns else place


def gather_all(context, first_only=False, only=None):
    """Selected targets that have keys, active one first. `only`: just this channel."""
    cfg = getattr(context.scene, "dekiflow", None)
    channel = only or (cfg.channel if cfg else 'AUTO')
    active, out, keyed = context.active_object, [], {}

    def has(t):
        name = t.obj_name
        if name not in keyed:                # one pass per action, however many bones
            coll = bag(t.obj)
            keyed[name] = curve_index(t.obj, coll) if coll else ()
        return bool(keyed[name]) and t.path() in keyed[name]
    if context.mode == 'POSE':
        ab = context.active_pose_bone
        bones = sorted(context.selected_pose_bones or [], key=lambda b: b != ab)
        for b in bones:
            t = choose(b.id_data.name, b.name, has, channel)
            if t and only in {None, 'ROTATION' if t.turns else 'LOCATION'}:
                out.append(t)
                if first_only:
                    break
    elif context.mode == 'OBJECT':
        objs = [o for o in context.view_layer.objects if o.select_get()]
        for o in sorted(objs, key=lambda o: o != active):
            t = choose(o.name, "", has, channel)
            if t and only in {None, 'ROTATION' if t.turns else 'LOCATION'}:
                out.append(t)
                if first_only:
                    break
    return out


def gather(context):
    """The targets being shown and edited: the active one, or all selected if asked for."""
    cfg = getattr(context.scene, "dekiflow", None)
    return gather_all(context, first_only=cfg is None or cfg.scope == 'ACTIVE')


# ---------------------------------------------------------------- snapshots

_SNAP = (("handle_left_type", np.int32, 1), ("handle_right_type", np.int32, 1),
         ("interpolation", np.int32, 1), ("easing", np.int32, 1), ("co", np.float32, 2),
         ("handle_left", np.float32, 2), ("handle_right", np.float32, 2),
         *((name, bool, 1) for name in SELECT[:1]))


def snapshot(target):
    snap = []
    for i, fc in enumerate(target.curves()):
        if fc is None:
            continue
        kps, data = fc.keyframe_points, []
        for name, kind, width in _SNAP:
            a = np.empty(len(kps) * width, dtype=kind)
            kps.foreach_get(name, a)
            data.append(a)
        snap.append((i, len(kps), data))
    return snap


def restore(target, snap):
    have = {i for i, _n, _d in snap}
    for i, fc in enumerate(target.curves()):
        if fc and i not in have:
            bag(target.obj).remove(fc)
            forget()
    fcs = target.curves()
    for i, n, data in snap:
        kps = fcs[i].keyframe_points
        if len(kps) != n:
            kps.clear()
            kps.add(n)
        for (name, _kind, _w), a in zip(_SNAP, data):
            kps.foreach_set(name, a)
        for name in SELECT[1:]:
            kps.foreach_set(name, data[-1])


# ----------------------------------------------------------------- segments

class Seg:
    """A stretch between two keys: P0 + O0 ... P1 + O1 in space, a..b in time (0-1)."""
    __slots__ = ("f0", "f1", "P0", "P1", "O0", "O1", "a", "b")

    @property
    def T(self):
        return self.f1 - self.f0

    def pos(self, u):
        u = np.asarray(u, float)[:, None]
        p0, p3 = np.array(self.P0), np.array(self.P1)
        return bez(p0, p0 + np.array(self.O0), p3 + np.array(self.O1), p3, u)

    def time(self, u):
        return bez(0.0, self.a, self.b, 1.0, np.asarray(u, float))


def read_seg(target, f0, f1):
    """Read a stretch, converting it to synchronised Bezier handles. Writes keys."""
    target.ensure_key(f0)
    target.ensure_key(f1)
    s = Seg()
    s.f0, s.f1 = f0, f1
    T = f1 - f0
    fcs = target.curves()
    P0, P1, D0, D1, X0, X1, W0, W1 = ([0.0] * len(fcs) for _ in range(8))
    for i, fc in enumerate(fcs):
        k0, k1 = kp_at(fc, f0), kp_at(fc, f1)
        P0[i], P1[i] = k0.co.y, k1.co.y
        if k0.interpolation == 'BEZIER':
            p = [Vector(k0.co), Vector(k0.handle_right), Vector(k1.handle_left), Vector(k1.co)]
            clamp_handles(p)
            x0, x1 = max(p[1].x - f0, 1e-4), max(f1 - p[2].x, 1e-4)
            D0[i], D1[i] = (p[1].y - P0[i]) / x0, (p[2].y - P1[i]) / x1
        else:
            x0 = x1 = T / 3
            if k0.interpolation == 'LINEAR':
                D0[i] = (P1[i] - P0[i]) / T
                D1[i] = -D0[i]
            elif k0.interpolation != 'CONSTANT':
                h = T * 0.01
                D0[i] = (fc.evaluate(f0 + h) - P0[i]) / h
                D1[i] = (fc.evaluate(f1 - h) - P1[i]) / h
        moving = abs(P1[i] - P0[i]) + (abs(D0[i]) + abs(D1[i])) * T
        X0[i], X1[i] = x0, x1
        W0[i] = W1[i] = moving + 1e-9
    x0 = sum(x * w for x, w in zip(X0, W0)) / sum(W0)
    x1 = sum(x * w for x, w in zip(X1, W1)) / sum(W1)
    s.P0, s.P1 = Vector(P0), Vector(P1)
    s.O0, s.O1 = Vector(D0) * x0, Vector(D1) * x1
    s.a, s.b = x0 / T, 1 - x1 / T
    write_seg(target, s)
    return s


def write_seg(target, s):
    T = s.T
    for i, fc in enumerate(target.curves()):
        k0, k1 = kp_at(fc, s.f0), kp_at(fc, s.f1)
        k0.interpolation = 'BEZIER'
        for k in (k0, k1):
            l, r = k.handle_left.copy(), k.handle_right.copy()
            k.handle_left_type = k.handle_right_type = 'FREE'
            k.handle_left, k.handle_right = l, r
        k0.handle_right = (s.f0 + s.a * T, s.P0[i] + s.O0[i])
        k1.handle_left = (s.f0 + s.b * T, s.P1[i] + s.O1[i])


def finish_keys(target, frames):
    """Tidy handle types after an edit so the Graph Editor shows sensible handles."""
    for fc in target.curves():
        for f in frames:
            k = kp_at(fc, f)
            if k:
                smooth_type(k)
    target.update()


def add_key(target, frame):
    """Add a key on every channel without disturbing the motion."""
    fr = target.frames()
    i = int(np.searchsorted(fr, frame))
    if 0 < i < len(fr):
        kind = {kp.interpolation for fc in target.curves() if fc
                for kp in [kp_at(fc, fr[i - 1])] if kp}
        if kind == {'BEZIER'}:
            read_seg(target, fr[i - 1], fr[i])
    target.ensure_key(frame)
    if 0 < i < len(fr):
        finish_keys(target, (fr[i - 1], frame, fr[i]))
    target.update()


def neighbours(target, frame):
    fr = target.frames()
    if not len(fr):
        return None, None
    i = int(np.argmin(np.abs(fr - frame)))
    return (fr[i - 1] if i > 0 else None), (fr[i + 1] if i + 1 < len(fr) else None)


# -------------------------------------------------------------------- speed

def speed_unit(scene):
    """World units per frame -> metres per second."""
    return scene.render.fps / scene.render.fps_base * scene.unit_settings.scale_length


def set_speed(target, frame, speed, side='BOTH'):
    """Set the speed (world units or radians per frame) at a key. Keeps the shape if possible."""
    sp = target.space()
    prev, nxt = neighbours(target, frame)
    ins = read_seg(target, prev, frame) if prev is not None else None
    out = read_seg(target, frame, nxt) if nxt is not None else None
    at = out.P0 if out else ins.P1
    # Direction to use when a side has no handle of its own.
    dirs = []
    for off, sgn in ((out and out.O0, 1), (ins and ins.O1, -1)):
        if off and off.length > 1e-7:
            dirs.append(off.normalized() * sgn)
    if not dirs:
        d = (out.P1 if out else ins.P1) - (ins.P0 if ins else out.P0)
        dirs = [d.normalized() if d.length > 1e-7 else Vector([1.0] + [0.0] * (len(d) - 1))]

    def solve(off, reach, other, sign, T):
        """-> new offset, new handle length (fraction of T)."""
        w = sp.rate(at, off)
        if speed <= 1e-9:
            return off * 0.0, max(reach, 1 / 3)
        if w < 1e-7:
            d = dirs[0] * sign
            x = max(reach, 0.2)
            return d * (speed * x * T / max(sp.rate(at, d), 1e-9)), x
        x = w / speed / T
        c = min(max(x, 0.04), max(1 - other, 0.05))
        return (off * (speed * c * T / w) if abs(c - x) > 1e-9 else off), c

    if out and side in {'BOTH', 'OUT'}:
        out.O0, out.a = solve(out.O0, out.a, 1 - out.b, 1, out.T)
        out.a = min(out.a, out.b)
        write_seg(target, out)
    if ins and side in {'BOTH', 'IN'}:
        ins.O1, x = solve(ins.O1, 1 - ins.b, ins.a, -1, ins.T)
        ins.b = max(1 - x, ins.a)
        write_seg(target, ins)
    finish_keys(target, [f for f in (prev, frame, nxt) if f is not None])


def set_handle(target, frame, side, offset, single=False):
    """Point a handle at a new offset (channel space); mirror it unless `single`."""
    prev, nxt = neighbours(target, frame)
    ins = read_seg(target, prev, frame) if prev is not None else None
    out = read_seg(target, frame, nxt) if nxt is not None else None
    xi = (1 - ins.b) * ins.T if ins else 0
    xo = out.a * out.T if out else 0
    if side == 'OUT' and out:
        out.O0 = offset
        if ins and not single:
            ins.O1 = -offset * (xi / max(xo, 1e-6))
    elif side == 'IN' and ins:
        ins.O1 = offset
        if out and not single:
            out.O0 = -offset * (xo / max(xi, 1e-6))
    for s in (ins, out):
        if s:
            write_seg(target, s)
    finish_keys(target, [f for f in (prev, frame, nxt) if f is not None])


# ------------------------------------------------------------------- timing

def fit_time(s, us, ts, weight=None):
    """Least-squares handle times so that time(us) ~ ts, within what Blender allows."""
    us, ts = np.asarray(us, float), np.asarray(ts, float)
    w1, w2 = 3 * (1 - us) ** 2 * us, 3 * (1 - us) * us ** 2
    y = ts - us ** 3
    lo, hi = 0.01, 0.99                      # the target timing already rules out spikes

    def err(a, b):
        return float(np.sum((w1 * a + w2 * b - y) ** 2))

    A = np.stack((w1, w2), 1)
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    if not (lo <= a <= b <= hi):
        best = []
        n = w1 + w2
        d = float(np.clip(n @ y / (n @ n), lo, hi))
        best.append((d, d))                                             # a == b
        b_ = float(np.clip(w2 @ (y - w1 * lo) / (w2 @ w2), lo, hi))
        best.append((lo, b_))                                           # a == lo
        a_ = float(np.clip(w1 @ (y - w2 * hi) / (w1 @ w1), lo, hi))
        best.append((a_, hi))                                           # b == hi
        a, b = min(best, key=lambda p: err(*p))
    s.a, s.b = float(a), float(b)


def slide_frame(target, f0, f1, frame, u):
    """Retime so the object is at path parameter `u` on `frame`. Shape is untouched."""
    s = read_seg(target, f0, f1)
    t = (frame - f0) / s.T
    w1, w2 = 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u * u
    lo, hi = LIMITS
    a, b = s.a, s.b
    for _ in range(12):                      # smallest change, projected on the limits
        r = t - bez(0, a, b, 1, u)
        n = w1 * w1 + w2 * w2
        if n < 1e-12 or abs(r) < 1e-7:
            break
        a, b = a + w1 * r / n, b + w2 * r / n
        a, b = min(max(a, lo), hi), min(max(b, lo), hi)
        if a > b:
            a = b = (a + b) / 2
    s.a, s.b = a, b
    write_seg(target, s)
    finish_keys(target, (f0, f1))


def arc_table(s, gaps, n=65):
    """(u, normalised distance, total length) along a stretch. `gaps` measures the steps."""
    u = np.linspace(0, 1, n)
    d = np.concatenate(([0], np.cumsum(gaps(s.pos(u)))))
    return u, (d / d[-1] if d[-1] > 1e-9 else u), float(d[-1])


def ease_xy(e, n=257):
    q = np.linspace(0, 1, n)
    return bez(0, e[0], e[2], 1, q), bez(0, e[1], e[3], 1, q)


def ease_segment(target, f0, f1, e, mode='SHAPE'):
    """Apply a cubic-bezier ease (x1, y1, x2, y2) to a stretch.

    SHAPE  keep the path exactly, get as close to the ease as two keys allow
    KEYS   keep the path and follow the ease closely by adding two in-between keys

    Straight stretches need no extra keys. Eases that overshoot leave the path anyway,
    so they always use the two existing keys.
    """
    size_of = target.space().flat

    def gaps(p):
        return size_of(np.diff(p, axis=0))
    s = read_seg(target, f0, f1)
    u, d, L = arc_table(s, gaps)
    if L < 1e-7:
        finish_keys(target, (f0, f1))
        return
    chord = s.P1 - s.P0
    straight = size_of(chord) > 0.9995 * L
    ex, ey = ease_xy(e)
    overshoot = ey.min() < -1e-4 or ey.max() > 1 + 1e-4
    overlap = e[0] > e[2] and mode == 'KEYS' and f1 - f0 >= 6
    if overshoot or (straight and not overlap):
        d0 = s.O0.normalized() if s.O0.length > 1e-7 else chord.normalized()
        d1 = -s.O1.normalized() if s.O1.length > 1e-7 else chord.normalized()
        if straight:
            d0 = d1 = chord.normalized()
        size = L / max(float(size_of(d0)), 1e-9), L / max(float(size_of(d1)), 1e-9)
        x1, x2 = min(max(e[0], 0.0), 1.0), min(max(e[2], 0.0), 1.0)
        y1, y2 = e[1], 1 - e[3]
        if x1 > x2:                          # handles overlap: shorten like Blender does
            k = 1 / (x1 + 1 - x2)
            x1, x2, y1, y2 = x1 * k, 1 - (1 - x2) * k, y1 * k, y2 * k
        s.O0, s.O1 = d0 * (y1 * size[0]), -d1 * (y2 * size[1])
        s.a, s.b = max(x1, 0.001), min(x2, 0.999)
        write_seg(target, s)
        finish_keys(target, (f0, f1))
        return
    if straight:                             # a flat, evenly spaced line to cut up
        s.O0, s.O1 = chord / 3, -chord / 3
        u, d, L = arc_table(s, gaps)
    T_of_u = np.interp(d, np.maximum.accumulate(ey), ex)
    if mode == 'KEYS' and f1 - f0 >= 6:
        frames = [round(f0 + (f1 - f0) * k) for k in (0.25, 0.75)]
        us = [float(np.interp((f - f0) / s.T, T_of_u, u)) for f in frames]
        cuts, times = [0.0, *us, 1.0], [f0, *frames, f1]
        P = [np.array(s.P0), np.array(s.P0 + s.O0), np.array(s.P1 + s.O1), np.array(s.P1)]
        for f in frames:
            target.ensure_key(f)
        for j in range(3):
            c = sub_bezier(P, cuts[j], cuts[j + 1])
            q = Seg()
            q.f0, q.f1 = times[j], times[j + 1]
            q.P0, q.P1 = Vector(c[0]), Vector(c[3])
            q.O0, q.O1 = Vector(c[1] - c[0]), Vector(c[2] - c[3])
            v = np.linspace(0, 1, 33)
            tt = np.interp(cuts[j] + v * (cuts[j + 1] - cuts[j]), u, T_of_u) * s.T + f0
            fit_time(q, v, (tt - q.f0) / q.T)
            for i, fc in enumerate(target.curves()):
                for f, p in ((q.f0, q.P0), (q.f1, q.P1)):
                    k = kp_at(fc, f)
                    k.co = (k.co.x, p[i])
            write_seg(target, q)
        finish_keys(target, times)
        return
    fit_time(s, u, T_of_u)
    write_seg(target, s)
    finish_keys(target, (f0, f1))


def sub_bezier(P, u0, u1):
    def split(P, u):
        a = [P[i] * (1 - u) + P[i + 1] * u for i in range(3)]
        b = [a[i] * (1 - u) + a[i + 1] * u for i in range(2)]
        c = b[0] * (1 - u) + b[1] * u
        return [P[0], a[0], b[0], c], [c, b[1], a[2], P[3]]
    right = split(P, u0)[1] if u0 > 0 else P
    k = (u1 - u0) / (1 - u0) if u0 < 1 else 0
    return split(right, k)[0] if k < 1 else right


def native_ease(target, f0, f1, kind):
    """Blender's own BOUNCE / ELASTIC interpolation."""
    target.ensure_key(f0)
    target.ensure_key(f1)
    for fc in target.curves():
        k = kp_at(fc, f0)
        k.interpolation, k.easing = kind, 'AUTO'
    target.update()


def reset_segment(target, f0, f1):
    for fc in target.curves():
        if not fc:
            continue
        a, b = kp_at(fc, f0), kp_at(fc, f1)
        if a:
            a.interpolation = 'BEZIER'
            a.handle_left_type = a.handle_right_type = 'AUTO_CLAMPED'
        if b:
            b.handle_left_type = b.handle_right_type = 'AUTO_CLAMPED'
    target.update()


def retime(fc, mapping):
    """Move keys in time ({old: new}); handles stretch with the gap they live in."""
    kps = fc.keyframe_points
    old = [(k.co.x, k.handle_left.copy(), k.handle_right.copy()) for k in kps]

    def new(x):
        for a, b in mapping.items():
            if abs(a - x) < EPS * 5:
                return b
        return x
    nx = [new(o[0]) for o in old]
    for i, k in enumerate(kps):
        x, hl, hr = old[i]
        kl = (nx[i] - nx[i - 1]) / (x - old[i - 1][0]) if i else 1
        kr = (nx[i + 1] - nx[i]) / (old[i + 1][0] - x) if i + 1 < len(kps) else 1
        k.co = (nx[i], k.co.y)
        k.handle_left = (nx[i] - (x - hl.x) * kl, hl.y)
        k.handle_right = (nx[i] + (hr.x - x) * kr, hr.y)


def other_curves(target):
    """Every other channel of the same object or bone."""
    o = target.obj
    loc = target.path()
    prefix = target.owner.path_from_id() + "." if target.bone else ""
    return [fc for fc in bag(o) or () if fc.data_path != loc and
            (fc.data_path.startswith(prefix) if target.bone
             else not fc.data_path.startswith("pose.bones"))]


def shift_keys(target, frames, delta, others=False):
    """Move keys in time, stopping at their neighbours. Returns the applied shift."""
    all_f = list(target.frames())
    sel = [f for f in all_f if any(abs(f - s) < EPS * 5 for s in frames)]
    rest = [f for f in all_f if f not in sel]
    for f in sel:
        for r in rest:
            if delta > 0 and r > f:
                delta = min(delta, max(r - f - 1, 0))
            if delta < 0 and r < f:
                delta = max(delta, min(r - f + 1, 0))
    if delta:
        m = {f: f + delta for f in sel}
        for fc in [c for c in target.curves() if c] + (other_curves(target) if others else []):
            retime(fc, m)
            fc.update()
        target.update()
    return delta


def even_speed(target, frames, whole=False, others=True):
    """Retime inner keys so the whole run is covered at one speed. -> spread before/after."""
    fr = [f for f in target.frames() if frames[0] - EPS <= f <= frames[-1] + EPS]
    gaps = target.space().gaps
    segs = [read_seg(target, a, b) for a, b in zip(fr, fr[1:])]
    tabs = [arc_table(s, gaps) for s in segs]
    L = np.array([t[2] for t in tabs])
    if L.sum() < 1e-7:
        return None
    before = speed_spread(target, fr[0], fr[-1])
    # A pause has no length; keep its keys at least one frame apart.
    cum = np.concatenate(([0], np.cumsum(L))) / L.sum()
    new = fr[0] + cum * (fr[-1] - fr[0])
    if whole:
        new = np.round(new)
        new[0], new[-1] = fr[0], fr[-1]
    gap = 1.0 if whole else min(0.25, (fr[-1] - fr[0]) / (2 * len(fr)))
    for i in range(1, len(new)):
        new[i] = max(new[i], new[i - 1] + gap)
    new[-1] = fr[-1]
    for i in range(len(new) - 2, 0, -1):
        new[i] = min(new[i], new[i + 1] - gap)
    m = {a: float(b) for a, b in zip(fr, new)}
    for fc in target.curves() + (other_curves(target) if others else []):
        retime(fc, m)
        fc.update()
    for s, (u, d, _l), a, b in zip(segs, tabs, new, new[1:]):
        s.f0, s.f1 = float(a), float(b)
        fit_time(s, u, d)
        write_seg(target, s)
    finish_keys(target, new)
    return before, speed_spread(target, fr[0], fr[-1])


def speed_spread(target, f0, f1):
    _f, _p, v = sample(target, f0, f1, 4)
    return float(v.std() / v.mean()) if len(v) and v.mean() > 1e-9 else 0.0


def gravity_arc(target, f0, f1, g_vec):
    """Make a stretch a true ballistic arc. `g_vec` is world units per frame squared."""
    s = read_seg(target, f0, f1)
    g = target.matrix().to_3x3().inverted_safe() @ g_vec
    T = s.T
    v0 = (s.P1 - s.P0) / T - g * (T / 2)
    v1 = v0 + g * T
    s.a, s.b = 1 / 3, 2 / 3
    s.O0, s.O1 = v0 * (T / 3), -v1 * (T / 3)
    write_seg(target, s)
    finish_keys(target, (f0, f1))


# ----------------------------------------------------------------- sampling

def sample(target, f0, f1, per_frame):
    """-> frames, world positions, speed per interval (world units or radians per frame)."""
    fr, loc = sample_local(target, f0, f1, per_frame)
    sp = target.space()
    return fr, sp.world(loc), sp.gaps(loc) / np.maximum(np.diff(fr), 1e-9)


def sample_local(target, f0, f1, per_frame):
    """-> frames, channel values. Independent of parents and rig pose."""
    n = max(int(round((f1 - f0) * per_frame)), 1)
    fr = np.linspace(f0, f1, min(n, 4000) + 1)
    rest, fcs = target.rest(), target.curves()
    loc = np.empty((len(fr), len(fcs)))
    lst = fr.tolist()
    for i, fc in enumerate(fcs):
        if fc is None:
            loc[:, i] = rest[i]
        else:
            ev = fc.evaluate
            loc[:, i] = [ev(f) for f in lst]
    return fr, loc


def signature(target):
    """Changes whenever the curves do. Says nothing about parents or the rig pose."""
    out, rest = [], target.rest()
    for i, fc in enumerate(target.curves()):
        if fc is None:
            out.append(rest[i])
            continue
        out.append(tuple(key_array(fc, name, kind).tobytes() if width == 1 else
                         _pairs(fc, name).tobytes() for name, kind, width in _WATCH))
        out.append(_modifiers(fc))
    out.append(target.prop)
    return tuple(out)


_WATCH = (("co", np.float32, 2), ("handle_left", np.float32, 2), ("handle_right", np.float32, 2),
          ("interpolation", np.int32, 1), ("select_control_point", bool, 1))


def _pairs(fc, name):
    a = np.empty(len(fc.keyframe_points) * 2, dtype=np.float32)
    fc.keyframe_points.foreach_get(name, a)
    return a


def _modifiers(fc):
    return (fc.extrapolation, len(fc.modifiers))
