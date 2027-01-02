# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve maths checks. Run from anywhere:

blender -b --factory-startup --python-exit-code 1 --python tests/test_core.py
"""
import math
import os
import sys
import types

import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector

# Load core.py alone, without registering the add-on.
pkg = types.ModuleType("dekiflow")
pkg.__path__ = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dekiflow")]
sys.modules["dekiflow"] = pkg
from dekiflow import core  # noqa: E402

FAILED = []


def check(name, ok, *info):
    print("ok  " if ok else "FAIL", name, *info)
    if not ok:
        FAILED.append(name)


def make(keys=((1, (0, 0, 0)), (20, (4, 2, 3)), (40, (8, 0, 0)), (50, (9, 5, 1))), interp=None):
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    for frame, loc in keys:
        obj.location = loc
        obj.keyframe_insert('location', frame=frame)
    if interp:
        for fc in core.bag(obj):
            for k in fc.keyframe_points:
                k.interpolation = interp
    return obj, core.Target(obj.name)


def prepared(**kw):
    """A target whose handles are already synchronised, so shapes can be compared."""
    obj, t = make(**kw)
    core.read_seg(t, 1, 20)
    core.read_seg(t, 20, 40)
    core.finish_keys(t, (1, 20, 40))
    return obj, t


def points(t, a, b, n=60):
    return core.sample(t, a, b, n)[1]


def deviation(a, b):
    """Largest distance from points of `a` to polyline `b`."""
    start, d = b[:-1], np.diff(b, axis=0)
    length = np.maximum((d ** 2).sum(1), 1e-18)
    worst = 0.0
    for p in a[::7]:
        q = np.clip(((p - start) * d).sum(1) / length, 0, 1)[:, None]
        worst = max(worst, float(np.sqrt(((start + d * q - p) ** 2).sum(1).min())))
    return worst


for interp in (None, 'LINEAR'):
    tag = interp or 'BEZIER'
    _, t = make(interp=interp)
    before = points(t, 1, 50, 10)
    core.add_key(t, 10)
    check(f"{tag}: adding a key keeps the motion", np.abs(before - points(t, 1, 50, 10)).max() < 1e-4)

    _, t = prepared(interp=interp)
    shape = points(t, 1, 40)
    want = core.read_seg(t, 20, 40).pos([0.5])[0]
    core.slide_frame(t, 20, 40, 26, 0.5)
    check(f"{tag}: sliding a frame lands on target",
          np.linalg.norm(np.array(t.values(26)) - want) < 1e-3)
    check(f"{tag}: sliding a frame keeps the shape", deviation(shape, points(t, 1, 40)) < 1e-3)

    for name, ease in (("in", (.32, 0, .67, 0)), ("in-out", (.65, 0, .35, 1))):
        for mode in ('SHAPE', 'KEYS'):
            _, t = prepared(interp=interp)
            shape = points(t, 20, 40)
            core.ease_segment(t, 20, 40, ease, mode)
            check(f"{tag}: ease {name} {mode} keeps the shape",
                  deviation(shape, points(t, 20, 40)) < 2e-3)
            if mode == 'KEYS':
                fr, _p, v = core.sample(t, 20, 40, 10)
                d = np.concatenate(([0], np.cumsum(v)))
                x, y = core.ease_xy(ease)
                err = np.abs(d / d[-1] - np.interp((fr - 20) / 20, x, y)).max()
                check(f"{tag}: ease {name} is followed closely", err < 0.05, round(float(err), 3))

_, t = prepared()
shape, snap = points(t, 1, 40), core.snapshot(t)
for speed in (0.2, 0.6, 1.5):
    core.set_speed(t, 20, speed)
    v = core.sample(t, 19.98, 20.02, 100)[2].mean()
    check(f"speed {speed} is set and keeps the shape",
          abs(v - speed) < 0.08 * speed and deviation(shape, points(t, 1, 40)) < 1e-3)
    core.restore(t, snap)
core.set_speed(t, 20, 0)
check("speed 0 stops at the key", core.sample(t, 19.99, 20.01, 400)[2].max() < 0.01)
core.restore(t, snap)
check("restore is exact", deviation(shape, points(t, 1, 40)) < 1e-6)

obj, t = prepared()
obj.keyframe_insert('rotation_euler', frame=20)
core.read_seg(t, 40, 50)
core.finish_keys(t, (40, 50))
shape = points(t, 1, 50)
before, after = core.even_speed(t, [1, 20, 40, 50])
check("even speed", after < before * 0.4 and after < 0.06, round(before, 3), round(after, 3))
check("even speed keeps the shape", deviation(shape, points(t, 1, 50)) < 1e-3)
check("other channels move along", all(
    abs(k.co.x - t.frames()[1]) < 1e-2 for fc in core.other_curves(t) for k in fc.keyframe_points))

_, t = make(((1, (0, 0, 0)), (25, (4, 0, 0))))
g = 9.81 / 24 ** 2
core.gravity_arc(t, 1, 25, Vector((0, 0, -g)))
z = np.array([t.values(1 + i)[2] for i in range(25)])
check("gravity arc is a parabola",
      np.abs(z - [0.5 * g * i * (24 - i) for i in range(25)]).max() < 1e-4)

_, t = make()
check("keys stop at their neighbours", math.isclose(core.shift_keys(t, [20], 100), 19))

print(f"{len(FAILED)} failed" if FAILED else "all passed")
# ---------------------------------------------------------------- rotations

def spinner(mode, bone=False, tilt=True):
    """Something with four rotation keys, under a rotated and scaled parent."""
    if bone:
        bpy.ops.object.armature_add(enter_editmode=True)
        arm = bpy.context.object
        root = arm.data.edit_bones[0]
        child = arm.data.edit_bones.new("Child")
        child.parent, child.head, child.tail = root, root.tail, (0.6, 0.3, 1.4)
        child.roll = 0.7
        bpy.ops.object.mode_set(mode='POSE')
        arm.rotation_euler, arm.scale = (0.3, 0.2, 1), (1.5, 1.5, 1.5)
        own = arm.pose.bones["Child"]
        arm.pose.bones[0].rotation_mode = 'XYZ'
        arm.pose.bones[0].rotation_euler = (0.2, 0.4, 0.1)
        t = core.Rotation(arm.name, "Child")
    else:
        bpy.ops.object.empty_add(rotation=(0.4, 0.2, 0.9))
        parent = bpy.context.object
        bpy.ops.mesh.primitive_cube_add()
        own = bpy.context.object
        own.parent, own.location = parent, (1, 2, 3)
        if tilt:
            own.delta_rotation_euler = (0.2, -0.1, 0.3)
            own.delta_rotation_quaternion = Euler((0.2, -0.1, 0.3)).to_quaternion()
        t = core.Rotation(own.name)
    own.rotation_mode = mode
    q = mode == 'QUATERNION'
    for frame, e in ((1, (0, 0, 0)), (20, (0.5, 0.3, 1)), (40, (1, -0.4, 2)), (50, (0.2, 0, 1.2))):
        if q:
            own.rotation_quaternion = Euler(e).to_quaternion()
        else:
            own.rotation_euler = e
        own.keyframe_insert("rotation_quaternion" if q else "rotation_euler", frame=frame)
    bpy.context.view_layer.update()
    t.aim(core.sample_local(t, 1, 50, 2)[1])
    return own, t


def done():
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')


def tip_error(t):
    """Distance between our arc and where Blender really puts the tip."""
    worst = 0.0
    for f in (1, 9, 20, 33, 47):
        bpy.context.scene.frame_set(f)
        sp, own = t.space(), t.owner
        M = t.obj.matrix_world @ own.matrix if t.bone else own.matrix_world
        worst = max(worst, (M @ Vector(sp.tip) - Vector(sp.world(np.array([t.values(f)]))[0])).length)
    return worst


for mode in ('XYZ', 'ZYX', 'YXZ', 'XZY', 'QUATERNION'):
    for bone in (False, True):
        tag = f"{'bone' if bone else 'object'} {mode}"
        own, t = spinner(mode, bone)
        err = tip_error(t)
        check(f"arc follows Blender: {tag}", err < 1e-4, err)
        # Speed in the label = speed measured around the key
        core.set_speed(t, 20, 0.03)
        sp, h = t.space(), 0.01
        ch = [np.array([t.values(20 + d)]) for d in (-h, 0, h)]
        v = [float(sp.between(a, b)[0]) / h for a, b in zip(ch, ch[1:])]
        check(f"set speed: {tag}", all(abs(x - 0.03) < 0.0015 for x in v), v)
        # Turning a key moves its tip with the turn, and the handles come along
        c = np.array(t.values(40))
        off = core.read_seg(t, 20, 40).O1
        swing = Quaternion((0.3, 0.5, 0.8), 0.6)
        new, (o2,) = sp.turned(c, [np.array(off)], swing)
        a, b = Vector(sp.world(c)[0] - sp.pivot), Vector(sp.world(new)[0] - sp.pivot)
        check(f"turn a key: {tag}", (swing @ a - b).length < 1e-5, (swing @ a - b).length)
        g0, g1 = Vector(sp.spin(c)[0] @ np.array(off)), Vector(sp.spin(new)[0] @ o2)
        local = sp.parent.inverted() @ swing @ sp.parent
        check(f"handles turn too: {tag}", (local @ g0 - g1).length < 1e-3 * max(g0.length, 1),
              (local @ g0 - g1).length)
        # Timing tools leave the arc alone
        ref = core.sample(t, 1, 50, 40)[1]
        core.ease_segment(t, 20, 40, (0.42, 0, 0.58, 1))
        core.slide_frame(t, 20, 40, 30, 0.4)
        dev = deviation(core.sample(t, 1, 50, 10)[1], ref)
        check(f"timing keeps the arc: {tag}", dev < 2e-3, dev)
        r = core.even_speed(t, [1, 20, 40, 50])
        check(f"even speed: {tag}", r[1] < r[0] and r[1] < 0.12, r)
        snap, sig = core.snapshot(t), core.signature(t)
        t.ensure_key(5)
        core.restore(t, snap)
        t.update()
        check(f"restore: {tag}", core.signature(t) == sig)
        done()

own, t = spinner('XYZ', tilt=False)
sp = t.space()
many = np.array((0.1, 0.0, math.radians(1100)))
new, _ = sp.turned(many, [], sp.parent @ Quaternion((0, 0, 1), 0.2) @ sp.parent.inverted())
check("extra turns survive", abs(new[2] - many[2] - 0.2) < 1e-3, new)
new, _ = sp.turned(many, [], Quaternion((1, 2, 3), 0.5), (True, False, True))
check("locked axes stay", new[0] == many[0] and new[2] == many[2] and new[1] != 0, new)

# Which one is shown
bpy.ops.mesh.primitive_cube_add()
o = bpy.context.object
for frame, z in ((1, 0), (30, 1)):
    o.rotation_euler.z = z
    o.keyframe_insert('rotation_euler', frame=frame)
check("rotation only", [x.turns for x in core.gather_all(bpy.context)] == [True])
check("only location asked", core.gather_all(bpy.context, only='LOCATION') == [])
for frame in (1, 30):
    o.keyframe_insert('location', frame=frame)
check("still position, moving rotation", core.gather_all(bpy.context)[0].turns)
o.location.x = 4
o.keyframe_insert('location', frame=30)
check("moving position wins", not core.gather_all(bpy.context)[0].turns)
o.rotation_mode = 'AXIS_ANGLE'
check("axis angle is left alone", not core.gather_all(bpy.context)[0].turns)

if FAILED:
    raise SystemExit(1)
