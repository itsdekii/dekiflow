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
from mathutils import Vector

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
if FAILED:
    raise SystemExit(1)
