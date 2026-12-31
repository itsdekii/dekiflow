# SPDX-License-Identifier: GPL-3.0-or-later
"""Ease library, thumbnails and user presets."""
import json
import os
import bpy
import bpy.utils.previews
import numpy as np
from . import core

LIB = {
    "Linear": (0.333, 0.333, 0.667, 0.667),
    "Ease": (0.25, 0.1, 0.25, 1.0),
    "Ease In": (0.42, 0.0, 1.0, 1.0),
    "Ease Out": (0.0, 0.0, 0.58, 1.0),
    "Ease In Out": (0.42, 0.0, 0.58, 1.0),
}
for _name, _in, _out, _io in (
    ("Sine", (0.12, 0, 0.39, 0), (0.61, 1, 0.88, 1), (0.37, 0, 0.63, 1)),
    ("Quad", (0.11, 0, 0.5, 0), (0.5, 1, 0.89, 1), (0.45, 0, 0.55, 1)),
    ("Cubic", (0.32, 0, 0.67, 0), (0.33, 1, 0.68, 1), (0.65, 0, 0.35, 1)),
    ("Quart", (0.5, 0, 0.75, 0), (0.25, 1, 0.5, 1), (0.76, 0, 0.24, 1)),
    ("Quint", (0.64, 0, 0.78, 0), (0.22, 1, 0.36, 1), (0.83, 0, 0.17, 1)),
    ("Expo", (0.7, 0, 0.84, 0), (0.16, 1, 0.3, 1), (0.87, 0, 0.13, 1)),
    ("Circ", (0.55, 0, 1, 0.45), (0, 0.55, 0.45, 1), (0.85, 0, 0.15, 1)),
    ("Back", (0.36, 0, 0.66, -0.56), (0.34, 1.56, 0.64, 1), (0.68, -0.6, 0.32, 1.6)),
):
    LIB[_name + " In"], LIB[_name + " Out"], LIB[_name + " In Out"] = _in, _out, _io
LIB["Snap"] = (0.05, 0.9, 0.1, 1.0)
LIB["Anticipate"] = (0.5, -0.45, 0.6, 1.0)
LIB["Float"] = (0.15, 0.7, 0.85, 0.3)
# Blender's own interpolation modes; a single Bezier cannot describe these.
NATIVE = {"Bounce": 'BOUNCE', "Elastic": 'ELASTIC'}

_pcoll = None
_items = []
_user = {}


def _store():
    try:
        d = bpy.utils.extension_path_user(__package__, path="", create=True)
    except Exception:                       # not installed as an extension
        d = bpy.utils.user_resource('CONFIG', path="dekiflow", create=True)
    return os.path.join(d, "presets.json")


def load_user():
    _user.clear()
    try:
        with open(_store(), encoding="utf-8") as fh:
            for k, v in json.load(fh).items():
                if len(v) == 4:
                    _user[str(k)] = tuple(float(x) for x in v)
    except (OSError, ValueError, TypeError, AttributeError):
        pass


def save_user(name, ease):
    if ease is None:
        _user.pop(name, None)
    else:
        _user[name] = tuple(ease)
    with open(_store(), "w", encoding="utf-8") as fh:
        json.dump(_user, fh, indent=1)
    rebuild()


def curve_points(name, n=96):
    if name in NATIVE:
        x = np.linspace(0, 1, n)
        if name == "Bounce":
            t = x
            y = np.select(
                [t < 1 / 2.75, t < 2 / 2.75, t < 2.5 / 2.75],
                [7.5625 * t ** 2, 7.5625 * (t - 1.5 / 2.75) ** 2 + 0.75,
                 7.5625 * (t - 2.25 / 2.75) ** 2 + 0.9375],
                7.5625 * (t - 2.625 / 2.75) ** 2 + 0.984375)
        else:
            y = 1 + 2 ** (-10 * x) * np.sin((x * 10 - 0.75) * 2 * np.pi / 3)
        return x, y
    return core.ease_xy(get(name), n)


def get(name):
    if name.startswith("user:"):
        return _user.get(name[5:], LIB["Linear"])
    return LIB.get(name, LIB["Linear"])


def _thumb(name, size=96):
    x, y = curve_points(name, 400)
    yy, xx = np.mgrid[0:size, 0:size]
    m = size * 0.2
    px, py = m + x * (size - 2 * m), m + y * (size - 2 * m)
    d = np.full((size, size), 1e9)
    for a, b in zip(px, py):
        d = np.minimum(d, (xx - a) ** 2 + (yy - b) ** 2)
    line = np.clip(3.2 - np.sqrt(d), 0, 1)
    img = np.zeros((size, size, 4), np.float32)
    img[..., :3] = (0.09, 0.1, 0.13)
    img[..., 3] = 1
    for v in (m, size - m):
        img[np.abs(yy - v) < 0.6, :3] = (0.22, 0.24, 0.3)
    c0, c1 = np.array((0.25, 0.65, 1.0)), np.array((1.0, 0.55, 0.25))
    tint = c0 + (c1 - c0) * (xx / size)[..., None]
    img[..., :3] = img[..., :3] * (1 - line[..., None]) + tint * line[..., None]
    return img


def rebuild():
    global _pcoll
    if _pcoll is None:
        _pcoll = bpy.utils.previews.new()
    _items.clear()
    names = list(LIB) + list(NATIVE) + ["user:" + k for k in _user]
    for i, n in enumerate(names):
        key = n + repr(get(n))
        if key not in _pcoll:
            p = _pcoll.new(key)
            p.image_size = (96, 96)
            p.image_pixels_float.foreach_set(_thumb(n).ravel())
        label = n[5:] + " (mine)" if n.startswith("user:") else n
        _items.append((n, label, "Ease: " + label, _pcoll[key].icon_id, i))


def items(_self, _context):
    if not _items:
        rebuild()
    return _items


def unregister():
    global _pcoll
    if _pcoll is not None:
        bpy.utils.previews.remove(_pcoll)
        _pcoll = None
    _items.clear()
