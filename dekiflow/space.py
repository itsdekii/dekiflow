# SPDX-License-Identifier: GPL-3.0-or-later
"""What the animated channels mean in the 3D world.

The curve maths only sees points with three or four numbers. `Place` reads them as a
location; `Turn` reads them as a rotation and follows the tip of the bone or object.
"""
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector


class Place:
    """Location channels."""
    step = 0.002                     # frames between samples when measuring a speed

    def __init__(self, matrix):
        m = np.array(matrix)
        self.m, self.t, self.pivot = m[:3, :3], m[:3, 3], None
        self.key = tuple(map(tuple, matrix))

    def world(self, c):
        return c @ self.m.T + self.t

    def gaps(self, c):
        """How far each point is from the next one."""
        return np.linalg.norm(np.diff(self.world(c), axis=0), axis=1)

    def between(self, a, b):
        return np.linalg.norm((b - a) @ self.m.T, axis=1)

    def flat(self, v):
        """Length of channel offsets on a straight line."""
        return np.linalg.norm(np.asarray(v, float) @ self.m.T, axis=-1)

    def rate(self, _c, off):
        return float(self.flat(off))

    def grips(self, c, off):
        return self.world(c + off)

    def unbend(self, move):
        """Channel offset that shows as the world offset `move`."""
        return Vector(np.linalg.pinv(self.m) @ np.array(move))


# ------------------------------------------------------------------ rotations

def _about(axis, a):
    c, s, n = np.cos(a), np.sin(a), len(a)
    r = np.zeros((n, 3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r[:, axis, axis] = 1
    r[:, i, i] = r[:, j, j] = c
    r[:, j, i], r[:, i, j] = s, -s
    return r


def rotations(c, mode):
    """Channel values (n, 3 or 4) -> rotation matrices (n, 3, 3)."""
    if mode == 'QUATERNION':
        w, x, y, z = (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)).T
        return np.array(((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
                         (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
                         (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
                        ).transpose(2, 0, 1)
    a, b, d = (_about('XYZ'.index(k), c[:, 'XYZ'.index(k)]) for k in mode)
    return d @ b @ a


class Turn:
    """Rotation channels, shown as the arc that the tip draws around the pivot."""
    step = 0.01

    def __init__(self, matrix, pivot, mode, tip, delta):
        m = np.array(matrix)
        self.mode, self.m, self.tip = mode, m[:3, :3], np.array(tip, float)
        self.pivot = np.array(pivot, float)
        self.parent = Matrix(matrix).to_quaternion()     # rotation of the parent space
        self.delta = delta                               # delta rotation (quaternion) or None
        self.key = (tuple(map(tuple, matrix)), tuple(self.pivot), mode, tuple(self.tip),
                    tuple(delta) if delta else None)

    def rot(self, c):
        c = np.atleast_2d(np.asarray(c, float))
        r = rotations(c, self.mode)
        return np.array(self.delta.to_matrix()) @ r if self.delta else r

    def world(self, c):
        return self.rot(c) @ self.tip @ self.m.T + self.pivot

    @staticmethod
    def _angle(a, b):
        chord = np.linalg.norm(b - a, axis=(1, 2)) / (2 * 2 ** 0.5)
        return 2 * np.arcsin(np.minimum(chord, 1.0))

    def gaps(self, c):
        r = self.rot(c)
        return self._angle(r[:-1], r[1:])

    def between(self, a, b):
        return self._angle(self.rot(a), self.rot(b))

    def flat(self, v):
        return np.linalg.norm(np.asarray(v, float), axis=-1)

    def _slopes(self, c):
        """Change of the rotation matrix per channel: (point, channel, 3, 3)."""
        c, h = np.atleast_2d(np.asarray(c, float)), 1e-4
        return np.stack([(self.rot(c + e) - self.rot(c - e)) / (2 * h)
                         for e in np.eye(c.shape[1]) * h], 1)

    def spin(self, c):
        """Channel offset -> rotation vector, as matrices (point, 3, channel)."""
        w = self._slopes(c) @ self.rot(c).transpose(0, 2, 1)[:, None]
        return np.stack((w[..., 2, 1], w[..., 0, 2], w[..., 1, 0]), 1)

    def rate(self, c, off):
        return float(np.linalg.norm(self.spin(c)[0] @ np.array(off)))

    def turned(self, c, offs, swing, locks=()):
        """Rotate a key and its handle offsets by a world-space quaternion."""
        s = self.parent.inverted() @ swing @ self.parent
        before = s.to_matrix()
        if self.delta:
            s = self.delta.inverted() @ s @ self.delta
        if self.mode == 'QUATERNION':
            new, offs = s @ Quaternion(c), [s @ Quaternion(o) for o in offs]
            return np.array(new, float), [np.array(o, float) for o in offs]
        old = Euler(c, self.mode)
        new = np.array((s.to_matrix() @ old.to_matrix()).to_euler(self.mode, old), float)
        for i, lock in enumerate(locks):
            if lock:
                new[i] = c[i]
        carry = np.linalg.pinv(self.spin(new)[0], 0.05) @ np.array(before) @ self.spin(c)[0]
        offs = [carry @ np.array(o) for o in offs]
        for o in offs:
            o[[i for i, lock in enumerate(locks) if lock]] = 0
        return new, offs

    def axis(self, c, i):
        """World direction of the owner's own X, Y or Z."""
        v = self.m @ self.rot(c)[0][:, i]
        return Vector(v / max(np.linalg.norm(v), 1e-12))


def best_tip(turns, size, held=None, prefer=1):
    """Pick the own axis whose tip shows the rotation well. -> offset from the pivot"""
    arcs = np.linalg.norm(np.diff(turns, axis=0), axis=1).sum(0)     # per own axis
    for i in (held, prefer):
        if i is not None and arcs[i] >= 0.35 * arcs.max():
            break
    else:
        i = int(arcs.argmax())
    return i, tuple(size if k == i else 0.0 for k in range(3))
