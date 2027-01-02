# SPDX-License-Identifier: GPL-3.0-or-later
import json
import math
import bpy
import numpy as np
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, StringProperty)
from bpy.types import Operator
from mathutils import Matrix, Quaternion, Vector
from . import core, easing, ghosts
from .state import S, redraw

FACE_PROP = "dekiflow_face"


def selected_segments(target):
    fr, sel = list(target.frames()), set(target.selected())
    return [(float(a), float(b)) for a, b in zip(fr, fr[1:]) if a in sel and b in sel]


def segments(context, from_menu):
    """[(target, [(f0, f1)])] the timing tools should act on."""
    ts = [t for t in core.gather(context) if t.editable()]
    if from_menu and S.menu_seg:
        tid, a, b = S.menu_seg
        for t in ts:
            if t.id == tid:
                sel = selected_segments(t)
                inside = any(abs(a - x) < 1e-2 and abs(b - y) < 1e-2 for x, y in sel)
                if not inside:
                    return [(t, [(a, b)])]
    out = [(t, selected_segments(t)) for t in ts]
    return [(t, s) for t, s in out if s]


def delete_keys(targets):
    n = 0
    for t in targets:
        if not t.editable():
            continue
        sel = t.selected()
        if not sel or len(sel) >= len(t.frames()):
            sel = sel[1:]                    # keep one key so the path does not vanish
        for f in sel:
            for fc in t.curves():
                k = core.kp_at(fc, f)
                if k:
                    fc.keyframe_points.remove(k)
        n += len(sel)
        t.update()
    return n


def after_edit(context):
    """Bring everything that depends on the path back in line."""
    S.path_cache.clear()
    cfg = context.scene.dekiflow
    for t in core.gather(context):
        o = t.obj
        if not t.bone and not t.turns and FACE_PROP in o:
            data = json.loads(o[FACE_PROP])
            if data.get("live"):
                apply_facing(context, o, data["opts"])
    if S.ghosts or S.traces:
        if cfg.auto_refresh:
            ghosts.bake(context, cfg)
    redraw()


class _Tool:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'POSE'} and bool(core.gather(context))

    def fail(self, msg):
        self.report({'WARNING'}, msg)
        return {'CANCELLED'}


# ------------------------------------------------------------------- timing

class DEKIFLOW_OT_ease(_Tool, Operator):
    bl_idname = "dekiflow.ease"
    bl_label = "Apply Ease"
    bl_description = "Apply this timing to the stretches between selected keys"
    ease: FloatVectorProperty(name="Curve", size=4, default=(0.42, 0, 0.58, 1), min=-2, max=3)
    native: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    precise: BoolProperty(
        name="Extra Keys for Precision", default=False, options={'SKIP_SAVE'},
        description="Follow the ease closely on curved paths by adding two keys per stretch. "
                    "The shape of the path never changes")
    from_menu: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        work = segments(context, self.from_menu)
        if context.area and context.area.type == 'GRAPH_EDITOR' and not self.from_menu:
            return self.run_graph(context)
        if not work:
            return self.fail("Select two or more neighbouring keys on the path")
        n = 0
        for t, segs in work:
            sel = t.selected()
            for a, b in segs:
                if self.native:
                    core.native_ease(t, a, b, self.native)
                else:
                    core.ease_segment(t, a, b, tuple(self.ease),
                                      'KEYS' if self.precise else 'SHAPE')
                n += 1
            t.select(sel)
        after_edit(context)
        self.report({'INFO'}, f"Eased {n} stretch{'es' * (n != 1)}")
        return {'FINISHED'}

    def run_graph(self, context):
        """In the Graph Editor: ease every selected pair on any visible curve."""
        n = 0
        for fc in context.selected_editable_fcurves or []:
            ks = fc.keyframe_points
            for a, b in zip(ks[:-1], ks[1:]):
                if not (a.select_control_point and b.select_control_point):
                    continue
                n += 1
                if self.native:
                    a.interpolation, a.easing = self.native, 'AUTO'
                    continue
                e, T, D = self.ease, b.co.x - a.co.x, b.co.y - a.co.y
                a.interpolation = 'BEZIER'
                for k in (a, b):
                    core.freeze(k)
                    k.handle_left_type = k.handle_right_type = 'FREE'
                a.handle_right = (a.co.x + e[0] * T, a.co.y + e[1] * D)
                b.handle_left = (a.co.x + e[2] * T, a.co.y + e[3] * D)
            fc.update()
        if not n:
            return self.fail("Select two or more neighbouring keys on a curve")
        S.path_cache.clear()
        self.report({'INFO'}, f"Eased {n} stretch{'es' * (n != 1)}")
        return {'FINISHED'}


class DEKIFLOW_OT_ease_library(_Tool, Operator):
    bl_idname = "dekiflow.ease_library"
    bl_label = "Apply"
    bl_description = "Apply the ease shown above to the stretches between selected keys"
    from_menu: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        cfg = context.scene.dekiflow
        name = cfg.ease
        kw = {'native': easing.NATIVE[name]} if name in easing.NATIVE else \
            {'ease': easing.get(name)}
        return bpy.ops.dekiflow.ease('EXEC_DEFAULT', precise=cfg.precise,
                                    from_menu=self.from_menu, **kw)


class DEKIFLOW_OT_save_preset(Operator):
    bl_idname = "dekiflow.save_preset"
    bl_label = "Save Ease Preset"
    bl_description = "Save the curve in the Ease Pad to your presets"
    name: StringProperty(name="Name", default="My Ease")

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        name = self.name.strip()
        if not name:
            return {'CANCELLED'}
        try:
            easing.save_user(name, S.pad_ease)
        except OSError as ex:
            self.report({'ERROR'}, f"Could not save: {ex}")
            return {'CANCELLED'}
        context.scene.dekiflow.ease = "user:" + name
        return {'FINISHED'}


class DEKIFLOW_OT_delete_preset(Operator):
    bl_idname = "dekiflow.delete_preset"
    bl_label = "Delete Ease Preset"
    bl_description = "Remove the shown preset from your library"

    @classmethod
    def poll(cls, context):
        return context.scene.dekiflow.ease.startswith("user:")

    def execute(self, context):
        cfg = context.scene.dekiflow
        name = cfg.ease[5:]
        cfg.ease = "Linear"
        easing.save_user(name, None)
        return {'FINISHED'}


class DEKIFLOW_OT_reset(_Tool, Operator):
    bl_idname = "dekiflow.reset"
    bl_label = "Reset to Automatic"
    bl_description = "Give these stretches Blender's automatic handles again"
    from_menu: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        work = segments(context, self.from_menu)
        if not work:
            return self.fail("Select two or more neighbouring keys on the path")
        for t, segs in work:
            for a, b in segs:
                core.reset_segment(t, a, b)
        after_edit(context)
        return {'FINISHED'}


class DEKIFLOW_OT_even_speed(_Tool, Operator):
    bl_idname = "dekiflow.even_speed"
    bl_label = "Even Speed"
    bl_description = ("Retime the selected keys so the object covers the path at one steady speed. "
                      "The path keeps its shape")
    whole: BoolProperty(name="Whole Frames", default=False,
                        description="Snap the new key times to whole frames")
    others: BoolProperty(name="Move Other Channels", default=True,
                         description="Move rotation, scale and other keys on the same frames too")

    def execute(self, context):
        msg = None
        for t in core.gather(context):
            sel = t.selected()
            if len(sel) < 2 or not t.editable():
                continue
            r = core.even_speed(t, sel, self.whole, self.others)
            if r:
                msg = f"Speed variation {r[0] * 100:.0f}% > {r[1] * 100:.0f}%"
        if msg is None:
            return self.fail("Select two or more keys on the path (A selects all)")
        after_edit(context)
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class DEKIFLOW_OT_soft_stop(_Tool, Operator):
    bl_idname = "dekiflow.soft_stop"
    bl_label = "Soft Stop"
    bl_description = "Slow down at each selected key and start again gently"
    amount: FloatProperty(name="Amount", default=1.0, min=0.0, max=1.0, subtype='FACTOR',
                          description="1 comes to a full stop")

    def execute(self, context):
        n = 0
        for t in core.gather(context):
            if not t.editable():
                continue
            sel = t.selected()
            _f, _p, v = core.sample(t, *t.frames()[[0, -1]], 4)
            for f in sel:
                if len(t.frames()) < 2:
                    break
                core.set_speed(t, f, float(v.mean()) * (1 - self.amount))
                n += 1
        if not n:
            return self.fail("Select keys on the path first")
        after_edit(context)
        return {'FINISHED'}


class DEKIFLOW_OT_gravity(_Tool, Operator):
    bl_idname = "dekiflow.gravity"
    bl_label = "Gravity Arc"
    bl_description = ("Turn the stretches between selected keys into real ballistic arcs: "
                      "jumps, throws and bounces with correct hang time")
    strength: FloatProperty(name="Gravity", default=1.0, min=0.0, soft_max=3.0,
                            description="1 uses the gravity of the scene")
    from_menu: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        sc = context.scene
        g = Vector(sc.gravity) * self.strength / sc.unit_settings.scale_length
        g /= (sc.render.fps / sc.render.fps_base) ** 2
        work = segments(context, self.from_menu)
        if not work:
            return self.fail("Select two or more neighbouring keys on the path")
        work = [(t, segs) for t, segs in work if not t.turns]
        if not work:
            return self.fail("Gravity Arc works on position, not on rotation")
        for t, segs in work:
            for a, b in segs:
                core.gravity_arc(t, a, b, g)
        after_edit(context)
        return {'FINISHED'}


# --------------------------------------------------------- face travel direction

ROT = {'QUATERNION': ("rotation_quaternion", 4)}
AX = {'+X': Vector((1, 0, 0)), '-X': Vector((-1, 0, 0)), '+Y': Vector((0, 1, 0)),
      '-Y': Vector((0, -1, 0)), '+Z': Vector((0, 0, 1)), '-Z': Vector((0, 0, -1))}


def _rot_curves(o):
    return [fc for fc in core.bag(o) or () if fc.data_path in
            {"rotation_euler", "rotation_quaternion"}]


def store_rotation(o):
    keys = []
    for fc in _rot_curves(o):
        keys.append((fc.data_path, fc.array_index, [
            (*k.co, *k.handle_left, *k.handle_right, k.handle_left_type, k.handle_right_type,
             k.interpolation) for k in fc.keyframe_points]))
    return {"mode": o.rotation_mode, "euler": list(o.rotation_euler),
            "quat": list(o.rotation_quaternion), "keys": keys}


def restore_rotation(o, d):
    coll = core.bag(o)
    for fc in _rot_curves(o):
        coll.remove(fc)
    for path, idx, keys in d["keys"]:
        fc = coll.new(path, index=idx)
        fc.keyframe_points.add(len(keys))
        for k, r in zip(fc.keyframe_points, keys):
            k.handle_left_type, k.handle_right_type, k.interpolation = r[6:9]
            k.co, k.handle_left, k.handle_right = r[0:2], r[2:4], r[4:6]
        fc.update()
    o.rotation_mode = d["mode"]
    o.rotation_euler, o.rotation_quaternion = d["euler"], d["quat"]


def apply_facing(context, o, opts):
    """Write rotation keys that point the object where it is going."""
    t = core.Target(o.name)
    fr = t.frames()
    if len(fr) < 2:
        return False
    f0, f1, step = float(fr[0]), float(fr[-1]), opts["step"]
    front = AX[opts["front"]]
    upv = Vector((0, 0, 1)) if opts["front"][1] != 'Z' else Vector((0, 1, 0))
    local = Matrix((upv.cross(front), front, upv)).transposed()   # right, front, up
    M3 = t.matrix().to_3x3()
    Pinv = M3.to_quaternion().inverted()
    frames = list(np.arange(f0, f1, step)) + [f1]
    last_dir, rows = None, []

    def velocity(f, h=0.25):
        a, b = max(f - h, f0), min(f + h, f1)
        return M3 @ (t.values(b) - t.values(a)) / max(b - a, 1e-6)
    # A pause has no direction: borrow the first real one, then hold the last.
    for f in frames:
        d = velocity(f)
        if d.length > 1e-5:
            last_dir = d.normalized()
            break
    if last_dir is None:
        return False
    if opts["level"]:
        last_dir.z = 0
        last_dir = last_dir.normalized() if last_dir.length > 1e-4 else Vector((0, 1, 0))
    fps = context.scene.render.fps / context.scene.render.fps_base
    for f in frames:
        d = velocity(f)
        if opts["level"]:
            d.z = 0
        if d.length > 1e-5:
            last_dir = d.normalized()
        right = last_dir.cross(Vector((0, 0, 1)))
        right = right.normalized() if right.length > 1e-3 else Vector((1, 0, 0))
        up = right.cross(last_dir)
        q = (Matrix((right, last_dir, up)).transposed() @ local.transposed()).to_quaternion()
        if opts["bank"]:
            va, vb = velocity(max(f - 1.5, f0)), velocity(min(f + 1.5, f1))
            acc = (vb - va) / 3 * fps * fps
            lean = math.atan(acc.dot(right) / 9.81) * opts["bank"]
            q = Quaternion(last_dir, lean) @ q
        rows.append((f, Pinv @ q))
    coll = core.bag(o)
    for fc in _rot_curves(o):
        coll.remove(fc)
    path, n = ROT.get(o.rotation_mode, ("rotation_euler", 3))
    vals, prev = [], None
    for f, q in rows:
        if n == 4:
            if prev is not None:
                q.make_compatible(prev)
            prev = q
            vals.append(list(q))
        else:
            e = q.to_euler(o.rotation_mode, prev) if prev else q.to_euler(o.rotation_mode)
            prev = e
            vals.append(list(e))
    for i in range(n):
        fc = coll.new(path, index=i)
        kps = fc.keyframe_points
        kps.add(len(rows))
        for k, (f, _q), v in zip(kps, rows, vals):
            k.co = (f, v[i])
            k.interpolation = 'BEZIER'
            k.handle_left_type = k.handle_right_type = 'AUTO_CLAMPED'
        fc.update()
    t.update()
    return True


class DEKIFLOW_OT_face(_Tool, Operator):
    bl_idname = "dekiflow.face"
    bl_label = "Face Travel Direction"
    bl_description = ("Turn objects to face where they move, and keep them aligned while you edit "
                      "the path. Click again to restore the original rotation")
    front: EnumProperty(name="Front", default='-Y', items=[(k, k, "") for k in AX])
    level: BoolProperty(name="Stay Level", default=False,
                        description="Only turn left and right (cars, walking characters)")
    bank: FloatProperty(name="Bank Into Turns", default=0.0, min=0.0, soft_max=1.0, max=3.0,
                        description="Lean into curves like a plane or a motorbike. "
                                    "1 is physically balanced")
    step: IntProperty(name="Key Every", default=2, min=1, max=50)
    live: BoolProperty(name="Follow Path Edits", default=True,
                       description="Realign automatically whenever the path is edited")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(core.gather_all(context, only='LOCATION'))

    def execute(self, context):
        objs = [t.obj for t in core.gather_all(context, only='LOCATION') if t.editable()]
        on = [o for o in objs if FACE_PROP in o]
        if on:
            for o in on:
                restore_rotation(o, json.loads(o[FACE_PROP])["saved"])
                del o[FACE_PROP]
                core.Target(o.name).update()
            S.path_cache.clear()
            redraw()
            self.report({'INFO'}, "Original rotation restored")
            return {'FINISHED'}
        opts = {"front": self.front, "level": self.level, "bank": self.bank, "step": self.step}
        n = 0
        for o in objs:
            if o.rotation_mode == 'AXIS_ANGLE':
                self.report({'WARNING'}, f"{o.name}: Axis Angle rotation is not supported")
                continue
            saved = store_rotation(o)
            if apply_facing(context, o, opts):
                o[FACE_PROP] = json.dumps({"saved": saved, "opts": opts, "live": self.live})
                n += 1
        redraw()
        return {'FINISHED'} if n else self.fail("Nothing to align: the object does not move")


class DEKIFLOW_OT_refresh(Operator):
    bl_idname = "dekiflow.refresh"
    bl_label = "Update Rig Ghosts"
    bl_description = ("Step through the frame range to refresh ghosts of rigs and constrained "
                      "objects, and traced bones. Unkeyed pose changes are reset, as with any "
                      "frame change")

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'POSE'}

    def execute(self, context):
        S.mesh_cache.clear()
        ghosts.bake(context, context.scene.dekiflow)
        return {'FINISHED'}


class DEKIFLOW_OT_select_all(_Tool, Operator):
    bl_idname = "dekiflow.select_all"
    bl_label = "Select All Keys"
    bl_description = "Select every key on the visible paths"

    def execute(self, context):
        for t in core.gather(context):
            t.select(t.frames())
        S.path_cache.clear()
        redraw()
        return {'FINISHED'}


classes = (DEKIFLOW_OT_ease, DEKIFLOW_OT_ease_library, DEKIFLOW_OT_save_preset,
           DEKIFLOW_OT_delete_preset, DEKIFLOW_OT_reset, DEKIFLOW_OT_even_speed,
           DEKIFLOW_OT_soft_stop, DEKIFLOW_OT_gravity, DEKIFLOW_OT_face, DEKIFLOW_OT_refresh,
           DEKIFLOW_OT_select_all)
