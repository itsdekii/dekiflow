# SPDX-License-Identifier: GPL-3.0-or-later
"""The modal path editor."""
import math
import time
import bpy
import numpy as np
from bpy_extras import view3d_utils as vu
from mathutils import Matrix, Quaternion, Vector
from mathutils.geometry import intersect_line_line
from . import core, draw, ops, tour
from .state import S, redraw

IDLE = ("Drag keys, handles, dots or the speed labels  |  Ctrl+Click path: add key  |  "
        "Right-click path: timing  |  E: ease pad  |  Q: position / rotation  |  Esc: finish")
IDLE_TURN = IDLE.replace("handles, ", "")
HINTS = {
    'LABEL': "Drag up/down: speed  |  Shift: fine  |  Alt+Drag: outgoing side only  |  "
             "Ctrl+Click: stop here  |  Double-click: type it",
    'KEY': "Drag: move  |  Wheel: shift in time (Shift: 5)  |  G / R / S  |  "
           "Shift+Click: add to selection  |  Double-click: go to frame  |  X: delete",
    'TURN': "Drag: rotate (X / Y / Z: own axis)  |  R: spin  |  Wheel: shift in time  |  "
            "Shift+Click: add to selection  |  Double-click: go to frame",
    'HANDLE': "Drag: bend the path and set its speed  |  Alt+Drag: this side only",
    'DOT': "Drag along the path: retime this frame, same shape  |  Ctrl+Click: add key  |  "
           "Double-click: go to frame",
    'SEG': "Ctrl+Click: add key  |  Right-click: timing",
    'AXIS': "Drag: move along this axis",
    'GRAPH': "Drag: scrub",
    'PAD': "Drag: shape the ease of the selected keys",
    'CHIP': "Click: apply to the selected keys",
}
NUM = {'ZERO': '0', 'ONE': '1', 'TWO': '2', 'THREE': '3', 'FOUR': '4', 'FIVE': '5', 'SIX': '6',
       'SEVEN': '7', 'EIGHT': '8', 'NINE': '9', 'PERIOD': '.', 'MINUS': '-', 'COMMA': '.',
       'NUMPAD_PERIOD': '.', 'NUMPAD_MINUS': '-',
       **{f'NUMPAD_{i}': str(i) for i in range(10)}}


class View:
    """The 3D viewport under the mouse."""

    def __init__(self, area, region, rv3d, x, y):
        self.area, self.region, self.rv3d = area, region, rv3d
        self.x, self.y = x, y

    @property
    def m(self):
        return np.array((self.x, self.y), float)

    def ray(self, co):
        return (vu.region_2d_to_origin_3d(self.region, self.rv3d, co),
                vu.region_2d_to_vector_3d(self.region, self.rv3d, co))

    def at_depth(self, co, depth):
        return vu.region_2d_to_location_3d(self.region, self.rv3d, co, depth)


def view_at(context, event):
    x, y = event.mouse_x, event.mouse_y
    for area in context.window.screen.areas:
        if area.type != 'VIEW_3D' or not (area.x <= x < area.x + area.width
                                          and area.y <= y < area.y + area.height):
            continue
        for r in area.regions:
            if r.type != 'WINDOW' and r.width > 1 and r.height > 1 and \
                    r.x <= x < r.x + r.width and r.y <= y < r.y + r.height:
                if r.type in {'HEADER', 'TOOL_HEADER', 'ASSET_SHELF', 'ASSET_SHELF_HEADER'} \
                        or not _transparent_gap(r, y):
                    return None
        sp = area.spaces.active
        wins = [r for r in area.regions if r.type == 'WINDOW']
        rvs = list(sp.region_quadviews) or [sp.region_3d]
        for r, rv in zip(wins, rvs):
            if r.x <= x < r.x + r.width and r.y <= y < r.y + r.height:
                return View(area, r, rv, x - r.x, y - r.y)
    return None


def _transparent_gap(r, y):
    """The toolbar is as tall as the viewport; only its upper part holds buttons."""
    if r.type != 'TOOLS':
        return False
    return y < r.y + r.height * 0.15


def on_gizmo(context, v):
    """Blender's own navigation widgets in the top right corner."""
    sp, u = v.area.spaces.active, draw.scale()
    if not (sp.show_gizmo and sp.show_gizmo_navigate):
        return False
    right = v.region.width - draw.panel_overlap(v.region)
    top = v.region.height
    for r in v.area.regions:
        if r.type in {'HEADER', 'TOOL_HEADER'} and r.y > v.region.y + v.region.height / 2 \
                and r.y < v.region.y + v.region.height:
            top = min(top, r.y - v.region.y)
    dx, dy = right - v.x, top - v.y
    return (0 < dx < 105 * u and 0 < dy < 105 * u) or (0 < dx < 45 * u and 0 < dy < 260 * u)


def inside(r, x, y, pad=0):
    return r[0] - pad <= x <= r[2] + pad and r[1] - pad <= y <= r[3] + pad


def idle(context):
    ts = core.gather(context)
    return IDLE_TURN if ts and ts[0].turns else IDLE


def near(pts, m, radius, away=None):
    """Index of the closest point. `away` breaks ties where a path runs over itself."""
    if not len(pts):
        return None
    d = np.hypot(*(np.asarray(pts) - m).T)
    d[~np.isfinite(d)] = 1e9
    i = int(np.argmin(d))
    if away is not None and d[i] <= radius:
        i = int(np.argmin(np.where(d <= d[i] + 3 * draw.scale(), away, np.inf)))
    return i if d[i] <= radius else None


class DEKIFLOW_OT_edit(bpy.types.Operator):
    bl_idname = "dekiflow.edit"
    bl_label = "Edit Path"
    bl_description = "Edit motion and timing by dragging the path in the viewport"

    @classmethod
    def poll(cls, context):
        return S.editing or bool(core.gather(context))

    # ------------------------------------------------------------ lifecycle

    def invoke(self, context, event):
        if S.editing:
            S.editing = False
            redraw()
            return {'FINISHED'}
        context.scene.dekiflow.enabled = True
        bpy.ops.ed.undo_push(message="Dekiflow: Edit Path")   # the first undo returns here
        S.editing, S.hint, S.message = True, idle(context), ""
        S.hover = S.box = S.typing = S.axis = None
        S.dragging = False
        S.auto.clear()
        self.drag = None
        self.press = None
        self.last_click = (0.0, 0, 0)
        self.wheel_dirty = False
        self.alt = False
        self.view = None
        self.mode = context.mode
        context.window_manager.modal_handler_add(self)
        redraw()
        return {'RUNNING_MODAL'}

    def finish(self, context):
        if self.drag:
            self.cancel_drag(context)
        self.flush_wheel(context)
        S.editing = S.dragging = False
        S.grip = None
        S.auto.clear()
        S.hover = S.box = S.typing = S.axis = S.mouse = None
        redraw()
        return {'FINISHED'}

    def cancel(self, context):
        S.editing = S.dragging = False
        S.grip = None
        S.auto.clear()

    def modal(self, context, event):
        try:
            return self.handle(context, event)
        except (ReferenceError, KeyError, AttributeError) as ex:
            # The edited data vanished underneath us (undo, delete, file change).
            import traceback
            traceback.print_exc()
            self.drag = None
            S.dragging, S.grip = False, None
            self.report({'WARNING'}, f"Dekiflow stopped: {ex}")
            return self.finish(context)

    def handle(self, context, event):
        if not S.editing:
            return self.finish(context) | {'PASS_THROUGH'}
        if event.type in {'TIMER', 'TIMER_REPORT', 'NONE', 'WINDOW_DEACTIVATE',
                          'INBETWEEN_MOUSEMOVE'}:
            return {'PASS_THROUGH'}
        if event.type in {'LEFT_ALT', 'RIGHT_ALT'}:
            self.alt = event.value == 'PRESS'
        if event.type not in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'LEFT_SHIFT', 'RIGHT_SHIFT'}:
            self.flush_wheel(context)
        if self.drag:
            return self.on_drag(context, event)
        if S.typing:
            return self.on_type(context, event)
        v = view_at(context, event)
        if v is None or context.mode not in {'OBJECT', 'POSE'} or \
                (not self.press and tour.over(v.region, v.x, v.y)):
            if S.hover:
                S.hover = None
                redraw()
            return {'PASS_THROUGH'}
        if not self.press and draw.hidden(context, context.scene.dekiflow):
            # Nothing on screen to grab, and a stray click should not drop the selection.
            return {'RUNNING_MODAL'} if event.type == 'LEFTMOUSE' and not on_gizmo(context, v) \
                else {'PASS_THROUGH'}
        self.view = v
        S.mouse = (v.region.as_pointer(), v.x, v.y)
        if self.press:
            return self.on_press_move(context, event, v)
        if event.type == 'MOUSEMOVE':
            hit = self.pick(context, v)
            if hit != S.hover:
                S.hover, S.message = hit, ""
                turn = hit and hit[0] == 'KEY' and self.lays[hit[1]].target.turns
                S.hint = HINTS['TURN' if turn else hit[0]] if hit else idle(context)
                redraw()
            return {'PASS_THROUGH'}
        if event.value not in {'PRESS', 'DOUBLE_CLICK'}:
            return {'PASS_THROUGH'}
        if on_gizmo(context, v):
            return {'PASS_THROUGH'}
        if event.type == 'LEFTMOUSE':
            return self.on_click(context, event, v)
        if event.type == 'MIDDLEMOUSE' and self.alt_click(context, event):
            hit = self.pick(context, v)
            if hit and hit[0] in {'HANDLE', 'LABEL'}:
                return self.on_click(context, event, v)
            self.alt = False             # orbiting may swallow the key release
            return {'PASS_THROUGH'}
        if event.type == 'RIGHTMOUSE':
            hit = self.pick(context, v)
            seg = self.hit_segment(hit)
            if seg:
                S.menu_seg = seg
                bpy.ops.wm.call_menu_pie(name="DEKIFLOW_MT_timing_pie")
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            return self.on_wheel(context, event, v)
        return self.on_key(context, event, v)

    def alt_click(self, context, event):
        """With Emulate 3 Button Mouse, Blender reports Alt+Click as the middle button."""
        inp = context.preferences.inputs
        return inp.use_mouse_emulate_3_button and (self.alt or event.alt) and \
            getattr(inp, "mouse_emulate_3_button_modifier", 'ALT') == 'ALT'

    # -------------------------------------------------------------- picking

    def layouts(self, context, v):
        cfg = context.scene.dekiflow
        self.lays = draw.build(context, v.region, v.rv3d, cfg)
        return self.lays

    def pick(self, context, v):
        cfg, u, m = context.scene.dekiflow, draw.scale(), v.m
        lays = self.layouts(context, v)
        if S.pad_open and inside(draw.pad_rect(v.region), *m):
            (x0, y0, x1, y1), chips = draw.pad_parts(v.region)
            e = S.pad_ease
            pts = [(x0 + e[i] * (x1 - x0), y0 + e[i + 1] * (y1 - y0)) for i in (0, 2)]
            i = near(pts, m, 14 * u)
            if i is not None:
                return ('PAD', 0, i)
            for name, r in chips:
                if inside(r, *m):
                    return ('CHIP', 0, name)
            return ('PAD', 0, -1)
        if cfg.show_graph and lays and v.region.width > 500 * u and \
                inside(draw.graph_rect(v.region), *m):
            return ('GRAPH', 0)
        ak = draw.active_key(lays)
        if ak:
            _o, tips = draw.axis_arrows(v.region, v.rv3d, lays[ak[0]].data.key_p[ak[1]])
            i = near([t[1] for t in tips], m, 11 * u)
            if i is not None:
                return ('AXIS', ak[0], tips[i][0], ak[1])
        for ti, lay in enumerate(lays):
            for i, r, _s in lay.labels:
                if inside(r, *m, 1):
                    return ('LABEL', ti, i)
        for kind, rad in (('KEY', 11), ('HANDLE', 9), ('DOT', 7)):
            for ti, lay in enumerate(lays):
                pts = {'KEY': lay.keys, 'HANDLE': lay.grips,
                       'DOT': lay.dots if cfg.show_dots else ()}[kind]
                # Turning back and forth draws the same arc twice: take the pass that is playing.
                i = near(pts, m, rad * u, np.abs(lay.data.dot_f - context.scene.frame_current)
                         if kind == 'DOT' and lay.target.turns and len(pts) else None)
                if i is None:
                    continue
                if kind == 'HANDLE':
                    # A frame dot clearly closer to the cursor beats the handle.
                    if cfg.show_dots:
                        j = near(lay.dots, m, 7 * u)
                        if j is not None and np.hypot(*(lay.dots[j] - m)) + 2 * u < \
                                np.hypot(*(pts[i] - m)) and self.span(lay, lay.data.dot_f[j]):
                            continue
                    return ('HANDLE', ti, *lay.handles[i][:2])
                if kind == 'DOT' and self.span(lay, lay.data.dot_f[i]) is None:
                    continue
                return (kind, ti, i)
        for ti, lay in enumerate(lays):
            f = self.frame_under(lay, m, 9 * u, now=context.scene.frame_current
                                 if lay.target.turns else None)
            sp = f is not None and self.span(lay, f)
            if sp:
                return ('SEG', ti, *sp)
        return None

    @staticmethod
    def frame_under(lay, m, radius, lo=None, hi=None, now=None):
        """Frame of the closest point on the drawn path (between samples too)."""
        p, fr = lay.path, lay.data.frames
        a, b = p[:-1], p[1:]
        d = b - a
        t = np.clip(((m - a) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
        q = np.hypot(*(a + d * t[:, None] - m).T)
        q[~np.isfinite(q)] = 1e9
        if lo is not None:
            q[(fr[1:] <= lo) | (fr[:-1] >= hi)] = 1e9
        i = int(np.argmin(q))
        if now is not None and q[i] <= radius:
            i = int(np.argmin(np.where(q <= q[i] + 3 * draw.scale(), np.abs(fr[1:] - now), np.inf)))
        return float(fr[i] + (fr[i + 1] - fr[i]) * t[i]) if q[i] <= radius else None

    @staticmethod
    def span(lay, f):
        fr = lay.target.frames()
        i = int(np.searchsorted(fr, f, side='right'))
        if 0 < i < len(fr) and fr[i - 1] < f < fr[i] or (0 < i < len(fr) and f == fr[i - 1]):
            return float(fr[i - 1]), float(fr[i])
        return None

    def hit_segment(self, hit):
        if hit and hit[0] == 'SEG':
            return (self.lays[hit[1]].target.id, hit[2], hit[3])
        if hit and hit[0] == 'DOT':
            lay = self.lays[hit[1]]
            sp = self.span(lay, lay.data.dot_f[hit[2]])
            return (lay.target.id, *sp) if sp else None
        return None

    # --------------------------------------------------------------- clicks

    def on_click(self, context, event, v):
        hit = self.pick(context, v)
        S.hover, S.message = hit, ""
        # Also time it ourselves: consuming the first press can hide the double click.
        now, last = time.monotonic(), self.last_click
        dbl = event.value == 'DOUBLE_CLICK' or (
            now - last[0] < context.preferences.inputs.mouse_double_click_time / 1000
            and math.hypot(v.x - last[1], v.y - last[2]) < 5 * draw.scale())
        self.last_click = (0.0 if dbl else now, v.x, v.y)
        kind = hit[0] if hit else None
        if kind in {'LABEL', 'KEY', 'HANDLE', 'DOT', 'SEG', 'AXIS'}:
            lay = self.lays[hit[1]]
            t = lay.target
            if not t.editable():
                S.message = f"{t.label}: these channels are locked or the action is read-only"
                redraw()
                return {'RUNNING_MODAL'}
        if kind is None:
            if dbl:
                return {'RUNNING_MODAL'}
            self.press = (v.x, v.y, event.shift)
            return {'RUNNING_MODAL'}
        if kind == 'KEY':
            f = lay.data.keys[hit[2]]
            if dbl:
                context.scene.frame_set(int(round(f)))
                return {'RUNNING_MODAL'}
            if event.shift:
                sel = set(t.selected())
                t.select(sel - {f} if f in sel else sel | {f})
                S.path_cache.clear()
                redraw()
                return {'RUNNING_MODAL'}
            if f not in lay.data.sel:
                self.clear_selection()
                t.select([f])
                S.path_cache.clear()
            self.begin(context, v, 'MOVE', depth=lay.data.key_p[hit[2]], click=(hit[1], f))
        elif kind == 'AXIS':
            self.begin(context, v, 'MOVE', depth=lay.data.key_p[hit[3]], axis=hit[2])
        elif kind == 'LABEL':
            f = float(lay.data.keys[hit[2]])
            unit, name = t.unit(context.scene)
            pair = [x for x in lay.data.key_v[hit[2]] if x is not None]
            if not pair:
                return {'RUNNING_MODAL'}
            if event.ctrl:
                core.set_speed(t, f, 0.0)
                self.commit(context, "Dekiflow: Stop at Key")
                return {'RUNNING_MODAL'}
            if dbl:
                S.typing = (t.id, f, "")
                S.hint = f"Type a speed in{name}, then Enter  |  Esc: cancel"
                redraw()
                return {'RUNNING_MODAL'}
            self.begin(context, v, 'SPEED', target=t, frame=f, v0=pair[-1],
                       avg=lay.data.avg, unit=unit, name=name, **self.held(event))
        elif kind == 'HANDLE':
            i, side = hit[2], hit[3]
            f = float(lay.data.keys[i])
            _i, _s, _px, hp, _stub, zoom = next(h for h in lay.handles if h[:2] == (i, side))
            S.grip = (t.id, i, side, zoom)
            self.begin(context, v, 'HANDLE', target=t, frame=f, side=side, depth=hp,
                       origin=Vector(lay.data.key_p[i]), key_px=lay.keys[i], zoom=zoom,
                       **self.held(event))
        elif kind in {'DOT', 'SEG'}:
            f = lay.data.dot_f[hit[2]] if kind == 'DOT' else \
                self.frame_under(lay, v.m, 1e6, hit[2], hit[3])
            if event.ctrl:
                self.add_key(context, lay, f)
            elif kind == 'DOT' and dbl:
                context.scene.frame_set(int(f))
            elif kind == 'DOT':
                sp = self.span(lay, f)
                if sp[0] < f < sp[1]:
                    self.begin(context, v, 'SLIDE', target=t, frame=float(f), span=sp, lay=lay)
        elif kind == 'GRAPH':
            self.begin(context, v, 'SCRUB')
            self.update_drag(context, event, v)
        elif kind == 'PAD' and hit[2] >= 0:
            self.begin(context, v, 'PAD', point=hit[2])
        elif kind == 'CHIP':
            from .easing import LIB
            S.pad_ease = list(LIB[hit[2]])
            self.apply_pad(context)
            self.commit(context, "Dekiflow: Ease")
        return {'RUNNING_MODAL'}

    @staticmethod
    def held(event):
        """Alt at the press counts for the whole drag, whichever button Blender reports."""
        mid = event.type == 'MIDDLEMOUSE'
        return {'button': event.type, 'single': mid or event.alt}

    def add_key(self, context, lay, f):
        f = float(round(f))
        t = lay.target
        if core.kp_index(next(c for c in t.curves() if c), f) >= 0 and f in t.frames():
            S.message = f"There is already a key at frame {f:g}"
            return
        core.add_key(t, f)
        self.clear_selection()
        t.select([f])
        S.message = f"Added a key at frame {f:g}"
        self.commit(context, "Dekiflow: Add Key")

    def clear_selection(self):
        for lay in self.lays:
            lay.target.select([])
        S.path_cache.clear()

    def on_press_move(self, context, event, v):
        """Left button is down on empty space: box select, or a plain click."""
        x, y, shift = self.press
        if event.type == 'MOUSEMOVE':
            if S.box or math.hypot(v.x - x, v.y - y) > 4 * draw.scale():
                S.box = (x, y, v.x, v.y)
                redraw()
            return {'RUNNING_MODAL'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            self.press = S.box = None
            redraw()
            return {'RUNNING_MODAL'}
        if event.type != 'LEFTMOUSE' or event.value != 'RELEASE':
            return {'RUNNING_MODAL'}
        self.press = None
        if S.box:
            x0, y0, x1, y1 = S.box
            r = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            S.box, n = None, 0
            for lay in self.layouts(context, v):
                with np.errstate(invalid='ignore'):
                    hit = [f for f, p in zip(lay.data.keys, lay.keys) if inside(r, *p)]
                lay.target.select(hit, extend=shift)
                n += len(hit)
            S.message = f"{n} key{'s' * (n != 1)} selected"
            self.commit(context, "Dekiflow: Select Keys")
        else:
            self.pick_object(context, v)
        return {'RUNNING_MODAL'}

    def pick_object(self, context, v):
        """Click on another animated object or bone switches to it."""
        before = [t.id for t in core.gather(context)]
        pose = context.mode == 'POSE'
        if pose:
            sel = [(b.id_data.name, b.name) for b in context.selected_pose_bones]
            act = context.active_pose_bone and context.active_pose_bone.name
        else:
            sel = [o.name for o in context.selected_objects]
            act = context.active_object and context.active_object.name
        with context.temp_override(area=v.area, region=v.region):
            bpy.ops.view3d.select('EXEC_DEFAULT', False, location=(int(v.x), int(v.y)),
                                  deselect_all=True)
        after = [t.id for t in core.gather(context)]
        if after and after != before:
            S.path_cache.clear()
            self.commit(context, "Dekiflow: Switch Object")
            return
        if pose:
            for ob in context.objects_in_mode:
                for b in ob.pose.bones:
                    holder = b if hasattr(b, "select") else b.bone
                    holder.select = (ob.name, b.name) in sel
            ob = context.active_object
            if act and ob and act in ob.data.bones:
                ob.data.bones.active = ob.data.bones[act]
        else:
            for o in context.view_layer.objects:
                o.select_set(o.name in sel)
            context.view_layer.objects.active = bpy.data.objects.get(act) if act else None
        self.layouts(context, v)
        self.clear_selection()
        redraw()

    # ---------------------------------------------------------------- wheel

    def on_wheel(self, context, event, v):
        hit = self.pick(context, v)
        if not hit or hit[0] not in {'KEY', 'LABEL'} or event.ctrl:
            return {'PASS_THROUGH'}
        lay = self.lays[hit[1]]
        t, f = lay.target, lay.data.keys[hit[2]]
        if not t.editable():
            return {'RUNNING_MODAL'}
        d = (5 if event.shift else 1) * (1 if event.type == 'WHEELUPMOUSE' else -1)
        group = [(la.target, la.data.sel) for la in self.lays if la.data.sel] \
            if f in lay.data.sel else [(t, [f])]
        # Keep multi-object selections in step: nobody moves further than the most blocked.
        done = [core.shift_keys(tt, fs, d, context.scene.dekiflow.move_others)
                for tt, fs in group]
        S.message = f"Key {f:g} > {f + done[0]:g}" if done[0] else "Blocked by the next key"
        self.wheel_dirty = self.wheel_dirty or any(done)
        redraw()
        return {'RUNNING_MODAL'}

    def flush_wheel(self, context):
        if self.wheel_dirty:
            self.wheel_dirty = False
            self.commit(context, "Dekiflow: Shift Key")

    # ------------------------------------------------------------- keyboard

    def on_key(self, context, event, v):
        k = event.type
        if event.ctrl or event.oskey or event.alt:
            return {'PASS_THROUGH'}
        if k == 'ESC':
            return self.finish(context)
        if k == 'E':
            S.pad_open = not S.pad_open
            redraw()
            return {'RUNNING_MODAL'}
        if k == 'Q':
            self.switch(context)
            return {'RUNNING_MODAL'}
        lays = self.layouts(context, v)
        any_sel = any(lay.data.sel for lay in lays)
        if k == 'A' and lays:
            for lay in lays:
                lay.target.select([] if any_sel else lay.target.frames())
            S.path_cache.clear()
            redraw()
            return {'RUNNING_MODAL'}
        if any_sel and k in {'G', 'R', 'S'}:
            if not all(lay.target.editable() for lay in lays if lay.data.sel):
                S.message = "Some selected channels are locked"
                redraw()
                return {'RUNNING_MODAL'}
            pts = [p for lay in lays for f, p in zip(lay.data.keys, lay.data.key_p)
                   if f in lay.data.sel]
            if k == 'S' and all(lay.target.turns for lay in lays if lay.data.sel):
                S.message = "Rotations cannot be scaled: use G or R"
                redraw()
            elif pts:
                self.begin(context, v, {'G': 'MOVE', 'R': 'ROTATE', 'S': 'SCALE'}[k],
                           depth=np.mean(pts, 0), confirm=True)
            return {'RUNNING_MODAL'}
        if any_sel and k in {'X', 'DEL'}:
            n = ops.delete_keys([lay.target for lay in lays])
            S.message = f"Deleted {n} key{'s' * (n != 1)}"
            self.commit(context, "Dekiflow: Delete Keys")
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def switch(self, context):
        """Between the path of the position and the arc of the rotation."""
        now = core.gather(context)
        other = 'LOCATION' if now and now[0].turns else 'ROTATION'
        word = "position" if other == 'LOCATION' else "rotation"
        context.scene.dekiflow.channel = other
        found = core.gather(context)
        if found and found[0].turns == (other == 'ROTATION'):
            S.message = f"Editing the {word}"
        else:
            S.message = f"No {word} keys here"
        S.hover, S.hint = None, idle(context)
        S.path_cache.clear()
        redraw()

    def on_type(self, context, event):
        tid, frame, s = S.typing
        if event.type == 'MOUSEMOVE' or event.value != 'PRESS':
            return {'RUNNING_MODAL'}
        if event.type in {'RET', 'NUMPAD_ENTER'}:
            S.typing, S.hint = None, idle(context)
            try:
                val = max(float(s), 0.0)
            except ValueError:
                redraw()
                return {'RUNNING_MODAL'}
            t = core.target(tid)
            core.set_speed(t, frame, val / t.unit(context.scene)[0])
            self.commit(context, "Dekiflow: Set Speed")
        elif event.type in {'ESC', 'RIGHTMOUSE', 'LEFTMOUSE'}:
            S.typing, S.hint = None, idle(context)
        elif event.type == 'BACK_SPACE':
            S.typing = (tid, frame, s[:-1])
        elif event.type in NUM and len(s) < 9:
            S.typing = (tid, frame, s + NUM[event.type])
        redraw()
        return {'RUNNING_MODAL'}

    # ---------------------------------------------------------------- drags

    def begin(self, context, v, kind, **kw):
        d = self.drag = {'kind': kind, 'm0': v.m, 'view': v, 'moved': False, 'num': "",
                         'axis': None, 'confirm': False, 'click': None, 'fine': np.zeros(2),
                         'last': v.m, 'button': 'LEFTMOUSE', 'single': False, **kw}
        lays = self.layouts(context, v)
        if kind in {'MOVE', 'ROTATE'}:
            held = [lays[d['click'][0]]] if d['click'] else [la for la in lays if la.data.sel]
            if held and held[0].target.turns:
                t, sp = held[0].target, held[0].data.space
                at = t.values(d['click'][1] if d['click'] else t.selected()[0])
                d['pivot'], d['axes'] = Vector(sp.pivot), [sp.axis(at, i) for i in range(3)]
                if kind == 'ROTATE':
                    d['depth'] = d['pivot']
        if kind in {'MOVE', 'ROTATE', 'SCALE'}:
            d['targets'] = [(lay.target, sorted(lay.target.selected())) for lay in lays
                            if lay.data.sel and lay.target.editable()]
        elif kind == 'PAD':
            d['targets'] = [(lay.target, []) for lay in lays if lay.target.editable()]
        elif 'target' in kw:
            d['targets'] = [(kw['target'], [])]
        else:
            d['targets'] = []
        d['before'] = [(t, core.snapshot(t)) for t, _ in d['targets']]
        for t, frames in d['targets']:
            for f in frames:
                t.ensure_key(f)
        d['base'] = [(t, core.snapshot(t)) for t, _ in d['targets']]
        S.dragging = True

    def cancel_drag(self, context):
        for t, snap in self.drag['before']:
            core.restore(t, snap)
            t.update()
        self.end_drag()

    def end_drag(self):
        self.drag, S.dragging, S.axis, S.grip = None, False, None, None
        S.path_cache.clear()
        redraw()

    def on_drag(self, context, event):
        d = self.drag
        v = d['view']
        v.x, v.y = event.mouse_x - v.region.x, event.mouse_y - v.region.y
        S.mouse = (v.region.as_pointer(), v.x, v.y)
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            S.message = "Cancelled"
            self.cancel_drag(context)
            return {'RUNNING_MODAL'}
        done = (event.type == d['button'] and event.value == ('PRESS' if d['confirm']
                                                              else 'RELEASE')) or \
               (d['confirm'] and event.value == 'PRESS' and
                event.type in {'RET', 'NUMPAD_ENTER', 'SPACE'})
        if done:
            moved, click, kind = d['moved'], d['click'], d['kind']
            if not moved:
                for t, snap in d['before']:
                    core.restore(t, snap)
                    t.update()
            self.end_drag()
            if moved and kind != 'SCRUB':
                self.commit(context, "Dekiflow: " + {'MOVE': "Move Keys", 'SPEED': "Key Speed",
                                                    'HANDLE': "Move Handle", 'PAD': "Ease",
                                                    'SLIDE': "Retime Frame"}.get(
                                                        kind, kind.title() + " Keys"))
            elif click:                      # plain click: reduce to the clicked key
                self.layouts(context, v)
                self.clear_selection()
                self.lays[click[0]].target.select([click[1]])
                S.path_cache.clear()
            return {'RUNNING_MODAL'}
        if event.value == 'PRESS' and d['kind'] in {'MOVE', 'ROTATE', 'SCALE'}:
            if event.type in {'X', 'Y', 'Z'}:
                ax = 'XYZ'.index(event.type)
                d['axis'] = None if d['axis'] == ax else ax
                d['moved'] = True
            elif event.type in NUM:
                c = NUM[event.type]
                d['num'] = (d['num'][1:] if d['num'].startswith('-') else '-' + d['num']) \
                    if c == '-' else d['num'] + c
                d['moved'] = True
            elif event.type == 'BACK_SPACE':
                d['num'] = d['num'][:-1]
            else:
                return {'RUNNING_MODAL'}
        elif event.type not in {'MOUSEMOVE', 'LEFT_ALT', 'RIGHT_ALT', 'LEFT_CTRL', 'RIGHT_CTRL'}:
            return {'RUNNING_MODAL'}
        if not d['moved'] and d['kind'] != 'SCRUB' and not d['confirm'] and \
                np.hypot(*(v.m - d['m0'])) < 3 * draw.scale():
            return {'RUNNING_MODAL'}
        d['moved'] = True
        # Shift slows the mouse down from wherever it was pressed.
        step = (v.m - d['last']) * (0.1 if event.shift else 1.0)
        d['last'], d['fine'] = v.m, d['fine'] + step
        self.update_drag(context, event, v)
        redraw()
        return {'RUNNING_MODAL'}

    def update_drag(self, context, event, v):
        d = self.drag
        kind = d['kind']
        for t, snap in d['base']:
            core.restore(t, snap)
        m = d['m0'] + d['fine']
        single = d['single'] or event.alt
        if kind == 'SPEED':
            dy = d['fine'][1] / draw.scale()
            v0, avg = d['v0'], max(d['avg'], 1e-6)
            sp = v0 * math.exp(dy * 0.012) if v0 > avg * 0.05 else \
                max(v0 + avg * dy * 0.01, 0.0)
            if sp < avg * 0.01:
                sp = 0.0
            core.set_speed(d['target'], d['frame'], sp, 'OUT' if single else 'BOTH')
            S.message = f"{sp * d['unit']:.2f}{d['name']}" + ("  (outgoing)" if single else "")
        elif kind == 'HANDLE':
            t = d['target']
            depth = Vector(d['depth'])
            a, b = (d['key_px'] + draw.stretch(p - d['key_px'], d['zoom'], back=True)
                    for p in (d['m0'], m))
            move = v.at_depth(b, depth) - v.at_depth(a, depth)
            off = t.space().unbend(depth + move - d['origin'])
            core.set_handle(t, d['frame'], d['side'], off, single=single)
            S.message = "This side only" if single else "Alt: this side only"
        elif kind == 'SLIDE':
            t, (f0, f1) = d['target'], d['span']
            f = self.frame_under(d['lay'], m, 1e9, f0, f1)
            s = core.read_seg(t, f0, f1)
            uu = np.linspace(0, 1, 129)
            u = float(np.interp((f - f0) / s.T, s.time(uu), uu))
            core.slide_frame(t, f0, f1, d['frame'], min(max(u, 0.01), 0.99))
            S.message = f"Frame {d['frame']:g}: slide along the path"
        elif kind == 'PAD':
            (x0, y0, x1, y1), _ = draw.pad_parts(v.region)
            i = d['point'] * 2
            S.pad_ease[i] = min(max((v.x - x0) / (x1 - x0), 0.0), 1.0)
            S.pad_ease[i + 1] = min(max((v.y - y0) / (y1 - y0), -0.6), 1.6)
            if event.ctrl:
                S.pad_ease[i:i + 2] = [round(e * 20) / 20 for e in S.pad_ease[i:i + 2]]
            self.apply_pad(context)
        elif kind == 'SCRUB':
            lays = self.layouts(context, v)
            if lays:
                gx0, _, gx1, _ = draw.graph_rect(v.region)
                pad = 10 * draw.scale()
                k = (v.x - gx0 - pad) / (gx1 - gx0 - 2 * pad)
                data = lays[0].data
                context.scene.frame_set(int(round(data.f0 + min(max(k, 0), 1)
                                                  * (data.f1 - data.f0))))
            return
        else:
            self.transform(context, event, v, m)
        for t, _ in d['targets']:
            t.update()

    def transform(self, context, event, v, m):
        d = self.drag
        kind, ax = d['kind'], d['axis']
        pivot = Vector(d['depth'])
        try:
            num = float(d['num'])
        except ValueError:
            num = None
        axes = d.get('axes') or Matrix.Identity(3)       # rotations use the owner's own axes
        axis = Vector(axes[ax]) if ax is not None else None
        S.axis = (tuple(d.get('pivot', pivot)), tuple(axis)) if axis else None
        name = "" if ax is None else " along " + "XYZ"[ax]
        swing = None
        if kind == 'MOVE' and 'pivot' in d:
            swing = self.swing(event, v, m, axis, num)
            X = Matrix.Translation(v.at_depth(m, pivot) - v.at_depth(d['m0'], pivot))
            S.message = f"Rotate{name.replace('along', 'around own')}  " \
                        f"{math.degrees(swing.angle):.1f} deg"
        elif kind == 'MOVE':
            if axis:
                def on_axis(co):
                    o, r = v.ray(co)
                    hit = intersect_line_line(pivot, pivot + axis, o, o + r)
                    return (hit[0] - pivot).dot(axis) if hit else 0.0
                k = num if num is not None else on_axis(m) - on_axis(d['m0'])
                if event.ctrl and num is None:
                    k = round(k * 10) / 10
                delta = axis * k
            else:
                delta = v.at_depth(m, pivot) - v.at_depth(d['m0'], pivot)
                if num is not None:
                    delta = Vector((num, 0, 0))
                elif event.ctrl:
                    delta = Vector([round(c * 10) / 10 for c in delta])
            X = Matrix.Translation(delta)
            S.message = f"Move{name}  {delta.x:.3f}  {delta.y:.3f}  {delta.z:.3f}"
        else:
            c = draw.project(v.region, v.rv3d, [pivot])[0]
            a, b = d['m0'] - c, m - c
            if kind == 'ROTATE':
                ang = math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)
                about = axis or (v.rv3d.view_rotation @ Vector((0, 0, 1)))
                facing = v.rv3d.view_rotation @ Vector((0, 0, 1))
                if axis and about.dot(facing) < 0:
                    ang = -ang
                if event.ctrl:
                    ang = math.radians(round(math.degrees(ang) / 5) * 5)
                if num is not None:
                    ang = math.radians(num)
                R = Matrix.Rotation(ang, 4, about)
                swing = R.to_quaternion()
                S.message = f"Rotate{name}  {math.degrees(ang):.1f} deg"
            else:
                k = np.hypot(*b) / max(np.hypot(*a), 1.0)
                if event.ctrl:
                    k = round(k * 10) / 10
                if num is not None:
                    k = num
                R = Matrix.Scale(k, 4, axis) if axis else Matrix.Scale(k, 4)
                S.message = f"Scale{name}  {k:.3f}"
            X = Matrix.Translation(pivot) @ R @ Matrix.Translation(-pivot)
        for t, frames in d['targets']:
            if t.turns:
                self.turn(t, frames, swing, X)
                continue
            M = t.matrix()
            L = M.inverted_safe() @ X @ M           # the same transform in channel space
            L3 = L.to_3x3()
            fcs = [(fc.keyframe_points, core.key_frames(fc)) for fc in t.curves()]
            for f in frames:
                ks = [kps[int(np.abs(fr - f).argmin())] for kps, fr in fcs]
                p = Vector([k.co.y for k in ks])
                q = L @ p
                hl = Vector([k.handle_left.y for k in ks]) - p
                hr = Vector([k.handle_right.y for k in ks]) - p
                hl, hr = L3 @ hl, L3 @ hr
                for i, k in enumerate(ks):
                    lx, rx = k.handle_left.x, k.handle_right.x
                    k.co = (k.co.x, q[i])
                    k.handle_left = (lx, q[i] + hl[i])
                    k.handle_right = (rx, q[i] + hr[i])

    def swing(self, event, v, m, axis, num):
        """World rotation that brings the grabbed tip under the mouse."""
        d = self.drag
        pivot, tip = d['pivot'], Vector(d['depth'])
        a = tip - pivot
        b = a + v.at_depth(m, tip) - v.at_depth(d['m0'], tip)
        if axis:
            reach = a.length
            a, b = a - axis * a.dot(axis), b - axis * b.dot(axis)
            if a.length < reach * 0.1:               # twisting: the tip itself does not move
                ang = d['fine'][0] / draw.scale() * 0.01
            else:
                ang = math.atan2(a.cross(b).dot(axis), a.dot(b))
        else:
            q = a.rotation_difference(b)
            axis, ang = q.to_axis_angle()
            if ang < 1e-6:
                axis = v.rv3d.view_rotation @ Vector((0, 0, 1))
        if num is not None:
            ang = math.radians(num)
        elif event.ctrl:
            ang = math.radians(round(math.degrees(ang) / 5) * 5)
        return Quaternion(axis, ang)

    @staticmethod
    def turn(t, frames, swing, X):
        """Rotate keys. Without a rotation of its own, `X` says where the first tip goes."""
        sp = t.space()
        fcs = [(fc.keyframe_points, core.key_frames(fc)) for fc in t.curves()]
        for f in frames:
            ks = [kps[int(np.abs(fr - f).argmin())] for kps, fr in fcs]
            c = np.array([k.co.y for k in ks])
            if swing is None:
                tip = Vector(sp.world(c)[0])
                pivot = Vector(sp.pivot)
                swing = (tip - pivot).rotation_difference(X @ tip - pivot)
            offs = [np.array([getattr(k, h).y for k in ks]) - c
                    for h in ("handle_left", "handle_right")]
            new, (hl, hr) = sp.turned(c, offs, swing, () if sp.mode == 'QUATERNION'
                                      else t.locks())
            for i, k in enumerate(ks):
                lx, rx = k.handle_left.x, k.handle_right.x
                k.co = (k.co.x, new[i])
                k.handle_left = (lx, new[i] + hl[i])
                k.handle_right = (rx, new[i] + hr[i])

    def apply_pad(self, context):
        n = 0
        for lay in self.layouts(context, self.view):
            t = lay.target
            if t.editable():
                for a, b in ops.selected_segments(t):
                    core.ease_segment(t, a, b, S.pad_ease, 'SHAPE')
                    n += 1
        S.message = f"Ease on {n} stretch{'es' * (n != 1)}" if n else \
            "Select two or more neighbouring keys to apply the ease"

    # --------------------------------------------------------------- commit

    def commit(self, context, name):
        """One edit = one undo step."""
        S.path_cache.clear()
        ops.after_edit(context)
        bpy.ops.ed.undo_push(message=name)
        redraw()
