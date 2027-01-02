# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty)
from bpy.types import Menu, Panel, PropertyGroup
from . import core, easing, tour
from .ops import FACE_PROP
from .state import S, redraw


def _redraw(_self, _context):
    redraw()


def _style(_self, _context):
    S.mesh_cache.clear()
    S.ghosts.clear()
    redraw()


class DekiflowSettings(PropertyGroup):
    enabled: BoolProperty(name="Motion Path", default=False, update=_redraw,
                          description="Draw the motion of the selection in the viewport")
    scope: EnumProperty(name="Paths", default='ACTIVE', update=_redraw, items=[
        ('ACTIVE', "Active", "Show and edit only the active object or bone"),
        ('SELECTED', "All Selected", "Show and edit every selected object or bone together")])
    channel: EnumProperty(name="Show", default='AUTO', update=_redraw, items=[
        ('AUTO', "Auto", "Position if it moves, otherwise rotation"),
        ('LOCATION', "Position", "Prefer the path of the position"),
        ('ROTATION', "Rotation", "Prefer the arc that the tip draws while rotating")])
    arc_size: FloatProperty(name="Arc Size", default=1.0, min=0.1, soft_max=5.0, max=100.0,
                            update=_redraw,
                            description="How far from the pivot the rotation arc is drawn. "
                                        "Larger arcs make small rotations easier to edit")
    color_mode: EnumProperty(name="Color", update=_redraw, items=[
        ('SPEED', "Speed", "Blue is slow, green is this path's average, red is twice as fast"),
        ('SINGLE', "Single", "One colour")])
    color: FloatVectorProperty(name="Color", subtype='COLOR', size=3, min=0, max=1,
                               default=(1.0, 0.7, 0.2), update=_redraw)
    width: FloatProperty(name="Width", default=3.0, min=1, max=12, update=_redraw)
    samples: IntProperty(name="Samples per Frame", default=4, min=1, max=16, update=_redraw)
    glow: BoolProperty(name="Glow", default=True, update=_redraw)
    in_front: BoolProperty(name="In Front", default=True, update=_redraw,
                           description="Draw the path on top of the models")
    show_dots: BoolProperty(name="Frame Dots", default=True, update=_redraw)
    show_handles: BoolProperty(name="Handles", default=True, update=_redraw)
    show_labels: BoolProperty(name="Speed Labels", default=True, update=_redraw)
    show_arrows: BoolProperty(name="Arrows", default=False, update=_redraw)
    hide_playing: BoolProperty(name="Hide While Playing", default=False, update=_redraw,
                               description="Hide paths, ghosts and labels during playback. They "
                                           "come back when it stops")
    show_graph: BoolProperty(name="Speed Graph", default=True, update=_redraw,
                             description="Speed over time in the corner of the viewport. "
                                         "Drag in it to scrub while editing")
    use_range: BoolProperty(name="Only Around Playhead", default=False, update=_redraw,
                            description="Show part of long animations")
    range_before: IntProperty(name="Before", default=24, min=1, update=_redraw)
    range_after: IntProperty(name="After", default=24, min=1, update=_redraw)
    move_others: BoolProperty(
        name="Wheel Moves Other Channels", default=True,
        description="Keep the other channels keyed on that frame together with the key you "
                    "move in time")
    ghosts: BoolProperty(name="Speed Ghosts", default=False, update=_style,
                         description="Copies along the path, coloured by speed. Never rendered")
    ghost_style: EnumProperty(name="Style", update=_style, items=[
        ('EDGES', "Edges", ""), ('FACES', "Faces", ""), ('POINTS', "Points", "")])
    ghost_step: IntProperty(name="Every", default=3, min=1, max=100, update=_redraw)
    ghost_opacity: FloatProperty(name="Opacity", default=0.25, min=0.01, max=1,
                                 subtype='FACTOR', update=_redraw)
    trace: BoolProperty(name="Trace Other Bones", default=False,
                        description="Also show the real arc of selected bones that have no "
                                    "location keys, such as FK hands. View only")
    trace_tail: BoolProperty(name="At Tail", default=True)
    auto_refresh: BoolProperty(name="Update After Edits", default=True,
                               description="Refresh rig ghosts and traces after every path edit")
    ease: EnumProperty(name="Ease", items=easing.items)
    precise: BoolProperty(
        name="Extra Keys for Precision", default=False,
        description="Follow the ease closely on curved paths by adding two keys per stretch. "
                    "The shape of the path never changes")


def _rig(context):
    o = context.active_object
    return bool(o and (o.type == 'ARMATURE' or o.constraints or o.parent))


class _Panel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Dekiflow"


class DEKIFLOW_PT_main(_Panel, Panel):
    bl_label = "Dekiflow"

    def draw_header(self, context):
        self.layout.prop(context.scene.dekiflow, "enabled", text="")

    def draw_header_preset(self, _context):
        self.layout.operator("dekiflow.tour", text="", icon='QUESTION', emboss=False)

    def draw(self, context):
        tour.offer(context)
        lay, ts = self.layout, core.gather(context)
        o = context.active_object
        if not ts and not S.editing:
            box = lay.box().column(align=True)
            if o and o.type == 'ARMATURE' and context.mode == 'OBJECT':
                box.label(text="Enter Pose Mode and select", icon='INFO')
                box.label(text="bones with keys")
            else:
                box.label(text="Select something with", icon='INFO')
                box.label(text="position or rotation keys")
        cfg = context.scene.dekiflow
        many = len(context.selected_pose_bones or ()) if context.mode == 'POSE' else \
            len(context.selected_objects)
        if many > 1 and ts:
            lay.row().prop(cfg, "scope", expand=True)
            if cfg.scope == 'ACTIVE':
                lay.label(text=ts[0].label, icon='BONE_DATA' if ts[0].bone else 'OBJECT_DATA')
        if ts:
            lay.row().prop(cfg, "channel", expand=True)
            if ts[0].turns:
                lay.prop(cfg, "arc_size", slider=True)
        row = lay.row()
        row.scale_y = 1.7
        row.alert = S.editing
        row.operator("dekiflow.edit", text="Finish Editing" if S.editing else "Edit Path",
                     icon='CHECKMARK' if S.editing else 'IPO_BEZIER', depress=S.editing)


class DEKIFLOW_PT_timing(_Panel, Panel):
    bl_label = "Timing"
    bl_parent_id = "DEKIFLOW_PT_main"

    def draw(self, context):
        lay = self.layout
        n = sum(len(t.selected()) for t in core.gather(context))
        row = lay.row()
        row.label(text=f"{n} key{'s' * (n != 1)} selected")
        row.operator("dekiflow.select_all", text="All", icon='SELECT_EXTEND')
        col = lay.column(align=True)
        col.active = n > 0
        col.operator("dekiflow.even_speed", icon='DRIVER_DISTANCE')
        col.operator("dekiflow.soft_stop", icon='IPO_EASE_IN_OUT')
        col.operator("dekiflow.gravity", icon='FORCE_FORCE')
        draw_library(lay, context)


def draw_library(lay, context):
    cfg = context.scene.dekiflow
    box = lay.box().column()
    box.template_icon_view(cfg, "ease", show_labels=True, scale=5, scale_popup=4)
    row = box.row(align=True)
    row.prop(cfg, "ease", text="")
    row.operator("dekiflow.save_preset", text="", icon='ADD')
    row.operator("dekiflow.delete_preset", text="", icon='REMOVE')
    box.prop(cfg, "precise")
    row = box.row()
    row.scale_y = 1.3
    row.operator("dekiflow.ease_library", text="Apply Ease", icon='CHECKMARK')


class DEKIFLOW_PT_motion(_Panel, Panel):
    bl_label = "Motion"
    bl_parent_id = "DEKIFLOW_PT_main"

    def draw(self, context):
        lay, cfg = self.layout, context.scene.dekiflow
        o = context.active_object
        on = bool(o and FACE_PROP in o)
        lay.operator("dekiflow.face", icon='ORIENTATION_GIMBAL', depress=on,
                     text="Restore Rotation" if on else "Face Travel Direction")
        lay.prop(cfg, "ghosts", icon='GHOST_ENABLED', toggle=True)
        if cfg.ghosts:
            col = lay.column(align=True)
            col.row(align=True).prop(cfg, "ghost_style", expand=True)
            row = col.row(align=True)
            row.prop(cfg, "ghost_step")
            row.prop(cfg, "ghost_opacity")
        if context.mode == 'POSE':
            row = lay.row()
            row.prop(cfg, "trace")
            if cfg.trace:
                row.prop(cfg, "trace_tail")
        if (cfg.ghosts and _rig(context)) or (cfg.trace and context.mode == 'POSE'):
            lay.operator("dekiflow.refresh", icon='FILE_REFRESH')
            lay.prop(cfg, "auto_refresh")


class DEKIFLOW_PT_display(_Panel, Panel):
    bl_label = "Display"
    bl_parent_id = "DEKIFLOW_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay, cfg = self.layout, context.scene.dekiflow
        lay.row().prop(cfg, "color_mode", expand=True)
        if cfg.color_mode == 'SINGLE':
            lay.prop(cfg, "color", text="")
        col = lay.column(align=True)
        col.prop(cfg, "width")
        col.prop(cfg, "samples")
        g = lay.grid_flow(columns=2, align=True)
        for p in ("show_dots", "show_handles", "show_labels", "show_arrows", "show_graph",
                  "glow", "in_front"):
            g.prop(cfg, p)
        lay.prop(cfg, "hide_playing")
        lay.prop(cfg, "use_range")
        if cfg.use_range:
            row = lay.row(align=True)
            row.prop(cfg, "range_before")
            row.prop(cfg, "range_after")
        lay.prop(cfg, "move_others")


class DEKIFLOW_PT_graph(Panel):
    bl_label = "Dekiflow"
    bl_space_type = 'GRAPH_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Dekiflow"

    def draw(self, context):
        draw_library(self.layout, context)
        col = self.layout.column(align=True)
        col.label(text="Location keys")
        col.operator("dekiflow.even_speed")
        col.operator("dekiflow.soft_stop")
        col.operator("dekiflow.gravity")


class DEKIFLOW_MT_timing_pie(Menu):
    bl_label = "Timing"

    def draw(self, context):
        pie = self.layout.menu_pie()

        def ease(text, name, icon, precise=False):
            op = pie.operator("dekiflow.ease", text=text, icon=icon)
            op.ease, op.precise, op.from_menu = easing.LIB[name], precise, True
        ease("Slow Start", "Cubic In", 'IPO_EASE_IN')                       # W
        ease("Slow End", "Cubic Out", 'IPO_EASE_OUT')                       # E
        box = pie.column()                                                  # S
        box.scale_y = 1.2
        sub = box.box().column(align=True)
        cfg = context.scene.dekiflow
        row = sub.row(align=True)
        row.prop(cfg, "ease", text="")
        row.operator("dekiflow.ease_library", text="Apply").from_menu = True
        sub.operator("dekiflow.reset", icon='LOOP_BACK').from_menu = True
        ease("Even", "Linear", 'IPO_LINEAR')                                # N
        ease("Strong Slow Start", "Quint In", 'IPO_QUINT', True)            # NW
        ease("Strong Slow End", "Quint Out", 'IPO_QUINT', True)             # NE
        ease("Slow Start & End", "Cubic In Out", 'IPO_EASE_IN_OUT', True)   # SW
        pie.operator("dekiflow.gravity", icon='FORCE_FORCE').from_menu = True  # SE


classes = (DekiflowSettings, DEKIFLOW_PT_main, DEKIFLOW_PT_timing, DEKIFLOW_PT_motion,
           DEKIFLOW_PT_display, DEKIFLOW_PT_graph, DEKIFLOW_MT_timing_pie)
