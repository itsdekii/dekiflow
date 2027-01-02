# SPDX-License-Identifier: GPL-3.0-or-later
"""Dekiflow: shape motion and timing directly on the path in 3D."""
import bpy
from bpy.app.handlers import persistent
from . import core, draw, easing, edit, ops, tour, ui
from .state import S, redraw

classes = (*ops.classes, edit.DEKIFLOW_OT_edit, tour.DEKIFLOW_OT_tour, *ui.classes)
_handles = []


@persistent
def _on_load(*_args):
    core.forget()
    S.reset()


@persistent
def _on_undo(*_args):
    core.forget()
    S.path_cache.clear()
    S.mesh_cache.clear()


@persistent
def _on_depsgraph(_scene, depsgraph):
    for up in depsgraph.updates:
        kind = type(up.id).__name__
        if kind == 'Action':
            S.path_cache.clear()
            if not S.dragging:               # our own drags do not reorder curves
                core.forget()
        elif up.is_updated_geometry and kind == 'Object':
            for key in [k for k in S.mesh_cache if k[0] == up.id.name]:
                del S.mesh_cache[key]


@persistent
def _on_play(*_args):
    redraw()                                 # the path may hide during playback


_HANDLERS = (("load_pre", _on_load), ("undo_post", _on_undo), ("redo_post", _on_undo),
             ("depsgraph_update_post", _on_depsgraph),
             ("animation_playback_pre", _on_play), ("animation_playback_post", _on_play))


def register():
    easing.load_user()
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.dekiflow = bpy.props.PointerProperty(type=ui.DekiflowSettings)
    for name, fn in _HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)
    if not bpy.app.background:
        add = bpy.types.SpaceView3D.draw_handler_add
        _handles.append(add(draw.draw_3d, (), 'WINDOW', 'POST_VIEW'))
        _handles.append(add(draw.draw_2d, (), 'WINDOW', 'POST_PIXEL'))
        _handles.append(add(tour.draw_card, (), 'WINDOW', 'POST_PIXEL'))


def unregister():
    S.reset()
    for h in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
    _handles.clear()
    for name, fn in _HANDLERS:
        lst = getattr(bpy.app.handlers, name)
        if fn in lst:
            lst.remove(fn)
    del bpy.types.Scene.dekiflow
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    easing.unregister()
