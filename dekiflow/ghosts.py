# SPDX-License-Identifier: GPL-3.0-or-later
"""Speed-coloured copies along the path.

Plain objects are placed straight from their F-curves, so their ghosts are live.
Rigs, constraints and parents need the real evaluated pose, which means stepping
through frames; that only happens on request or after one of our own edits.
"""
import math
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Quaternion, Vector
from . import core
from .state import S, redraw

MAX_VERTS = 1_500_000
MAX_TRIS = 15_000_000                       # per redraw, for all the ghosts of an object


def mesh_arrays(obj, depsgraph):
    """-> verts, edges, triangles of the evaluated mesh (local space)."""
    ev = obj.evaluated_get(depsgraph)
    try:
        me = ev.to_mesh()
    except RuntimeError:
        return None
    if me is None or not len(me.vertices):
        return None
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    ev.to_mesh_clear()
    return v.reshape(-1, 3), e.reshape(-1, 2), t.reshape(-1, 3)


def make_batch(arrays, style):
    v, e, t = arrays
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    if style == 'POINTS':
        pts = v if len(v) < 20000 else v[:: len(v) // 20000 + 1]
        return batch_for_shader(sh, 'POINTS', {"pos": pts})
    if style == 'EDGES' and len(e):
        return batch_for_shader(sh, 'LINES', {"pos": v}, indices=e)
    if len(t):
        return batch_for_shader(sh, 'TRIS', {"pos": v}, indices=t)
    return None


def is_simple(target):
    o = target.obj
    return (not target.bone and o.type in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'}
            and not o.constraints and o.parent is None)


ROTATION = {'QUATERNION': ("rotation_quaternion", 4), 'AXIS_ANGLE': ("rotation_axis_angle", 4)}


def transform_curves(target):
    """{property: its curves}, looked up once for all the ghosts of an object."""
    rot = ROTATION.get(target.obj.rotation_mode, ("rotation_euler", 3))
    return {p: target.curves(p, n) for p, n in (("location", 3), rot, ("scale", 3))}


def basis_at(o, frame, curves):
    def val(path, n, base):
        return [fc.evaluate(frame) if fc else base[i] for i, fc in enumerate(curves[path])]
    loc = Vector(val("location", 3, o.location)) + o.delta_location
    if o.rotation_mode == 'QUATERNION':
        q = Quaternion(val("rotation_quaternion", 4, o.rotation_quaternion)).normalized()
        rot = o.delta_rotation_quaternion @ q
    elif o.rotation_mode == 'AXIS_ANGLE':
        a = val("rotation_axis_angle", 4, o.rotation_axis_angle)
        rot = Quaternion(a[1:], a[0])
    else:
        e = val("rotation_euler", 3, o.rotation_euler)
        rot = o.delta_rotation_euler.to_quaternion() @ Euler(e, o.rotation_mode).to_quaternion()
    sca = Vector(val("scale", 3, o.scale)) * o.delta_scale
    return Matrix.LocRotScale(loc, rot, sca)


def ghost_frames(data, step):
    return np.arange(data.f0, data.f1 + 1e-3, max(step, 1))


def draw(context, cfg):
    from .draw import path_data, speed_colors
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.point_size_set(2.0)
    face = cfg.ghost_style == 'FACES'
    if face:
        gpu.state.face_culling_set('BACK')
    try:
        for t in core.gather(context)[:8]:
            if not is_simple(t):
                continue
            data, o = path_data(t, context.scene, cfg), t.obj
            if data is None:
                continue
            key = (t.obj_name, cfg.ghost_style)
            if key not in S.mesh_cache:
                arr = mesh_arrays(o, context.evaluated_depsgraph_get())
                S.mesh_cache[key] = (make_batch(arr, cfg.ghost_style), len(arr[2])) \
                    if arr else (None, 0)
            batch, size = S.mesh_cache[key]
            if batch is None:
                continue
            curves = transform_curves(t)
            frames = ghost_frames(data, cfg.ghost_step)
            # Very dense models: fewer copies instead of a viewport that crawls.
            most = max(MAX_TRIS // max(size, 1), 6)
            if len(frames) > most:
                frames = frames[::math.ceil(len(frames) / most)]
            cols = speed_colors(np.interp(frames, data.frames, data.vert_v), data.avg)
            sh.bind()
            for f, c in zip(frames[:400], cols):
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(basis_at(o, float(f), curves))
                    sh.uniform_float("color", (*c, cfg.ghost_opacity))
                    batch.draw(sh)
        sh.bind()
        for items in S.ghosts.values():
            for batch, c in items:
                sh.uniform_float("color", (*c, cfg.ghost_opacity))
                batch.draw(sh)
    finally:
        gpu.state.face_culling_set('NONE')
        gpu.state.depth_test_set('NONE')


def rig_meshes(arm):
    return [o for o in bpy.context.view_layer.objects if o.type == 'MESH' and o.visible_get()
            and (o.parent == arm or any(m.type == 'ARMATURE' and m.object == arm
                                        for m in o.modifiers))]


def bake(context, cfg):
    """Step through frames for rigs, constrained objects and traced bones."""
    from .draw import speed_colors
    S.ghosts.clear()
    S.traces.clear()
    scene, active = context.scene, context.active_object
    jobs = {}                                # object name -> (meshes, tracked bone, its point)
    if cfg.ghosts:
        for t in core.gather(context)[:4]:
            if is_simple(t):
                continue
            o = t.obj
            meshes = rig_meshes(o) if o.type == 'ARMATURE' else [o]
            tip = S.tips.get(t.id, (0, (0, 0, 0)))[1] if t.turns else (0, 0, 0)
            jobs.setdefault(o.name, ([m.name for m in meshes], t.bone, Vector(tip)))
    trace = []
    if cfg.trace and context.mode == 'POSE':
        moving = {t.id for t in core.gather_all(context)}
        trace = [(b.id_data.name, b.name) for b in context.selected_pose_bones or []
                 if (b.id_data.name, b.name) not in moving][:12]
    if not jobs and not trace:
        redraw()
        return 0
    f0, f1 = scene.frame_start, scene.frame_end
    if scene.use_preview_range:
        f0, f1 = scene.frame_preview_start, scene.frame_preview_end
    if cfg.use_range:
        f0 = max(f0, scene.frame_current - cfg.range_before)
        f1 = min(f1, scene.frame_current + cfg.range_after)
    f1 = min(f1, f0 + 1500)
    now, sub = scene.frame_current, scene.frame_subframe
    paths = {k: [] for k in trace}
    raw, count = {}, 0
    try:
        for f in range(f0, f1 + 1):
            ghost = bool(jobs) and (f - f0) % cfg.ghost_step == 0
            if not ghost and not trace:
                continue
            scene.frame_set(f)
            dg = context.evaluated_depsgraph_get()
            for on, bn in trace:
                ob = bpy.data.objects[on]
                pb = ob.pose.bones[bn]
                paths[(on, bn)].append(ob.matrix_world @ (pb.tail if cfg.trace_tail else pb.head))
            if not ghost or count > MAX_VERTS:
                continue
            for name, (meshes, bone, tip) in jobs.items():
                ob = bpy.data.objects[name]
                at = ob.matrix_world @ (ob.pose.bones[bone].matrix @ tip if bone else tip)
                for m in meshes:
                    mo = bpy.data.objects[m]
                    arr = mesh_arrays(mo, dg)
                    if arr is None:
                        continue
                    M = np.array(mo.evaluated_get(dg).matrix_world, np.float32)
                    v = (arr[0] @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
                    count += len(v)
                    raw.setdefault(name, []).append((tuple(at), make_batch((v, *arr[1:]),
                                                                          cfg.ghost_style)))
    finally:
        scene.frame_set(now, subframe=sub)
    for name, items in raw.items():
        p = np.array([i[0] for i in items])
        n = max(len(jobs[name][0]), 1)
        steps = np.linalg.norm(p[n:] - p[:-n], axis=1) if len(p) > n else np.zeros(0)
        v = np.concatenate((steps[:n], steps)) if len(steps) else np.zeros(len(p))
        cols = speed_colors(v, float(v.mean()) or 1.0)
        S.ghosts[(name, "")] = [(b, tuple(c)) for (_, b), c in zip(items, cols) if b]
    for k, p in paths.items():
        if len(p) > 1:
            S.traces[k] = (np.arange(f0, f0 + len(p)), np.array([tuple(x) for x in p]))
    redraw()
    return count
