# SPDX-License-Identifier: GPL-3.0-or-later
"""Session state shared by the drawing code, the editor and the operators."""


class State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.editing = False
        self.hover = None        # (kind, target index, *data)
        self.mouse = None        # (region pointer, x, y)
        self.box = None          # (x0, y0, x1, y1) while box selecting
        self.hint = ""
        self.message = ""
        self.typing = None       # (target id, frame, text)
        self.menu_seg = None     # (target id, f0, f1) under the timing pie
        self.axis = None         # axis lock being drawn: (origin, direction)
        self.dragging = False
        self.grip = None         # handle being dragged: (target id, key index, side, zoom)
        self.pad_open = False
        self.pad_ease = [0.42, 0.0, 0.58, 1.0]
        self.path_cache = {}
        self.layout_cache = {}   # (target id, region) -> (what it depends on, Layout)
        self.gpu_cache = {}      # (name, region) -> (what it depends on, ready to draw)
        self.tips = {}           # rotation id -> (own axis, offset) of the tip that draws the arc
        self.auto = {}           # (object, bone) -> shows its rotation, while editing
        self.ghosts = {}         # target id -> list of ghost batches
        self.traces = {}         # target id -> (frames, positions)
        self.mesh_cache = {}
        self.tour = None         # state of the welcome tour while it is open


S = State()


def redraw():
    import bpy
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
