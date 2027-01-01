# SPDX-License-Identifier: GPL-3.0-or-later
"""First-run tour: an animated card in the viewport with Back / Next."""
import math
import os
import sys
import time
import bpy
import numpy as np
from . import core, draw, easing
from .state import S, redraw

# (picture, title, lines) per page
PAGES = {
    'ES': (
        ('hello', "Te damos la bienvenida a Dekiflow",
         ("Editá el movimiento y la velocidad de tus animaciones",
          "directamente en 3D, sin abrir el Graph Editor.",
          "Este recorrido te muestra lo básico en un minuto.")),
        ('see', "Mirá la velocidad",
         ("Azul es lento, verde es el promedio y rojo es rápido.",
          "Cada punto es un frame: juntos va lento, separados va rápido.",
          "Abajo a la derecha tenés el gráfico de velocidad.")),
        ('shape', "Dale forma al recorrido",
         ("Con Edit Path activo, arrastrá un rombo para mover la key.",
          "Los puntos naranja y azul de cada punta o key elegida la curvan.",
          "Ctrl+clic sobre la línea agrega una key. X la borra.")),
        ('speed', "Cambiá la velocidad",
         ("Arrastrá la etiqueta m/s: arriba acelera, abajo frena.",
          "Ctrl+clic en la etiqueta detiene el objeto en ese punto.",
          "Doble clic para escribir la velocidad exacta.")),
        ('timing', "Ajustá el timing",
         ("Deslizá un punto por la línea: cambia el tiempo, no la forma.",
          "Rueda del mouse sobre una key: la corre de frame.",
          "Clic derecho en la línea: menú de timing. E: Ease Pad.")),
        ('tools', "Herramientas de un clic",
         ("Gravity Arc: saltos y rebotes con física real.",
          "Even Speed: velocidad pareja. Soft Stop: frenadas suaves.",
          "Speed Ghosts y Face Travel Direction están en Motion.")),
        ('start', "Todo listo",
         ("1. Seleccioná algo con keys de Location (o huesos en Pose Mode).",
          "2. Apretá Edit Path. Abajo vas a ver qué hace el mouse.",
          "3. Ctrl+Z deshace y Esc termina. El botón ? repite esta guía.")),
    ),
    'EN': (
        ('hello', "Welcome to Dekiflow",
         ("Edit the motion and speed of your animation right in 3D,",
          "without opening the Graph Editor.",
          "This tour covers the basics in a minute.")),
        ('see', "See the speed",
         ("Blue is slow, green is the average and red is fast.",
          "Each dot is one frame: close together is slow, far apart is fast.",
          "The speed graph sits in the bottom right corner.")),
        ('shape', "Shape the path",
         ("With Edit Path on, drag a diamond to move that key.",
          "Orange and blue dots at both ends or a selected key bend it.",
          "Ctrl+Click the line to add a key. X deletes it.")),
        ('speed', "Change the speed",
         ("Drag the m/s label: up is faster, down is slower.",
          "Ctrl+Click the label to stop the object at that key.",
          "Double-click it to type an exact speed.")),
        ('timing', "Tune the timing",
         ("Slide a dot along the line: the time changes, not the shape.",
          "Mouse wheel over a key shifts it to another frame.",
          "Right-click the line: timing menu. E: Ease Pad.")),
        ('tools', "One-click tools",
         ("Gravity Arc: jumps and bounces with real physics.",
          "Even Speed: steady motion. Soft Stop: gentle stops.",
          "Speed Ghosts and Face Travel Direction are under Motion.")),
        ('start', "You are ready",
         ("1. Select something with Location keys (or bones in Pose Mode).",
          "2. Click Edit Path. The bar below shows what the mouse does.",
          "3. Ctrl+Z undoes, Esc finishes. The ? button replays this tour.")),
    ),
}
WORDS = {'ES': ("Atrás", "Siguiente", "Empezar", "Saltar"),
         'EN': ("Back", "Next", "Start", "Skip")}
ACCENT = (1.0, 0.72, 0.26, 1.0)
DARK = (0.09, 0.065, 0.02, 1.0)
_seen = None
_queued = False


# --------------------------------------------------------------- first run only

def _flag():
    return os.path.join(os.path.dirname(easing._store()), "tour_seen")


def seen():
    global _seen
    if _seen is None:
        try:
            _seen = os.path.exists(_flag())
        except OSError:
            _seen = True
    return _seen


def mark_seen():
    global _seen
    _seen = True
    try:
        with open(_flag(), "w", encoding="utf-8") as fh:
            fh.write("1")
    except OSError:
        pass                                 # read-only profile: once per session then


def language():
    """Spanish when Blender is, or when an English Blender runs for someone who reads it."""
    loc = bpy.app.translations.locale or ""
    if loc.startswith("es"):
        return 'ES'
    if loc and not loc.startswith("en"):
        return 'EN'
    langs = os.environ.get("LANGUAGE", "").split(":") + [os.environ.get("LANG", "")]
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Control Panel\International\User Profile") as key:
                langs += winreg.QueryValueEx(key, "Languages")[0]
        except OSError:
            pass
    return 'ES' if any(x.lower().startswith("es") for x in langs) else 'EN'


def offer(context):
    """Called while the sidebar tab is drawn; the tour itself starts a moment later."""
    global _queued
    if _queued or S.tour or bpy.app.background or seen():
        return
    _queued = True
    area = context.area.as_pointer()
    bpy.app.timers.register(lambda: _start(area), first_interval=0.3)


def _start(area_ptr):
    global _queued
    _queued = False
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.as_pointer() == area_ptr and area.type == 'VIEW_3D':
                region = next(r for r in area.regions if r.type == 'WINDOW')
                with bpy.context.temp_override(window=win, area=area, region=region):
                    bpy.ops.dekiflow.tour('INVOKE_DEFAULT')
    return None


# ---------------------------------------------------------------------- layout

def parts(region):
    """-> unit, card, picture and buttons {name: rect}; shrinks to fit small views."""
    left, right = draw.tool_overlap(region), draw.panel_overlap(region)
    room = region.width - left - right
    u = min(draw.scale(), room / 500, region.height / 420)
    w, h = 470 * u, 372 * u
    x0 = left + (room - w) / 2
    y0 = (region.height - h) / 2
    card = (x0, y0, x0 + w, y0 + h)
    pic = (x0 + 14 * u, y0 + 172 * u, x0 + w - 14 * u, y0 + h - 14 * u)
    by, bh = y0 + 16 * u, 30 * u
    btn = {'next': (x0 + w - 126 * u, by, x0 + w - 18 * u, by + bh),
           'back': (x0 + w - 222 * u, by, x0 + w - 134 * u, by + bh),
           'skip': (x0 + 18 * u, by, x0 + 90 * u, by + bh),
           'lang': (x0 + w - 74 * u, y0 + h - 42 * u, x0 + w - 24 * u, y0 + h - 22 * u)}
    if S.tour['page'] == 0:
        del btn['back']
    if S.tour['page'] == len(PAGES['ES']) - 1:
        del btn['skip']
    return u, card, pic, btn


def over(region, x, y):
    """Is this point on the card? The path editor asks before it takes a click."""
    if not S.tour or S.tour['region'] != region.as_pointer():
        return False
    c = parts(region)[1]
    return c[0] <= x <= c[2] and c[1] <= y <= c[3]


# -------------------------------------------------------------------- pictures

def _curve(p, n=121):
    u = np.linspace(0, 1, n)[:, None]
    p = [np.array(q, float) for q in p]
    return core.bez(*p, u)


def _path(sh, pts, tcol, u, width=3.4):
    c = np.ones((len(pts), 4))
    c[:, :3] = tcol
    for w, a in ((width * 3.6, 0.12), (width, 1)):
        k = c.copy()
        k[:, 3] = a
        sh.line(pts, w * u, k)


def _along(pts, k):
    """Point at a fraction of the length."""
    d = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
    d /= d[-1]
    k = np.asarray(k, float)
    return np.stack((np.interp(k, d, pts[:, 0]), np.interp(k, d, pts[:, 1])), -1)


def _timed(sh, pts, ease, u, dots=22, phase=None):
    """Path coloured by the speed an ease gives it, with one dot per frame."""
    ex, ey = core.ease_xy(ease)
    slope = np.gradient(ey) / np.maximum(np.gradient(ex), 1e-3)
    d = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
    _path(sh, pts, draw.speed_colors(np.interp(d / d[-1], ey, slope), 1.0), u)
    sh.circles(_along(pts, np.interp(np.linspace(0, 1, dots), ex, ey)), 2.3 * u, (1, 1, 1, 0.95),
               12)
    if phase is not None:
        p = _along(pts, np.interp([phase], ex, ey))
        sh.circles(p, 12 * u, (1, 1, 1, 0.18), 24)
        sh.circles(p, 6 * u, (1, 1, 1, 1), 20)


def _key(sh, p, u, hot=False):
    if hot:
        sh.circles([p], 14 * u, (1, 0.75, 0.25, 0.3), 24)
    sh.diamonds([p], 9.5 * u, (0.05, 0.05, 0.07, 0.9))
    sh.diamonds([p], 8 * u, draw.KEY_SEL if hot else draw.KEY)


def _cursor(sh, p, u):
    x, y = p
    pts = np.array(((0, 0), (0, -17), (12, -12)), float) * u
    sh.polygon(pts + (x + 1.5 * u, y - 1.5 * u), (0, 0, 0, 0.6))
    sh.polygon(pts + (x, y), (1, 1, 1, 1))


def _picture(sh, name, r, t, u):
    """Draws one looping illustration; returns text to put on top."""
    x0, y0, x1, y1 = r
    w, h = x1 - x0, y1 - y0

    def P(x, y):
        return (x0 + x * w, y0 + y * h)
    wave = 0.5 - 0.5 * math.cos(t * 1.7)
    labels = []
    if name in {'hello', 'see', 'start'}:
        pts = _curve((P(.1, .25), P(.3, 1.15), P(.6, -.25), P(.88, .7)))
        _timed(sh, pts, (.6, 0, .35, 1), u, 26, (t * 0.38) % 1)
        _key(sh, pts[0], u)
        _key(sh, pts[-1], u)
        if name == 'see':
            n = 60
            bar = np.stack((np.linspace(x0 + w * .3, x0 + w * .7, n), np.full(n, y0 + 16 * u)), 1)
            c = np.ones((n, 4))
            c[:, :3] = draw.speed_colors(np.linspace(0, 2, n), 1.0)
            sh.line(bar, 5 * u, c)
        elif name == 'start':
            hot = math.sin(t * 4) > 0
            sh.rect(*P(.36, .08), *P(.64, .29), (0.72, 0.2, 0.3, 1) if hot else (.3, .32, .38, 1),
                    5 * u)
            labels.append((*P(.5, .155), "Edit Path", 11, draw.TEXT))
            _cursor(sh, P(.6, .17), u)
    elif name == 'shape':
        mid = np.array(P(.5, .3 + .45 * wave))
        hx = np.array((w * .13, 0))
        a = _curve((P(.1, .25), P(.22, .25), mid - hx, mid))
        b = _curve((mid, mid + hx, P(.78, .25), P(.9, .25)))
        _path(sh, np.concatenate((a, b[1:])), draw.speed_colors([1.0], 1.0)[0], u)
        for q, c in ((mid - hx, draw.H_IN), (mid + hx, draw.H_OUT)):
            sh.line((mid, q), 1.5 * u, (*c[:3], .8))
            sh.circles([q], 5 * u, c)
        for q in (a[0], b[-1]):
            _key(sh, q, u)
        _key(sh, mid, u, True)
        _cursor(sh, mid + np.array((3, -3)) * u, u)
    elif name == 'speed':
        pts = _curve((P(.1, .3), P(.35, .3), P(.65, .3), P(.9, .3)))
        v = 0.25 + 1.6 * wave
        x = np.linspace(0, 1, len(pts))
        col = draw.speed_colors(1 + (v - 1) * np.exp(-((x - .5) / .2) ** 2), 1.0)
        _path(sh, pts, col, u)
        for q in (pts[0], pts[-1]):
            _key(sh, q, u)
        _key(sh, P(.5, .3), u, True)
        cx, cy = P(.5, .52 + .2 * wave)
        sh.line((P(.5, .3), (cx, cy)), 1.2 * u, (1, 1, 1, .25))
        sh.rect(cx - 36 * u, cy, cx + 36 * u, cy + 22 * u, ACCENT, 6 * u)
        labels.append((cx, cy + 7 * u, f"{v * 4:.1f} m/s", 11, DARK))
        _cursor(sh, (cx + 24 * u, cy + 8 * u), u)
    elif name == 'timing':
        pts = _curve((P(.08, .25), P(.2, 1.05), P(.45, 1.05), P(.6, .25)))
        e = (.15 + .6 * wave, 0, .35 + .55 * wave, 1 - .6 * wave)
        _timed(sh, pts, e, u, 20)
        ex, ey = core.ease_xy(e)
        hot = _along(pts, np.interp([10 / 19], ex, ey))[0]
        sh.circles([hot], 10 * u, (1, 1, 1, .3), 20)
        sh.circles([hot], 5.5 * u, ACCENT, 20)
        _key(sh, pts[0], u)
        _key(sh, pts[-1], u)
        _cursor(sh, hot + np.array((3, -3)) * u, u)
        bx0, by0 = P(.72, .2)
        s = min(w * .2, h * .6)
        sh.rect(bx0, by0, bx0 + s, by0 + s, (1, 1, 1, .06), 4 * u)
        sh.line(np.stack((bx0 + ex * s, by0 + ey * s), 1), 2.6 * u, ACCENT)
    elif name == 'tools':
        f = (t * .45) % 1
        ground = y0 + .2 * h
        sh.line((P(.06, .15), P(.94, .15)), 1.5 * u, (1, 1, 1, .2))
        arcs = ((.08, .42, .66), (.42, .7, .4), (.7, .9, .2))   # start, end, height
        total = sum(math.sqrt(a[2]) for a in arcs)
        start = 0.0
        for a, b, top in arcs:                       # hang time follows sqrt(height)
            span = math.sqrt(top) / total
            k = np.linspace(0, 1, 40)
            pts = np.stack((x0 + (a + (b - a) * k) * w, ground + 4 * k * (1 - k) * top * h), 1)
            v = np.hypot((b - a) * w / h * .5, 4 * top * (1 - 2 * k) * .5) / math.sqrt(top)
            _path(sh, pts, draw.speed_colors(v, .95), u, 2.6)
            for g in np.arange(0, 1, 1 / 12):
                if start <= g < start + span:
                    q = (g - start) / span
                    age = (f - g) % 1
                    sh.circles([(x0 + (a + (b - a) * q) * w,
                                 ground + 4 * q * (1 - q) * top * h)], 9 * u,
                               (*draw.speed_colors([abs(1 - 2 * q) * 1.8], 1)[0],
                                .34 * (1 - age)), 20)
            if start <= f < start + span:
                q = (f - start) / span
                sh.circles([(x0 + (a + (b - a) * q) * w, ground + 4 * q * (1 - q) * top * h)],
                           9 * u, (1, 1, 1, 1), 24)
            start += span
    return labels


# --------------------------------------------------------------------- drawing

def draw_card():
    region = bpy.context.region
    if not S.tour or region is None or S.tour['region'] != region.as_pointer():
        return
    import gpu
    st, lang = S.tour, S.tour['lang']
    u, card, pic, btn = parts(region)
    k = u / max(draw.scale(), 1e-6)                    # text() applies the UI scale itself
    kind, title, lines = PAGES[lang][st['page']]
    back, nxt, start, skip = WORDS[lang]
    last = st['page'] == len(PAGES[lang]) - 1
    sh = draw.Shapes()
    x0, y0, x1, y1 = card
    sh.rect(x0 - 5 * u, y0 - 8 * u, x1 + 5 * u, y1 + 3 * u, (0, 0, 0, 0.28), 16 * u)
    sh.rect(*card, (0.10, 0.108, 0.14, 0.985), 12 * u)
    sh.rect(*pic, (0.055, 0.06, 0.085, 1), 8 * u)
    labels = _picture(sh, kind, pic, time.monotonic() - st['t0'], u)
    for i in range(len(PAGES[lang])):                  # progress
        cx = x0 + 110 * u + i * 13 * u
        on = i == st['page']
        sh.circles([(cx, y0 + 31 * u)], (4 if on else 2.8) * u,
                   ACCENT if on else (1, 1, 1, .25), 14)
    for name, r in btn.items():
        hot = st['hover'] == name
        if name == 'next':
            sh.rect(*r, (1, .82, .45, 1) if hot else ACCENT, 7 * u)
        elif name != 'skip':
            sh.rect(*r, (1, 1, 1, .2 if hot else .1), 7 * u)
    sh.flush()

    def mid(r, s, size, col):
        draw.text((r[0] + r[2]) / 2, (r[1] + r[3]) / 2 - size * u * .34, s, size * k, col,
                  'CENTER')
    for x, y, s, size, col in labels:
        draw.text(x, y, s, size * k, col, 'CENTER')
    draw.text(x0 + 20 * u, y0 + 143 * u, title, 17 * k)
    for i, s in enumerate(lines):
        draw.text(x0 + 20 * u, y0 + (117 - 21 * i) * u, s, 12.5 * k, (.76, .78, .84, 1))
    mid(btn['next'], start if last else nxt, 12.5, DARK)
    if 'back' in btn:
        mid(btn['back'], back, 12.5, draw.TEXT)
    if 'skip' in btn:
        mid(btn['skip'], skip, 12, draw.TEXT if st['hover'] == 'skip' else draw.MUTED)
    mid(btn['lang'], "EN" if lang == 'ES' else "ES", 10.5, draw.TEXT)
    gpu.state.blend_set('NONE')


# -------------------------------------------------------------------- operator

class DEKIFLOW_OT_tour(bpy.types.Operator):
    bl_idname = "dekiflow.tour"
    bl_label = "Dekiflow Tour"
    bl_description = "Show the short welcome tour again"

    def invoke(self, context, _event):
        if S.tour:
            return {'CANCELLED'}
        area = context.area
        if area is None or area.type != 'VIEW_3D':
            return {'CANCELLED'}
        region = next(r for r in area.regions if r.type == 'WINDOW')
        S.tour = {'page': 0, 'hover': None, 'lang': language(), 't0': time.monotonic(),
                  'region': region.as_pointer()}
        self.tour = S.tour
        self.timer = context.window_manager.event_timer_add(1 / 30, window=context.window)
        context.window_manager.modal_handler_add(self)
        redraw()
        return {'RUNNING_MODAL'}

    def find(self, context):
        for area in context.window.screen.areas:
            for r in area.regions:
                if r.as_pointer() == S.tour['region']:
                    return area, r
        return None, None

    def close(self, context, done=True):
        context.window_manager.event_timer_remove(self.timer)
        S.tour = None
        if done:
            mark_seen()
        redraw()
        return {'FINISHED'}

    def cancel(self, context):
        context.window_manager.event_timer_remove(self.timer)
        S.tour = None

    def modal(self, context, event):
        if S.tour is not self.tour:                    # reset underneath us
            context.window_manager.event_timer_remove(self.timer)
            return {'CANCELLED', 'PASS_THROUGH'}
        area, region = self.find(context)
        if region is None:                             # workspace changed: offer it again later
            return self.close(context, done=False) | {'PASS_THROUGH'}
        if event.type == 'TIMER':
            area.tag_redraw()
            return {'PASS_THROUGH'}
        x, y = event.mouse_x - region.x, event.mouse_y - region.y
        inside = over(region, x, y)
        btn = parts(region)[3]
        S.tour['hover'] = next((n for n, r in btn.items()
                                if r[0] <= x <= r[2] and r[1] <= y <= r[3]), None)
        if not inside:                                 # Blender stays usable around the card
            return {'PASS_THROUGH'}
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            return {'PASS_THROUGH'}
        if event.value in {'PRESS', 'DOUBLE_CLICK'}:
            act = {'RIGHT_ARROW': 'next', 'RET': 'next', 'NUMPAD_ENTER': 'next',
                   'LEFT_ARROW': 'back', 'ESC': 'skip',
                   'LEFTMOUSE': S.tour['hover']}.get(event.type)
            if act == 'skip':
                return self.close(context)
            if act == 'lang':
                S.tour['lang'] = 'EN' if S.tour['lang'] == 'ES' else 'ES'
            elif act:
                page = S.tour['page'] + (1 if act == 'next' else -1)
                if page >= len(PAGES['ES']):
                    return self.close(context)
                S.tour['page'], S.tour['t0'] = max(page, 0), time.monotonic()
        return {'RUNNING_MODAL'}
