<div align="center">

# Dekiflow

**Shape motion and timing right on the path, in Blender's 3D viewport.**

[![Release](https://img.shields.io/github/v/release/itsdekii/dekiflow?color=ffb742&label=download)](https://github.com/itsdekii/dekiflow/releases/latest)
![Blender](https://img.shields.io/badge/Blender-4.2%2B-e87d0d?logo=blender&logoColor=white)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-4c8eda)](LICENSE)

[**Download**](https://github.com/itsdekii/dekiflow/releases/latest) · [Controls](#controls) · [Tools](#tools) · [Leer en español](README.es.md)

<img src="docs/demo.gif" alt="Sliding frame dots along a bouncing ball's path: the speed colors change while the path keeps its shape" width="820">

</div>

Dekiflow draws the motion of your object as a path you can grab. Drag a key, a handle, a single frame or the speed itself, and Blender's F-curves follow live. It only writes regular keyframes, so your animation plays the same without the add-on.

## Install

1. Download `dekiflow-x.y.z.zip` from the [latest release](https://github.com/itsdekii/dekiflow/releases/latest). Do not unzip it.
2. In Blender, open **Edit > Preferences > Get Extensions**, click the arrow in the top right and choose **Install from Disk**.
3. Select something with Location or Rotation keys, press **N**, open the **Dekiflow** tab and click **Edit Path**.

A short tour opens the first time, in English or Spanish. The **?** button in the panel shows it again.

<img src="docs/tour.png" alt="The welcome tour card in the viewport" width="560">

## What you can do

| | |
|---|---|
| **See the speed**<br>Blue is slow, green is the average of the path, red is fast. Each dot is one frame, every key shows its m/s, and a live graph sits in the corner.<br><img src="docs/speed.png" alt="A path colored by speed with its speed graph" width="400"> | **Ease Pad**<br>Press `E` and shape the timing of the selected keys on a curve inside the viewport.<br><img src="docs/ease-pad.png" alt="The Ease Pad and speed graph over a bouncing ball" width="400"> |
| **Timing menu**<br>Right-click any stretch of the path to ease it, even it out or turn it into a gravity arc.<br><img src="docs/timing-menu.png" alt="Pie menu with timing options over the path" width="400"> | **Rigs too**<br>Edit pose bones, see speed-colored ghosts of the character, and trace the real arc of FK bones.<br><img src="docs/rig.png" alt="Ghosts and a traced arc on an armature" width="400"> |

## Controls

While **Edit Path** is on. The bar at the bottom of the viewport always shows what the mouse can do.

| On | Do this |
|---|---|
| **Speed label** | Drag up or down: faster or slower · `Shift`: fine · `Alt`+drag: outgoing side only · `Ctrl`+click: stop there · double-click: type m/s |
| **Key** (diamond) | Drag: move · wheel: shift in time (`Shift`: 5 frames) · `Shift`+click: add to selection · double-click: go to frame |
| **X / Y / Z arrows** | Move the selected key along one axis |
| **Handle** (both ends and selected keys) | Drag: bend the path and set its speed · `Alt`+drag: one side only |
| **Frame dot** | Drag along the path: retime that frame, same shape · `Ctrl`+click: add a key · double-click: go to frame |
| **Path** | Right-click: timing menu · `Ctrl`+click: add a key |
| **Empty space** | Drag: box select · click another animated object: switch to it |
| **Speed graph** | Drag: scrub |
| **Keyboard** | `G` `R` `S` with `X` `Y` `Z` and numbers · `A` all · `X` delete · `E` Ease Pad · `Q` position / rotation · `Esc` finish |

## Tools

- **Even Speed** retimes the selected keys to one steady speed without changing the path.
- **Soft Stop** slows down at each selected key and starts again gently.
- **Gravity Arc** turns a stretch into a true ballistic arc for jumps, throws and bounces.
- **Ease library** has 34 eases, including Bounce and Elastic, plus your own presets. *Extra Keys for Precision* follows an ease closely on curved paths by adding two keys per stretch.
- **Face Travel Direction** points the object where it is going, can bank into turns, and realigns when you edit the path. Click again to get the original rotation back.
- **Speed Ghosts** draw copies along the path, colored by speed. They are never rendered.
- **Hide While Playing** (in Display) clears the view during playback and brings the path back when it stops.
- **Trace Other Bones** shows the real arc of bones without Location keys. View only.

The ease library is also in the sidebar of the Graph Editor, where it works on any curve.

## Good to know

- With several things selected, only the active one is shown and edited. Pick **All Selected** at the top of the panel to work on them together.
- Dekiflow edits **Location** and **Rotation** keys (Euler and Quaternion, not Axis Angle). A rotation is shown as the arc of the tip, without handles, and speeds are in °/s. Gravity Arc is for positions only. Constraints and IK are not solved for you.
- **Update Rig Ghosts** steps through the frame range, so poses you have not keyed are lost, just like when you change frame. While rig ghosts or traces are showing, this also happens after each edit unless you turn off **Update After Edits**.
- If the parent is animated, the path is drawn relative to where the parent is on the current frame.
- Written for Blender 4.2 and newer; tested so far on Blender 5.3.1 for Windows. Reports from other versions are welcome in [Issues](https://github.com/itsdekii/dekiflow/issues).

## How it keeps the shape

A stretch between two keys is a cubic Bézier in time and space. When the three location channels share the same handle times, *where* the path goes and *when* the object gets there become independent. Moving only the handle times changes the speed and leaves the path as it was.

## Development

```sh
# Check the curve maths (no window needed)
blender -b --factory-startup --python-exit-code 1 --python tests/test_core.py

# Build the installable zip
blender --command extension build --source-dir dekiflow
```

| File | Role |
|---|---|
| [`core.py`](dekiflow/core.py) | Curve maths, no UI |
| [`edit.py`](dekiflow/edit.py) | The viewport editor |
| [`draw.py`](dekiflow/draw.py) | Overlay drawing |
| [`ghosts.py`](dekiflow/ghosts.py) | Speed ghosts and traces |
| [`ops.py`](dekiflow/ops.py), [`ui.py`](dekiflow/ui.py) | Tools and panels |
| [`easing.py`](dekiflow/easing.py), [`tour.py`](dekiflow/tour.py) | Ease library and welcome tour |

## License

[GPL-3.0-or-later](LICENSE). Anything you animate with Dekiflow is yours.
