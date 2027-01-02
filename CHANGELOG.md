# Changelog

## 1.3.0 - 2027-01-02

Edit rotations on the path, for objects and bones.

- Things that only rotate now show the arc of their tip. Drag its keys, frame dots and speed labels (in °/s); the Ease Pad, the timing menu, Even Speed and Soft Stop work too
- Rotation arcs have no Bézier handles. To shape an arc, `Ctrl`+click it to add a key and drag that key
- `Q` switches between position and rotation. *Auto* in the panel shows the position if it moves, otherwise the rotation
- While rotating, `X` `Y` `Z` turn around the object's or bone's own axes. Locked rotation axes are respected
- *Arc Size* draws a larger arc, which makes small rotations easier to edit
- *Hide While Playing* (Display) hides everything during playback and brings it back when it stops. Off by default
- Fixed: Speed Ghosts of objects with both rotation and delta rotation were turned the wrong way

## 1.2.3 - 2027-01-01

Faster viewport, with the same look and the same controls.

- Playback, orbiting and moving the mouse only recalculate what changed
- Much faster with a key on every frame, such as motion capture, and with many bones selected
- Dragging and selecting keys is faster on long animations
- With more than 12 or so keys selected, handles stay close to the path instead of spreading out to avoid each other
- Speed Ghosts of very dense models show fewer copies

## 1.2.2 - 2026-12-31

- `Alt`+drag a handle or a speed label to change one side only, also with *Emulate 3 Button Mouse* turned on. Pressing `Alt` during the drag still works
- Handles between keys that sit close together on screen are magnified, so there is no need to zoom in

## 1.2.1 - 2026-12-30

- With several bones or objects selected, only the active one is shown and edited. Switch to *All Selected* at the top of the panel to work on them together
- Faster on rigs with many animated controls

## 1.2.0 - 2026-12-30

- The first and last key always show a handle, so you can bend the start and end of a path even where the object stands still
- Linear stretches show handles too

## 1.1.1 - 2026-12-30

First public release.

- Edit keys, handles, single frames and speed directly on the motion path
- Speed graph, Ease Pad and timing menu in the viewport
- Even Speed, Soft Stop, Gravity Arc and Face Travel Direction
- Speed Ghosts for objects and rigs, and traced arcs for FK bones
- 34 eases plus your own presets
- Welcome tour in English and Spanish
