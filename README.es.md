<div align="center">

# Dekiflow

**Dale forma al movimiento y al timing sobre el recorrido, en el viewport 3D de Blender.**

[**Descargar**](https://github.com/itsdekii/dekiflow/releases/latest) · [Controles](#controles) · [Herramientas](#herramientas) · [Read in English](README.md)

<img src="docs/demo.gif" alt="Puntos de frame deslizados por el recorrido de una pelota: cambian los colores de velocidad y la forma queda igual" width="820">

</div>

Dekiflow dibuja el movimiento de tu objeto como un recorrido que podés agarrar. Arrastrá una key, un handle, un frame o la velocidad misma, y las curvas de Blender se actualizan en vivo. Solo escribe keyframes normales: sin el addon, la animación se ve igual.

## Instalación

1. Descargá `dekiflow-x.y.z.zip` de la [última versión](https://github.com/itsdekii/dekiflow/releases/latest). No lo descomprimas.
2. En Blender, abrí **Edit > Preferences > Get Extensions**, hacé clic en la flecha de arriba a la derecha y elegí **Install from Disk**.
3. Seleccioná algo con keys de Location o Rotation, apretá **N**, abrí la pestaña **Dekiflow** y hacé clic en **Edit Path**.

La primera vez se abre un tutorial corto, en español o inglés. Para repetirlo, usá el botón **?** del panel.

## Controles

Con **Edit Path** activo. La barra de abajo del viewport siempre muestra qué hace el mouse.

| Sobre | Qué hacer |
|---|---|
| **Etiqueta m/s** | Arrastrar arriba o abajo: más rápido o más lento · `Shift`: fino · `Alt`+arrastrar: solo la salida · `Ctrl`+clic: frenar ahí · doble clic: escribir el valor |
| **Key** (rombo) | Arrastrar: mover · rueda: cambiar de frame (`Shift`: 5) · `Shift`+clic: sumar a la selección · doble clic: ir al frame |
| **Flechas X / Y / Z** | Mover la key seleccionada sobre un eje |
| **Handle** (las dos puntas y la key seleccionada) | Arrastrar: curva el recorrido y cambia la velocidad · `Alt`+arrastrar: un solo lado |
| **Punto de frame** | Arrastrar por el recorrido: cambia el timing, no la forma · `Ctrl`+clic: key nueva · doble clic: ir al frame |
| **Recorrido** | Clic derecho: menú de timing · `Ctrl`+clic: key nueva |
| **Vacío** | Arrastrar: selección por caja · clic en otro objeto animado: pasar a ese |
| **Gráfico de velocidad** | Arrastrar: mover el playhead |
| **Teclado** | `G` `R` `S` con `X` `Y` `Z` y números · `A` todo · `X` borrar · `E` Ease Pad · `Q` posición / rotación · `Esc` terminar |

## Herramientas

- **Even Speed**: velocidad pareja en las keys seleccionadas, sin cambiar la forma.
- **Soft Stop**: frena suavemente en cada key y vuelve a arrancar.
- **Gravity Arc**: convierte el tramo en una parábola física real, para saltos y rebotes.
- **Eases**: 34, con Bounce y Elastic, más tus presets. *Extra Keys for Precision* sigue el ease de cerca en curvas agregando dos keys por tramo.
- **Face Travel Direction**: orienta el objeto hacia donde va, puede inclinarlo en las curvas y se realinea cuando editás. Otro clic recupera la rotación original.
- **Speed Ghosts**: copias coloreadas por velocidad. Nunca salen en el render.
- **Hide While Playing** (en Display): oculta todo al reproducir y lo vuelve a mostrar al parar.
- **Trace Other Bones**: muestra el arco real de huesos sin keys de Location. Solo lectura.

## Para tener en cuenta

- Con varias cosas seleccionadas, se muestra y edita solo la activa. Elegí **All Selected** arriba del panel para trabajar con todas juntas.
- Se editan keys de **Location** y **Rotation** (Euler y Quaternion, no Axis Angle). La rotación se ve como el arco de la punta, sin handles, y su velocidad va en °/s. Gravity Arc es solo para posición. Constraints e IK no se resuelven.
- **Update Rig Ghosts** recorre los frames: se pierden las poses sin keyframe, igual que al cambiar de frame. Mientras se vean ghosts de rig o trazos, también pasa después de cada edición; se apaga en **Update After Edits**.
- Si el padre está animado, el recorrido se dibuja según su posición en el frame actual.
- Hecho para Blender 4.2 en adelante; probado por ahora en Blender 5.3.1 para Windows. Si usás otra versión, contá cómo te fue en [Issues](https://github.com/itsdekii/dekiflow/issues).

## Licencia

[GPL-3.0-or-later](LICENSE). Todo lo que animes con Dekiflow es tuyo.
