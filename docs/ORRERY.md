# The Orrery Citadel

![Sunwheel in daylight and Twin Moons at dusk](orrery-citadel.jpg)

Two elevations from the same 36 × 40 × 24 m plot (width × height × depth). The pictures use the generated meshes with studio lighting, sky and ground added for the plate. The export is the architecture itself. This is an original fantasy building, not a reconstruction or a moving clock.

```sh
python -m blockn make orrery-citadel --variant sunwheel --seed 12 --param rays=12 --param phase=26 --bundle builds/sun
python -m blockn make orrery-citadel --variant twin-moons --seed 12 --param rays=12 --param phase=26 --bundle builds/moons
python -m blockn roll orrery-citadel --seed 35
```

## How the court is laid out

1. The [Norman gatehouse](castle-works.png) opens onto the central bay. Above the barrel vault, two wall plates carry cross joists and a boarded chamber. A pair or trio of glazed lights shares a projecting sill.
2. The bridge gains arches in pairs as the plot widens. An odd bay count keeps the centre open. The wheel stands on a saddle above that opening. The two flanking towers meet it at bronze bearings.
3. The wheel is measured to the **flat faces** of its stones. Both ashlar rings share the same cuts. The division count must provide a whole face at each compass point and a landing for each spoke. The mason cuts a raked cradle directly from the lower chords.
4. **Sunwheel** spans the opening with one rose of cut glass and cast ribs. **Twin Moons** fits two equal tangent wheels on a tilted diameter and two smaller companion wheels in the gaps. Phase turns the pattern in whole rim intervals, so the joinery still lands on a flat.
5. Each of six towers ends in a lantern with a suspended jewel. Outriggers carry the hip rafters. Slate courses follow either a swept or a swelling profile, capped by metal seams and a needle.

## Controls

| Control | Range or meaning |
| --- | --- |
| `--width`, `--height`, `--depth` | 30–44, 32–52, 20–36 m. Height/width must be 0.94–1.42; depth/width 0.56–0.95. |
| `--levels` | 2–4 window tiers on the tall towers |
| `--param rays=12` | 8, 10, 12, 14 or 16, per large rose |
| `--param phase=26` | −180° to 180°, snapped to the nearest rim division |
| `--param variation=0` | Canonical proportions for a fixed variant. Default 1 varies proportions, lights, petals and roof curvature by seed. |
| `--detail` | `concept`, `standard` or `presentation` |

The document records the realized phase, pivot, radius and stone count in `metadata.fantasy_rules.meridian`. The construction report counts members by trade. `rim_joints`, `ray_fit` and `wheel_seating` inspect the placed geometry alongside the castle's arch, window and floor checks. These detect assembly errors; they do not simulate loads or certify structural safety.
