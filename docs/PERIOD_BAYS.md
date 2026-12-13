# Five ways to span a bay

![Five equal frontages built from the generated members](period-bays.png)

A **bay** is the space between two supports. Widen a frontage and the architect fits more complete bays rather than stretching every stone. `arcade` leaves the ground open. `facade` uses the same supports and heads but can build recessed masonry and sills under the windows.

```sh
python -m blockn make arcade --variant andalusi --width 15 --height 5.2 --depth 1.26 --bays 5 --seed 3 --param rhythm=central --bundle builds/andalusi
python -m blockn make facade --variant victorian --width 21 --seed 42 --param rhythm=alternating --bundle builds/street
```

The plate uses the first command's dimensions, five bays, seed 3 and central rhythm for every row. Use `facade` with `mixed` openings for Romanesque and Victorian, `arcade` for the others. The perspective studies show the compiled geometry, with joints shaded for legibility.

| `--variant` | Support | What spans the opening | Skyline and relief |
|---|---|---|---|
| `egyptian` | Tapered sandstone drums, flaring bell capital | One continuous lintel with a seat at each end | Concave cavetto moulding |
| `romanesque` | Square pier, cushion capital | Two concentric round orders | Projecting corbel table |
| `andalusi` | Slender turned shaft | Horseshoe of alternating brick and marble wedges | Rectangular alfiz frame |
| `gothic` | Quatrefoil shaft | Two circular arcs meeting at a point, two orders | Gablets on the pier axes |
| `victorian` | Banded brick pier | Shallow segmental brick arch with contrasting key | Dark frieze with pale dentils |

These are design studies inspired by building traditions, not reconstructions. Select the construction system with `--variant`; each supplies its own physical materials and colours instead of the generic `--style` palette. The original variants and defaults remain available.

## Control the design

- Omit `--bays` to search for a complete layout close to the order's preferred pitch. Set `--bays 1` through `24` for an exact count. A layout that cannot fit returns an error, not a partial bay. Dimensions are metres; the study range is 3.2–9 m high and 0.30–1.50 m deep. Clear widths are 1.05–3.40 m; a lintel including both bearings cannot exceed 2.40 m.
- `--param rhythm=uniform` repeats a span; `central` widens the central bay or pair; `alternating` mirrors a sequence of wide and narrow spans from the ends. `auto` chooses by seed.
- `--param variation=0` fixes canonical proportions regardless of seed. At `1` (default) the seed varies pitch, support width, emphasis, curvature, sill and crown proportions. `--detail concept`, `standard` or `presentation` changes the stone cuts without moving the supports.
- On `facade`, `--openings mixed` leaves the central bay or pair open. `window` raises all sills; `door` or `arch` opens every bay to the ground. The selected order determines the head shape. A player profile raises the minimum door clearance when needed.

## Inspect or extend

`blockn describe arcade` lists controls. `blockn craft` lists each `baywork-…` tradition. The `.architecture.json` file records the solved axes, clear spans, sills, spring and crown elevations in `metadata.baywork`. The `.construction.json` lists actual placements in assembly order, including the spandrels after the spanning stones.

`core/architecture/baywork.py` solves the plan. `baymasonry.py` cuts the supports and each arch ring in pairs from the spring to a single key. The adjacent spandrels use the ring's own outer points. Both products share these cutters. To add an order, combine an existing support, head, crown, pitch, pier fraction and three substance/colour pairs in `ORDERS`, or add a new section to the relevant cutter. Test the section and damage cases in `tests/test_baywork.py`.

`craft.bays.*` checks inspect the authored members, not the saved plan: support continuity, seating and actual wedge joints, clear opening envelopes, backing beneath the cornice and connectivity to ground. These are geometric checks, not calculations of load capacity, thrust or safety.
