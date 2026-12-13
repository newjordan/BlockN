# The Rainwrights

In a city built for the monsoon, the biggest roof is the public water supply. The stonemasons leave a channel through each tower. The potters work **outwards from the drain**. An open court, a crossing and a street can all grow from the same roof section.

![Helix Keep with rising gallery, four corner collectors and an open Norman gate](rainbell-keep.jpg)

This is an original fantasy building tradition. The plates show the generated geometry. Lighting, sky, water and reflections are studio scenery, not exported surfaces. The sections below come from the actual compiled members.

## River of Hanging Suns · `rainbell-aqueduct`

![Two tiers of arches carry a roofed ceramic watercourse between seven rain towers](rainbell-aqueduct.jpg)

The western tower feeds the river. The other towers fill their own public bowls. Follow the first drop through the hollow leader, past the scupper and over the bronze lip: instead of a bowl, a stop and two cheek pieces enclose the first trough. The masonry tables stay level; the potter takes the fall out of the beds. A separate pair of rails flanks the channel, and a folded wind screen hangs between split bows.

In the [88 m study](../examples/rainbell-aqueduct.json), **56 troughs fall 553.56 mm over 79.08 m**. The free end hangs over three scalloped catch bowls on a twisted cage. Their throats line up above the stilling pool. [Cut the bridge along the water line](rainbell-aqueduct-invert.svg). The construction report's `headrace` records measured `run_m`, `fall_m`, `grade_mm_per_m` and a station table `invert_x_y_m`, taken from the built corners. This checks geometry, not flow rate, capacity or structural safety.

Seven lower spans carry fourteen upper ones. Each has two elliptical ribs, each rib a different run of wedges either side of a central key. A hanging wheel of bronze and glass marks every lower key. Widen the valley and the mason adds two full lower bays at a time, keeping a clear middle span. Change `grade` without moving a pier. The checks compare adjoining troughs and banks, look for obstructions, measure the spring bearings and check the rings and drop eyes after edits.

```sh
python -m blockn build examples/rainbell-aqueduct.json --bundle builds/river
python -m blockn make rainbell-aqueduct --width 104 --param grade=4.5 --variant firelily --seed 88 --out builds/dawn.glb
python -m blockn section rainbell-aqueduct --seed 12 --param grade=7 --param petals=10 --param twist=0.24 --axis z --at 1.13 --out builds/arches.svg
```

## The four civic plans

| [Temple of the First Drop](../examples/rainbell-temple.json) | [Cloudbreak Castle](../examples/rainbell-castle.json) |
|---|---|
| ![Two lotus colonnades](rainbell-temple.jpg) | ![Fortified court and high cistern hall](rainbell-castle.jpg) |
| Two rings gain columns in fours, leaving the cardinal passages open. The tiler cuts the sweep around the last spoke as well as along each fold. | Five runs of curtain join four watch towers and a working gate chamber. A joist raft bridges the great hall to carry the high collector. |
| **[Choir of Storms](../examples/rainbell-cathedral.json)** | **[Wellgreen Village](../examples/rainbell-village.json)** |
| ![Paired belfries, stained glass and ribbed nave](rainbell-cathedral.jpg) | ![Four gable streets enclosing a rain green](rainbell-village.jpg) |
| A paired frame at each nave station carries the pitched vault. In between come choir stalls, leaded glass and aisle roofs. The procession ends at an open apse. | Two long streets take the corners. Two shorter rows leave the entrance free. The [measured floor plan](rainbell-village-plan.svg) shows 15 doorways, storey posts and loft stairs. |

```sh
python -m blockn build examples/rainbell-temple.json --bundle builds/lotus
python -m blockn build examples/rainbell-castle.json --bundle builds/cloudbreak
python -m blockn build examples/rainbell-cathedral.json --bundle builds/choir
python -m blockn build examples/rainbell-village.json --bundle builds/wellgreen
python scripts/fantasy_atlas.py builds/civic --products rainbell-temple rainbell-castle rainbell-cathedral rainbell-village rainbell-aqueduct --count 5 --drawings
```

## Build the original four studies

From a checkout with BlockN installed:

```sh
python -m blockn build examples/rainbell-keep.json --bundle builds/helix
python -m blockn make rainbell-palace --variant kingfisher --seed 1 --bundle builds/palace
python -m blockn make rainbell-crossing --variant firelily --seed 4 --bundle builds/crossing
python -m blockn make rainbell-harbour --variant kingfisher --seed 70 --bundle builds/harbour
```

| Study | Members | Collectors | Folded tiles | Moulds¹ | Catchment² |
|---|---:|---:|---:|---:|---:|
| River of Hanging Suns | 13,461 | 7 | 1,196 | 142 | 244.21 m² |
| Temple of the First Drop | 5,398 | 1 | 768 | 64 | 228.89 m² |
| Cloudbreak Castle | 10,412 | 5 | 888 | 134 | 270.17 m² |
| Choir of Storms | 10,614 | 3 | 2,304 | 204 | 192.61 m² |
| Wellgreen Village | 11,254 | 1 | 448 | 56 | 158.81 m² |
| [Helix Keep](../examples/rainbell-keep.json) | 15,394 | 5 | 2,032 | 224 | 402.57 m² |
| Rainbell Palace | 10,272 | 5 | 1,760 | 200 | 485.53 m² |
| Firelily Crossing | 3,766 | 6 | 576 | 96 | 195.50 m² |
| Kingfisher Harbour | 8,591 | 2 | 540 | 54 | 80.43 m² |

¹ Number of distinct tile templates, counted separately at each collector. ² Gross horizontal area of the folded tiles, excluding the hole in the middle. A millimetre of rain on a square metre corresponds to a litre **before** any losses. This is neither a hydraulic simulation nor an assessment of structural safety.

[The three waterfront studies](../examples/rainwright.json) can also be built side by side with `python -m blockn agent build examples/rainwright.json --output builds/waterfront`. Use a new output directory. The keep is separate so the series stays below the 30,000-member batch limit.

## Helix Keep · `rainbell-keep`

The gate reuses the Norman gatehouse workshop, including the carved arch and boarded chamber. The civic passage stays open. Each bay of the great drum is laid on the flat, leaving a full-size arch and two upper lights. Every stone is then mitred through the wall thickness so the ends meet on radial planes. The lozenge frieze is laid from a centre tile and four triangular cuts per repeat.

The shell gains four facets at a time. The stair starts east or west of the gate, winds around the outside and **replaces** one parapet bay with a level landing. The mason cuts radial treads, the carpenter packs two notched strings beneath each one and the columns carry paired curved bearers. A second colonnade supports the inside edge of the gallery. The checks compare actual tread joints, measure the rise and narrow going, check the bearings down to the pavement, and sweep the walking lane for obstructions.

![Section through drum, gallery, spiral flights and hollow leader](rainbell-keep-section.svg)

## Rainbell Palace · `rainbell-palace`

![Palace on an arcaded platform, with side halls and a ring of columns](rainbell-palace.jpg)

Three banks of vaulted masonry carry the terrace. A clear line of flags runs up to an open colonnade. The two halls have their own folded eaves, king posts, purlins and benches. The central roof is taller and wider than the corner roofs. Bigger bells get more bands and more strips per petal, so a long valley is never one giant panel.

[Follow the section from the throat to the basin](rainbell-palace-section.svg). The valley knees carry alternate ribs; each pair of knees forks up to the high rib between them. The lantern hangs above the opening. Staggered rings enclose the downpipe. At its foot two jambs leave a gap for the sloping bronze spillway. A second vessel, built from a floor and separate rim pieces, receives the fall.

## Firelily Crossing · `rainbell-crossing`

![Firelily Crossing at night](rainbell-crossing.jpg)

The crossing grows from three to five to seven clear spans, keeping an opening at the centre. The collector piers alternate sides. Bow segments meet at the feet of the deck posts. Four longitudinal beams carry each run of transverse boards. Both flights have to reach the same unobstructed path, including the joints between boards and landings.

## Kingfisher Harbour · `rainbell-harbour`

![Two market streets facing a canal with lantern courts and bridges](rainbell-harbour.jpg)

The surveyor reserves a stair apron, then fits as many whole 7 m frontages as possible on each bank. Two lots become rain courts. Every other lot gets a framed shop with its door facing the canal. Some shops gain a loft; the stairwell cuts through the ties **and** the boards. The bridges set the breaks in the riverside rails. The checks trace both streets, cross to the opposite bank, inspect thresholds and check the stairwells.

[Measured plan at Y = 4.46 m](rainbell-harbour-plan.svg)

## Set out another building

All dimensions are in metres, in **width × height × depth** order. Keep the depth/width ratio within the listed interval as well as the individual limits.

| Product | Default | Width | Height | Depth | Extra controls |
|---|---|---|---|---|---|
| `rainbell-aqueduct` | 88 × 38 × 19 | 62–104 | 32–44 | 18–22 | `grade` 3–10 mm/m, maximum pier pitch 13 m |
| `rainbell-temple` | 35 × 32 × 38 | 30–42 | 28–39 | 34–46 | two concentric orders |
| `rainbell-castle` | 44 × 39 × 42 | 38–50 | 34–45 | 38–48 | adaptive hall bays |
| `rainbell-cathedral` | 32 × 39 × 50 | 29–36 | 34–44 | 44–58 | maximum nave pitch 4.48 m |
| `rainbell-village` | 44 × 23 × 43 | 38–52 | 19–28 | 37–51 | whole plots |
| `rainbell-keep` | 40 × 36 × 42 | 36–46 | 32–42 | 36–53 | depth/width 1–1.17; `hand=east` or `west` |
| `rainbell-palace` | 36 × 32 × 34 | 30–42 | 27–38 | 29–42 | depth/width 0.84–1.14 |
| `rainbell-crossing` | 48 × 19 × 16 | 38–62 | 16–23 | 14–18 | maximum pier pitch 9 m |
| `rainbell-harbour` | 40 × 21 × 39 | 36–44 | 18–25 | 32–52 | `bridges=1`, `2` or `3` |

- `--variant kingfisher` or `firelily` changes the glaze, timber and curvature. Firelily has a shallower curl.
- `--param petals=10` sets the main divisions to 6, 8, 10 or 12. Secondary crowns lose two, down to six. `--param twist=-0.25` turns the rim by a quarter **of a petal**, not a quarter circle. Range: −0.35 to +0.35.
- `--seed` controls local choices. Pin a variant and the dimensions and use `--param variation=0` for canonical proportions. `--randomize` also samples the dimensions and controls. Explicit `--param` values override only their matching sampled keys.
- `--detail concept`, `standard` or `presentation` changes subdivision. `python -m blockn describe rainbell-keep` prints the registered rules.

```sh
python -m blockn roll rainbell-keep --seed 321 > next.json
python -m blockn build next.json --out builds/next.glb
python -m blockn make rainbell-harbour --randomize --seed 22 --param bridges=3 --out builds/tide.glb
```

## Inspect the work

`section` cuts through the compiled triangles, not bounding boxes. It works on other BlockN products too. The axis is the plane normal, Y is up, and `--at` is a world coordinate, defaulting to the midplane. A cut on a shared bed shows the positive-side stone once. Strong lines are the cut solids. The pale underlay shows what is behind the cut; omit it with `--cut-only` for pure vector geometry. Open the SVG directly and hover a member for its ID, role and substance.

```sh
python -m blockn section rainbell-keep --variant kingfisher --seed 13 --param hand=east --param twist=0.23 --param petals=10 --axis z --at -0.3 --out builds/keep.svg
python -m blockn section rainbell-palace --seed 1 --axis x --at 0 --out builds/palace.svg
python -m blockn section rainbell-harbour --seed 70 --axis y --at 4.46 --out builds/quay.svg
python -m blockn section norman-shell-keep --seed 13 --axis x --at 0 --out builds/shell.svg
python scripts/rainwright_sheet.py builds/helix.construction.json builds/court.svg --collector court
```

A bundle's `.construction.json` includes `catchments` and `kiln.templates`. Each template stores eight corner coordinates in millimetres relative to the first inner top corner. The local X axis follows the horizontal projection of the inner edge; Y stays vertical. Only translation and yaw are removed. Matching requires the same eight corners to 0.1 mm, material and glaze. `placements` lists `[course, strip, primitive_id]` so a tile can be found again in the mesh. `flat_mm` unfolds the two top triangles around their common diagonal. The signed fold and the dotted starting point distinguish opposite cuts. These are surface studies, without manufacturing allowances.

[The keep's central collector: 1,200 pieces from 120 moulds](rainbell-kiln.svg)

## Browse actual builds

```sh
python scripts/fantasy_atlas.py builds/atlas --seed 321 --count 6 --drawings
```

Open `builds/atlas/index.html` locally. Each entry links a replayable recipe. `--drawings` adds a measured plan or section and, for Rainwright buildings, the largest collector's cutting sheet. Failed builds are recorded in `failures.json` rather than shown as accepted designs. For an interactive run use `--studio --minutes 30` instead of `--count 6`. Refresh the index to see new entries. An empty file named `rainbell-keep-431` in `inbox/` gives that seed priority; a `STOP` file in the atlas directory ends the run after the current plate. Start each run in an empty directory.
