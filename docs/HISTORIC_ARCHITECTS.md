# Historic Architects

Fourteen architects extend BlockN beyond the classical and Gothic catalog. Each one
is a small rule system for one building tradition: it decides proportions,
members and openings from the tradition's own logic, and is then audited
against rules measured from the finished geometry.

| Architect | Products | Variants |
| --- | --- | --- |
| Castle | `norman-keep` | `square`, `round` |
| | `norman-shell-keep` | `shell` |
| | `norman-castle` | `square-towers`, `drum-towers` |
| Egyptian | `egyptian-temple` | `papyrus-bud`, `open-papyrus` |
| Mesoamerican | `mesoamerican-pyramid` | `talud-tablero`, `radial`, `maya-temple` |
| Pagoda | `japanese-pagoda` | `five-storey`, `three-storey` |
| Chinese | `chinese-hall` | `hip-roof`, `hip-and-gable` |
| | `chinese-palace-hall` | `double-hip-roof`, `double-hip-and-gable` |
| Dravidian | `dravidian-gopuram` | `rajagopuram`, `early-gopuram` |
| | `dravidian-vimana` | `kuta-vimana`, `shala-vimana` |
| Nordic Stave | `stave-church` | `borgund`, `single-nave` |
| | `stave-loft` | `loft-house`, `stabbur` |
| Sudano-Sahelian | `sahelian-mosque` | `djenne` |
| Imperial Inka | `inka-kancha` | `cusco-court` |
| Angkor Khmer | `khmer-temple-mountain` | `angkor-wat` |
| Swahili Coast | `swahili-courtyard-house` | `single-court`, `double-court` |
| Minangkabau | `minangkabau-rumah-gadang` | `bodi-caniago`, `koto-piliang` |
| Chacoan | `chacoan-great-house` | `single-kiva`, `paired-kivas` |
| Byzantine | `byzantine-church` | `four-column`, `two-column`, `five-dome`, `four-pier` |
| [Brutalism Studio](BRUTALISM_STUDIO.md) | `brutalist-civic-center`, `brutalist-housing`, `brutalist-arts-center`, `brutalist-portal-field` | Two variants per brief |

Nine more traditions (Mesopotamian ziggurat, Buddhist stupa, Muscovite church,
Great Zimbabwe, Lalibela, Art Deco tower, geodesic dome, Tibetan palace and
Mughal tomb) are written as [architecture sonnets](ARCHITECTURE_SONNETS.md):
historic architects whose open decisions are named lines that can be pinned,
read and dealt as variations.

```bash
python3 -m blockn describe norman-castle
python3 -m blockn make norman-keep --variant round --bundle builds/round-keep
python3 -m blockn make norman-castle --variant drum-towers --bays 2 --bundle builds/castle
python3 -m blockn make mesoamerican-pyramid --variant radial --bundle builds/calendar-pyramid
python3 -m blockn make egyptian-temple --variant open-papyrus --bundle builds/temple
python3 -m blockn make japanese-pagoda --variant three-storey --height 24 --bundle builds/pagoda
python3 -m blockn make chinese-palace-hall --bundle builds/palace-hall
python3 -m blockn make dravidian-gopuram --levels 11 --bundle builds/gopuram
python3 -m blockn make dravidian-vimana --variant shala-vimana --bundle builds/vimana
python3 -m blockn make stave-church --variant borgund --bundle builds/stave-church
python3 -m blockn make stave-loft --variant stabbur --bundle builds/stabbur
python3 -m blockn make sahelian-mosque --variant djenne --bays 5 --bundle builds/djenne
python3 -m blockn make inka-kancha --variant cusco-court --bays 2 --bundle builds/inka-kancha
python3 -m blockn make khmer-temple-mountain --variant angkor-wat --bays 4 --bundle builds/angkor
python3 -m blockn agent build examples/world-architecture.json --output builds/world
```

![Historic variants in the phosphor view](../public/historic/contact-sheet.png)

`python3 scripts/render_historic_sheet.py` redraws the sheet from real builds,
and refuses to draw one that is not a clean `pass`.

`python3 scripts/render_two_architects_demo.py` records the Chinese and
Dravidian architects building themselves into a 37-second vertical film with a
synthesized score, and `--posters` renders a still of each product. A build is
paced by the stages its architect laid its members in, so the columns of a hall
rise one after another instead of arriving in a single frame. Member counts and
quality results in the captions are read from the builds. Frames are rendered
offline at 30 fps into `builds/two-architects-demo/`, and the script measures
the finished file's loudness, sound sync and frame-to-frame change; that frame
rate is not an interactive-performance measurement.

`python3 scripts/render_blocks_showcase.py` renders the full BlockN vertical
launch showcase: a 107.5-second narrated 1080×1920 film combining the workbench's
perspective phosphor CAD language with weathered PBR studio renders from
`core/architecture/surfaces.py`. The Chinese and Dravidian architects assemble
in member order, materialize into weathered substances across emerald laser-scan
sweeps, open the Chinese roof to expose the bare softwood timber frame, and pin
3D world-tracked callouts and measured rule checks directly onto the finished
geometry. An eight-build weathered PBR reel highlights the broader 45-product,
20-architect catalog (including Persian, Victorian, Gothic, Castle, Pagoda, Maya,
and Settlement planners) and multi-format physics-ready exports, followed by live
parametric seed mutation and a 15-building randomized `agent series` batch grid
cascade before closing on the open-source model challenge. Narration and bespoke
score/SFX stems are generated with ElevenLabs (`--fetch-audio` requires
`ELEVENLABS_API_KEY`) and reused on subsequent renders; `--stills` renders single
review frames, and `--remix` remixes sound onto an existing picture. Output goes
to `builds/blocks-showcase/`.

In the desktop, pick the product in the form list and its tradition in the
style list. **Open roof** hides roof members so the spine wall, columns or
frame can be inspected; export always includes the whole building.

These are original compositions built from each tradition's rules. They are
not replicas of named monuments, and the monuments mentioned below are the
places a rule can be seen, not measured sources. Dimensions are metres.
Width, height and depth describe the whole composition; a banner mast or
flagstaff may stand a little above the stated height.

## How masonry is built

An ashlar wall is built as a facing laid in running bond, in
stones no taller than 0.8 m and no longer than 1.6 m, the same gate the
classical catalog uses. Thick walls are built as they were: two facings with a
core of large blocks between them, laid to break joint. The core stays open
behind every window, so a light is a through embrasure and not a blind recess.
Pyramid terraces, pylon towers and the pagoda podium are filled the same way. Battered and sheared members are laid in the same bond
and then leaned, so their joints stay continuous. Round-headed openings are
real arches: an odd number of voussoirs with a keystone, and coursed spandrels
above. Curved walls are radial stones with staggered joints.

## Every part is a piece

The gate `craft.buildable_members` measures every placement in every build,
whatever its role or block type, against the largest unit its own substance
comes in (`core/architecture/members.py`). A roof is rafters under courses of
tile, slate, shingle, thatch or sheet. It is not one polygon the size of the
roof. A glazed wall is lights between bars. A dome is rings of cut stones.

| Substance | Largest unit (m) |
| --- | --- |
| Stone, brick, earth units | 3.2 x 2.5 x 1.4: a cut stone up to a lintel, or one laid panel |
| Timber | a beam or post 15 x 0.7 x 0.7; a plank 8 x 1.5 x 0.25; a framed leaf 2.6 x 2 x 0.3 |
| Roofing | one length of a course, 4.5 x 1.6 x 0.8 |
| Metal | a section 15 x 0.7 x 0.7; a sheet 3.2 x 1.5 x 0.15; a casting 1.6 cubed |
| Glass | one light, 4 x 2.6 x 0.25 |
| Hidden core fill | one lift, 4.2 x 4.2 x 1.7 |

The part is measured in its own bounding box or along its own principal axes,
so a raking rafter is judged by its length and section. Substances that are
placed and not made in units (rammed earth, poured concrete, plaster, soil,
cloth) have no unit size.

A module may name roles that really are one piece in a `MASSIVE` table, with
the reason for each: Egyptian obelisks, architraves and lintels; the Sanchi
gateway architraves; Chinese hall columns; the Dravidian mandapa beams; and
every member of a Lalibela church, which is cut from the living rock. A test
requires each entry to state its reason.

`Composer.roof_plane` lays one planar roof slope as rafters and coursed
covering, for architects that have no roof builder of their own.

## Block count

Every build reports how many pieces it takes to raise it. The count is in the
document metadata under `<architect>_rules.block_count`, split into
`cut_stones`, `core_blocks`, `monoliths`, `timbers` and `other_members`, with a
`total` equal to the number of placements. Because cores are filled, the total
is the whole bill and not only the visible facing. A default square keep is
about 11,900 blocks at standard detail, about 1,550 of them core.

## Variation

The seed varies each building inside the range of its tradition. It moves
proportions such as wall thickness, plinth height, turret rise, storey heights,
pylon depth, nave and aisle heights, terrace lean, shrine size, eave depth and
roof curve; the bay ratio, terrace height and corner lift of a Chinese hall;
the base, taper and passage of a Dravidian tower. It can put a keep's
forebuilding on either hand and move a keep off the axis of its ward. It never moves the outer dimensions, which stay as
requested, and every seed must still pass every rule.

`--param variation=N` scales this from 0 to 1. The default is 1. At 0 the
architect builds its canonical proportions whatever the seed.

```bash
python3 -m blockn make norman-keep --seed 4 --bundle builds/keep-4
python3 -m blockn make norman-keep --seed 4 --param variation=0 --bundle builds/keep-canonical
```

## Castle Architect

The massing descends from the castle kit in angelX (great keep, round tower,
curtain run, gatehouse), rebuilt at full scale. The rules follow English work
of about 1070 to 1220.

| Rule | In the model |
| --- | --- |
| Entrance at the first floor | The keep door stands a storey above ground, reached by a stair to a forebuilding (square) or by a stair and timber bridge (round) |
| Battered plinth | The foot spreads by about 4.5% of the plan, up to 1.1 m |
| Wall thickness | About 17% of the plan for a square keep, 30% of the radius for a round one |
| Stiffening | Shallow pilasters between bays and clasping corner turrets that rise above the parapet |
| Hidden roofs | Twin roofs below the wall-walk, either side of a spine wall with a doorway at each floor |
| Halved spans | Each floor is oak joists from the outer wall to the spine wall, boarded over; the spine wall is there to halve that span |
| Windows widen upward | Loops at the basement, single round-headed lights above, paired lights at the hall |
| Parapet | A 0.9 m breast wall and 0.9 m merlons cover a standing defender |
| Tower plan by date | `square-towers` gives rectangular mural towers and a gate tower; `drum-towers` gives battered drums with conical caps and a twin-drum gate, the form that arrives around 1200 |

`norman-keep` takes `--bays` 2–4 (window bays per face) and `--levels` 3–5
(storeys). The `round` variant is a cylindrical keep with six wedge
buttresses. `norman-shell-keep` is a ring wall on an earth motte with a 36.5°
slope and a stair cut into it. `norman-castle` takes `--bays` 0–3, the number
of mural towers between the corners of each long side; its keep is always the
square great tower, since many castles kept a Norman keep and modernised the
walls around it. Wards use the next coarser stone so large fields stay legible.

The gate passage is a barrel vault of voussoir rings with a half-raised
portcullis. Rules can be seen at Rochester and Hedingham (square keeps),
Conisbrough (round keep), and Restormel (shell keep).

## Egyptian Architect

A New Kingdom cult temple laid out on one processional axis: pylon, open court
with side colonnades, hypostyle hall, sanctuary chambers.

| Rule | In the model |
| --- | --- |
| Trabeated | Every span is a single stone beam or slab; there is no arch anywhere |
| Slab span sets spacing | Column pitch is 4.6 column radii, kept between 2.6 and 5.5 m |
| Battered pylon | Each tower leans in on all four faces by about 1 in 9, under a torus and cavetto cornice |
| Clerestory | The nave columns are taller than the aisle columns (aisle = 70%); stone grilles light the nave over the first aisle row |
| Falling roofs, rising floors | Pylon, nave, aisles and sanctuary step down in that order while the floor rises 0.3 m at each threshold by a ramp |
| Plant columns | Aisle and court columns are closed papyrus buds. `open-papyrus` gives the nave spreading bell capitals; `papyrus-bud` keeps buds throughout |
| Sanctuary | An odd number of parallel chambers no wider than a slab can span, the middle one holding the shrine |

Two obelisks and four flagstaffs stand before the pylon. The arrangement can
be seen at the Temple of Khonsu at Karnak and at Edfu; the clerestory at the
Great Hypostyle Hall of Karnak.

## Mesoamerican Architect

A stepped pyramid: cut-stone facing over a rubble and earth core, a
balustraded stair, a summit temple. Openings are lintelled; no true arch.

| Variant | Rules |
| --- | --- |
| `talud-tablero` | Teotihuacan profile. Each terrace is a sloping talud (32% of the rise) under a framed vertical tablero that overhangs it. Four terraces by default; a low temple with roof merlons |
| `radial` | Nine terraces and a stair on every side. Each stair has exactly 91 steps, so four stairs and the temple platform count 365. The quality gate counts them |
| `maya-temple` | Nine steep terraces, one stair, and a small shrine set to the rear under a tall pierced roof comb |

`--levels` 3–9 sets the number of terraces. Every terrace stands inside the
one below, and the stair arrives exactly at the temple floor. Width and height
set the slope: the defaults give a broad pyramid, while a Tikal-like profile
needs a height above the width (`--height 40 --width 34 --depth 34`).
The forms can be seen at Teotihuacan, Chichén Itzá and Tikal.

## Pagoda Architect

A Japanese timber pagoda. It is a frame, so nothing here is coursed except the
stone podium.

| Rule | In the model |
| --- | --- |
| Odd storeys that diminish | Five or three storeys; the top body is 52% (five) or 64% (three) of the first |
| Three-bay frame | Every storey is a ring of twelve posts tied at the head |
| Deep bracketed eaves | Width is the span of the lowest eaves; the body is 44% of it. Bracket arms step out in two tiers to an eave purlin |
| Stacked storeys | Each upper storey stands on cross beams and struts over the frame below, not on continuous posts |
| Free central pillar | The pillar stands on its own stone, is spliced from lengths of log, touches no floor and carries only the finial |
| Finial | Dew basin, bowl, nine rings, water-flame and jewel take 30% (five) or 27% (three) of the height |
| Curved roofs | Concave slopes with lifted corners, laid as courses of tile on rafters that follow the sag |

Upper storeys have a railed balcony. Rafters are omitted at `concept` and
doubled at `presentation`. The system can be seen at Hōryū-ji.

## Chinese Architect

A timber hall (dian) of the Ming and Qing, standing clear of the ground on a
stone terrace. It is a frame, so nothing is coursed except the terrace and the
brick walls that close it in.

| Rule | In the model |
| --- | --- |
| Bays | Counted across the front and always odd, so the door sits on the axis. The middle bay is the widest and each bay outward is 0.95 of the one inside it |
| Column | An eave column stands at about nine tenths of the widest bay, never higher: the Song rule that a column stands no higher than its bay is wide |
| Terrace | A xumi throne (plinth, friezes, cavettos and a recessed waist) about a fifth of the column in height, ringed with a marble balustrade whose posts spit dragon heads. Stairs climb it on the axis, with the carved ramp between two flights |
| Bracket sets | Measured in doukou, a sixth of the column's diameter. A set steps out three doukou at a jump: five-step sets on a hall of fewer than nine bays and nine-step sets on nine. A set stands on every column head, with more between columns about eleven doukou apart |
| Eaves | Rafters reach 21 doukou past the eave column and the fliers 28. The terrace edge stands back from the eave by two thirds of that |
| Roof | Laid in courses between the purlins, each course steeper than the last (jujia): the fliers at 3.5 ju, the eave step at 5, then 5, 7 and 9. The requested height sets how steep the whole roof is, within 30% of the canonical |
| Corners | Shoot three doukou out and lift four up, with the corner rafters fanning from the hip. An immortal leads an odd line of beasts down every hip, as many as the hall has bays, never more than nine |
| Ridge | Owl-tails bite both ends of the ridge, in proportion to the span of the roof |

The `hip-roof` is the wudian, the highest rank of roof. The `hip-and-gable`
(xieshan) stops its hips short and closes each end with a gable board under
bargeboards. The `chinese-palace-hall` raises a second eave: the lower roof
springs from the eave columns and dies into a clerestory wall, and the upper
roof stands on the inner columns. Its nine bays call for nine-step bracket sets.

`chinese-hall` takes `--bays` 3–9 and `chinese-palace-hall` 5–9, always odd.
Width, height and depth describe the whole plot, stairs and eave corners
included; a height that cannot be roofed within the rule is refused with the
range that can be. The roof ranks can be seen in the halls of the Forbidden
City, the double-eave hip above the single-eave hip above the hip-and-gable.
**Open roof** hides the tiles and ridges to show the frame beneath.

## Dravidian Architect

A tower of talas (storeys), each standing inside the one below. Every tala is
a wall of pilasters and niches under a prastara, a flat roof slab that
overhangs as an eave and carries a kudu arch along it. On the slab stands the
hara, a parapet of miniature shrines: a kuta with a stepped cap at each corner,
a shala roofed with a barrel along each side, and panjaras between them.

| Rule | In the model |
| --- | --- |
| Talas | Each stands inside the one below it and is lower than it, which gives the tower its concave profile. With many talas in a tower of a given height the fall eases so that none is lower than a wall and its hara |
| Summit | About a third of the base on a gopuram, about three fifths on a vimana |
| Hara | On every prastara: four kutas, and shalas along every side wide enough for them |
| Kudus | A row along the eave of every prastara |
| Pilasters | At even spacing along every face, with a koshta niche and a standing figure in every bay wide enough |
| Kalasas | The pots that finish the tower, mirrored across it and higher than anything else on it |

The `dravidian-gopuram` is the gateway tower: a stone base two storeys high and
pierced by a passage, brick and lime plaster above, and a barrel crown with
gilded pots along its ridge. `rajagopuram` is the great Nayak gateway, its base
about half the tower; `early-gopuram` keeps to about a third, as the earliest
gateways do. `--levels` 5–13 sets the talas and `--bays` the pilasters of the
base. The `dravidian-vimana` is the shrine tower itself, granite throughout,
raised over a walled cell and a pillared hall (mandapa). A `kuta-vimana` is
crowned with a stepped dome and a `shala-vimana` with a barrel, each on a neck
(griva) with its own eave, and each finished with a single stone pot. It takes
`--levels` 3–9 and `--bays` 3–9 for the piers of the hall. The forms can be
seen at the Dharmaraja Ratha at Mahabalipuram, the Brihadeeswara Temple at
Thanjavur and the gateways of Madurai and Srirangam.

## Nordic Stave Architect

Medieval Norwegian stave timber framing: massive load-bearing vertical pine logs
(staves) raised clear of damp ground on a coursed granite foundation sill (`svill`)
and oak ground sills (`grunnstokker`), wrapped by an encircling covered gallery
(`svalgang`) and capped with steeply pitched tarred wood-shingle roofs.

| Rule | In the model |
| --- | --- |
| Stone sill | Every vertical timber stave stands on the stone foundation sill, clear of bare earth |
| Steep snow-shedding roofs | All shingled roof slopes hold a steep Nordic pitch with mitered hipped lean-to corners |
| Tiered silhouette | In `borgund`, the raised central nave tiers above the lower aisle and `svalgang` gallery |
| Ridge turret | A diminishing multi-tiered `takrytter` and wrought-iron cross crown the nave ridge |
| Dragon finials | Carved oak dragon-head finials (`dragehoder`) and pierced ridge crests (`mønekam`) crown the gables symmetrically |
| Eastern choir & apse | The narrower choir and semicircular apse with its miniature conical turret project east of the nave |
| Cantilevered loft | In `stave-loft`, the upper storey and arcaded `svalgang` gallery cantilever outward on oak floor beams, reached by an external timber stair; `stabbur` raises the storehouse on six granite `stabbe` piers |

`stave-church` takes `--bays` 3–7 (nave stave bays) and `--levels` 2–3 (tiers of the
`takrytter` ridge turret). `stave-loft` takes `--bays` 3–5 (front gallery arcade bays).
**Open roof** hides the shingled roofs and spire to expose the inner stave frame,
head plates, and St. Andrew's scissor braces. The forms can be seen at Borgund,
Urnes, and the medieval lofts of Telemark.

## Sudano-Sahelian Architect

`sahelian-mosque` models the earthen mosque tradition of Djenné, Mali, as
represented by the Great Mosque completed in 1907. It is a new composition,
not a survey, a reconstruction, or a template for every Sudano-Sahelian mosque.
See [UNESCO's Old Towns of Djenné](https://whc.unesco.org/en/list/116/) and
[Smarthistory's Great Mosque of Djenné](https://smarthistory.org/great-mosque-of-djenne/).

The model approaches the complex through a raised open courtyard on the `-Z`
side. Beyond it, a grid of mud-brick piers supports palm beams and a flat earth
roof. The `+Z` qibla facade has three tapered towers (the middle one tallest),
engaged buttresses, and rows of **toron**: palm timbers that project from the
walls to provide footholds and supports for replastering. The model simplifies
the earthen finish, interior plan, and tower crowns. Timber and compacted earth
are counted separately from mud-brick units in the build reports.

Use `--bays 3`, `5` (default), or `7` for the number of aisles across the hall.
`--detail` changes the block sizes and toron detail; `--seed` varies batter and
timber projection without changing the plan. **Open roof** in the desktop view
exposes the hall piers and beams. The default dimensions are 42 × 17 × 46 m
(width × height × depth); `blockn describe sahelian-mosque` lists the scale and
ratio limits. The model and its load report are not construction guidance.

## Imperial Inka Architect

`inka-kancha` draws on 15th- and early 16th-century Inka compounds of the
Cusco region in the central Andes. A *kancha* encloses an open court with
independent buildings facing inward. This model places four rectangular halls
around the court, with an offset entrance and passages between the halls.
See [UNESCO's City of Cuzco](https://whc.unesco.org/en/list/273/) for the
urban context. The roofs and stone joints are stylized; this is not a site
reconstruction or a claim that all kancha used fine stonework.

The stone units share polygonal seams, rather than using a rectangular wall
with a stone texture. The jamb stones narrow toward a separate granite lintel.
Steep paired timber rafters carry thatch without spanning the court. **Open
roof** in the desktop hides the thatch to show the frame.

`--bays` gives one to three doors per hall (default two). `--detail` changes
stone and thatch module sizes; `--seed` varies joint profiles, stone tones and
eave height. Set `"parameters": {"variation": 0}` in a build request JSON to
fix the canonical proportions.
The default plot measures 28 × 8 × 28 m (width × height × depth).

## Angkor Khmer Architect

`khmer-temple-mountain` studies the 12th-century architecture of Angkor in
Cambodia. It takes its five-tower plan from Angkor Wat: four corner sanctuary
towers surround a taller central tower, forming a *quincunx*. Three raised
terraces with sandstone faces and laterite cores recede toward the summit.
Axial stairways cross the terraces between open-sided galleries. The gallery
roofs close with overlapping courses stepped inward under a ridge cap, rather
than a true arch. The sanctuary crowns use receding moulded stages, stylized
pediments and lotus-bud profiles.

This is a compact composition, not a survey model of [Angkor Wat](https://whc.unesco.org/en/list/668/);
it omits the moat, outer enclosures, and original bas-relief program. `--bays`
sets the column bays in each gallery wing (3–6, default 4). `--detail` refines
the masonry without changing the outline. In the desktop, **Open roof** hides
the gallery vaults and leaves the tower crowns visible.

## Swahili Coast Architect

`swahili-courtyard-house` draws on the coral-rag houses of [Lamu Old Town](https://whc.unesco.org/en/list/1055/)
in Kenya, not on a survey of a specific house. A carved timber surround and
baraza benches face the street. The inner doorway is offset to screen the
domestic rooms. Flat lime decks on timber joists cover the enclosed rooms but
leave the courts open. **Open roof** reveals the room ranges and dogleg entry.

`single-court` has two room ranges around one open court; `double-court` adds a
third range and a second court. `--bays` sets the number of doorways across the
court-facing room fronts (2–4). The seed varies court proportions and the
screened entry offset; `--param variation=0` fixes those internal proportions.

## Minangkabau Architect

`minangkabau-rumah-gadang` is a visual interpretation of the [Minangkabau timber-house tradition](https://doi.org/10.1080/1363981042000263480)
of West Sumatra, Indonesia. Timber posts stand on individual padstones, raising
the living floor above an open undercroft. A central stair serves the long
facade. The model uses dark palm-fiber thatch on four swept *gonjong* peaks:
two at the ends of the main ridge and two facing the entrance.

`bodi-caniago` has a single-level living floor. `koto-piliang` adds paired
raised end platforms (*anjuang*). **Open roof** exposes the floor levels and
roof framing. Choose 3, 5, or 7 lengthwise bays with `--bays`; the odd count
centers the entrance. Rerolls vary the layout, bay count and proportions. This
is a procedural visual model, not a reconstruction of a specific house.

```bash
python3 -m blockn roll minangkabau-rumah-gadang --seed 1 --variant koto-piliang > gadang.json
python3 -m blockn build gadang.json --bundle builds/rumah-gadang
```

## Chacoan Great House Architect

`chacoan-great-house` draws on the Ancestral Pueblo architecture of Chaco Canyon,
New Mexico, including [Pueblo Bonito](https://www.nps.gov/chcu/planyourvisit/pueblo-bonito.htm).
A curved sandstone range faces an open plaza. Its room fronts recede at each
level; timber *vigas* carry flat earthen terraces. **Open roof** reveals the
room divisions and timber framing. The circular kivas are deliberately shown
as open cutaways, exposing their recessed floors, stone linings, and benches.
The layouts are visual interpretations, not reconstructions of specific sites.

`single-kiva` has one circular chamber and two room tiers; `paired-kivas` has
two chambers and three tiers. `--bays` sets the number of plaza-facing rooms
per tier (4–7). The seed varies the proportions, kiva placement and setbacks.

```bash
python3 -m blockn roll chacoan-great-house --seed 3 > chaco.json
python3 -m blockn build chaco.json --bundle builds/chaco
```

## Byzantine Architect

`byzantine-church` builds a Middle Byzantine cross-in-square church, a type
used in Constantinople, Macedonia and Greece. Four great arches define the
central bay; layered pendentives shift the square into the drum's circle.
Brick and limestone bands share course heights around the walls. Above them,
the roofs over the four arms rise above the corner bays. A western narthex
opens into the main chamber through a triple arcade.

- `four-column`: four freestanding supports under the great arches.
- `two-column`: two western columns and two sanctuary piers.
- `five-dome`: four lower domes over the corner bays as well as the central dome.
- `four-pier`: masonry corner cells, four piers, and one eastern apse.

Use an even `--bays` count from 4 to 20 for the drum lights. Width, height,
and depth are coupled by the arch span, springing height, and room for the
narthex and apses. These are typological studies, not surveys or thrust analyses.
The [four-plan recipe](../examples/byzantine-plans.json) holds the plot, seed,
and drum-light count fixed so the plan differences can be compared directly.

```bash
python3 -m blockn roll byzantine-church --variant five-dome --seed 73 > church.json
python3 -m blockn build church.json --bundle builds/byzantine-church
```

## Reroll and replay

```bash
python3 -m blockn roll swahili-courtyard-house --seed 42 --variant double-court > lamu.json
python3 -m blockn build lamu.json --bundle builds/lamu
python3 -m blockn make khmer-temple-mountain --randomize --seed 43 --bays 6 --bundle builds/angkor
```

Rerolls sample proportions and the rule controls supported by each historic
form: for example, Khmer gallery bays, Chinese odd bay grids, and Dravidian
tala counts. The same product, seed, and options give the same request. An
explicit `--variant` or `--detail` pins that choice; `make --randomize` also
honors explicit dimensions, bays and levels. The desktop uses the same
sampler. Manual overrides can take a request outside its architect's envelope.

## Quality rules

Every build passes the shared gates (watertight members, positive volume,
unique IDs, human-scale masonry, buildable members, running bond, ground
contact) and these
tradition rules. They are measured from the members, so they still fail on a
damaged document whose metadata has been stripped.

| Code | Meaning |
| --- | --- |
| `castle.battered_plinth` | The plinth is wider at its foot than its head |
| `castle.raised_entrance` | Keep doorways open at least 2.5 m above ground |
| `castle.paired_turrets` | Corner turrets mirror across the keep |
| `castle.guarded_wall_walk` | Merlons rise at least 1.5 m above the wall-walk |
| `castle.shell_crowns_motte` | Every shell-wall stone stands on the summit |
| `castle.keep_commands_ward` | The keep rises well above the curtain |
| `egyptian.battered_pylon` | The pylon is narrower at its head |
| `egyptian.falling_roofs` | Pylon > nave > aisle > sanctuary roof heights |
| `egyptian.trabeated` | Architraves present and nothing arched |
| `egyptian.processional_axis` | Columns and obelisks mirror across the axis |
| `egyptian.columns_carry_beams` | Every abacus bears an architrave |
| `mesoamerican.receding_terraces` | Each terrace is narrower than the one below |
| `mesoamerican.lintelled_openings` | Lintels present and nothing arched |
| `mesoamerican.calendar_stairs` | Four stairs of exactly 91 steps (radial) |
| `mesoamerican.stair_reaches_temple` | The top step meets the temple floor |
| `pagoda.diminishing_storeys` | Three or five roofs, each narrower |
| `pagoda.deep_eaves` | Lowest eaves span at least 1.8 times the body |
| `pagoda.continuous_central_pillar` | Pillar unbroken, on axis, above the top roof |
| `pagoda.three_bay_frames` | Twelve posts in every storey |
| `chinese.wider_middle_bay` | Bays are odd in number, the middle one widest, and they shorten outward |
| `chinese.column_within_bay` | No eave column stands higher than the middle bay is wide |
| `chinese.hall_on_terrace` | Every column stands on the terrace paving, clear of the ground |
| `chinese.brackets_carry_eaves` | Every eave column carries a bracket set, and every set steps out alike |
| `chinese.roof_steepens_to_ridge` | Each purlin step is steeper than the last, on long and end slopes alike |
| `chinese.flying_corners` | The eave lifts toward each corner |
| `chinese.owl_tail_each_end` | An owl-tail bites each end of the ridge, each with its twin |
| `chinese.beast_line_each_hip` | The same odd line of beasts sits down every hip |
| `chinese.no_gable` | A hip roof closes on its hips without a gable |
| `chinese.gable_closes_hips` | A hip-and-gable roof closes each end above the hips |
| `chinese.two_eaves` | A lower eave runs round beneath the upper one, on a clerestory wall |
| `dravidian.diminishing_talas` | Every tala stands inside the one below it and is lower than it |
| `dravidian.summit_share` | The summit is about a third of a gopuram's base, and three fifths of a vimana's |
| `dravidian.hara_each_tala` | Every prastara carries kutas at its corners and shalas along its sides |
| `dravidian.kudu_each_eave` | Kudu arches run along every eave |
| `dravidian.pilasters_march` | The pilasters stand at even spacing along every face |
| `dravidian.kalasa_crowns_tower` | The kalasas are mirrored across the tower, and are its highest members |
| `dravidian.passage_open` | The passage runs open through the base of a gopuram |
| `stave.stone_sill_grounds_timber` | Every timber stave stands on the stone foundation sill, clear of bare earth |
| `stave.steep_gable_roofs` | All shingled roof slopes hold a steep Nordic snow-shedding pitch |
| `stave.tiered_silhouette` | The raised nave roof tiers cleanly above the lower gallery and aisle roofs |
| `stave.ridge_turret_crowns_nave` | The takrytter ridge turret and iron finial stand centered and crown the church |
| `stave.paired_dragon_finials` | Dragon-head finials crown the gable ends symmetrically across the axis |
| `stave.apse_at_east` | The choir and semicircular apse project cleanly east of the nave |
| `stave.overhanging_upper_storey` | The upper svalgang gallery cantilevers over the ground floor and is reached by the external stair |
| `sahelian.three_qibla_towers` | Three topped towers face the qibla, with the middle one tallest |
| `sahelian.battered_facade` | Towers and four engaged buttresses narrow toward the head |
| `sahelian.embedded_toron` | Projecting palm timbers engage each tower in several rows |
| `sahelian.open_courtyard` | The courtyard is clear of roof decking and framing |
| `sahelian.pillared_hall` | The earthen piers meet the palm roof beams |
| `inka.trapezoidal_openings` | Jambs narrow toward their stone lintels |
| `inka.open_court` | Thatch and roof framing stay clear of the courtyard |
| `inka.inward_halls` | All four halls open toward the court |
| `inka.steep_gables` | Paired rafters keep the roof pitches steep |
| `khmer.receding_terraces` | Three terraces rise and recede toward the summit |
| `khmer.axial_stairways` | Four stair flights per terrace rise continuously to the next level |
| `khmer.five_tower_quincunx` | Four equal corner towers surround a taller central tower |
| `khmer.inward_corbel_steps` | Each gallery closes on bearing corbel courses and a ridge cap |
| `swahili.open_courts` | One or two unroofed courts sit between enclosed room ranges |
| `swahili.screened_entry` | The clear street and screen openings are offset |
| `minangkabau.raised_frame` | The post grid bears on padstones and carries the floor girders |
| `minangkabau.swept_gonjong` | Two matched ridge pairs sweep upward at their tips |
| `minangkabau.floor_tradition` | The living floor is level; only Koto Piliang adds paired raised ends |
| `chacoan.open_kivas` | The circular plaza chambers are recessed and open above their floors |
| `chacoan.kiva_courses` | Stone beds close continuously around each circular chamber |
| `chacoan.terraced_range` | Each level bears on the last and steps back from the plaza |
| `byzantine.pendentives_carry_drum` | Four mirrored pendentives meet the inner radius and base elevation of the drum |
| `byzantine.banded_walls` | Straight and radial masonry use the same brick and limestone course schedule |
| `byzantine.cross_in_the_roofs` | Four equal arm ridges frame hipped roofs or four lesser domes, depending on the plan |
| `byzantine.dome_crowns_the_church` | The main dome rises above the roofs and meets the finial cap on-axis |

Each also has `required_roles`, `envelope_connectivity` and
`member_semantics`. These are geometric diagnostics for visual assets. They
are not a structural calculation: no loads, thrust lines, timber joints or
foundations are analysed.

## Adding another tradition

An architect is one module beside `core/architecture/castle.py`:

1. Declare `ARCHITECT`, `STYLE`, `KINDS` (role to coarse kind) and `FORMS`
   (one `historic.Form` per product: defaults, variants, required roles,
   which of `bays` and `levels` it accepts).
2. Subclass `historic.Composer` and write `compose()`. The base supplies
   coursed walls with openings (`run`, `shell`, `ashlar`), round arches
   (`Voids.arch`), curved walls (`ring`), battered and sheared members
   (`taper`, `flare`, `batter`, `shear_y`), turned columns (`lathe`), cones
   (`frustum`), crenellation, and `turn`/`mirror`/`spin` for repeating a side.
3. Write `rule_checks(document, form)` returning rules measured from the
   placements, and `random_controls(product, rng)`.
4. Add the module to `historic.styles()`.

The service, quality gate, catalog, desktop list and agent mode pick the new
products up from that registry. A few things the two newest traditions learned:

- `spin` repeats by quarter turns and so suits a square plan only. A long hall
  copies with `clone`, then `mirror`s or half-`turn`s the copy. `turn` and
  `mirror` act in place: copy first, or the original is lost.
- Never give an attribute and a method the same name.
- A course that is wider at its head is set to the head and drawn in with
  `flare`. Growing it from the foot with `taper` can stretch a closing stone
  past a stretcher.
- Name the coarse kinds raised as timbers in `TIMBER_KINDS` on the composer, and
  they are counted apart from stone in the bill.
- An architect whose products are built of different materials overrides
  `substance(role, kind)` and declares `substances_for(form)`, so the catalog
  describes each product on its own terms.
- Where a doorway cuts through a sloping moulding, cut the moulding back at the
  jambs; left to follow its slope it narrows the opening.

### Railway platform canopy (`railway-canopy`)

A tiled timber shelter with `low-shed` and `high-shed` variants and bays
between 1.5 and 4 m. Each clay tile course rests on its own row of 50 × 40 mm
battens. Batten pieces are at most 3 m long, with joints centered over
rafters. The checks verify face contact from tiles to battens to rafters;
they do not verify fastening or weatherproofing.

### Municipal brick pump house (`brick-pump-house`)

An English-bond utility hall with `service-door` and `equipment-door`
variants. The nominal 225 × 112.5 × 75 mm brick module includes mortar
allowance. Each wall plate needs continuous masonry contact underneath,
and the doorway lintel needs 225 mm of full-width masonry contact at each
end. A separate brick-bond check verifies individual header and stretcher
positions, including corner interlock and doorway cuts, against the requested
set-out. These are geometric rules, not structural sizing calculations.

### Precast market hall (`precast-market-hall`)

An open concrete market shelter with `single-aisle` and `double-aisle`
variants. The double-aisle variant adds a central pier and girder line.
The seed can add a bay where there is room, but girder spans are capped at
4.5 m. Each bay is subdivided into equal-width roof planks no wider than 1.2 m. In the
single-aisle form, the requested depth is capped at 6.4 m so the roof does
not require longer plank stock.

The quality checks inspect contact geometry: each pier needs a pad, each
girder needs a seat at both ends, and each plank needs a seat on both
supporting rows. These checks do not calculate structural capacity or
verify connections, lateral stability, or roof drainage.

### Corbelled waystation (`corbelled-waystation`)

An open-ended fantasy stone shelter with `low-gallery` and `high-gallery`
variants. The width determines the minimum number of 100 mm steps in the
corbel courses, keeping the clear capstone span at or below 1.1 m. Individual
stones break joint between courses. The rules check continuous longitudinal
bearing beneath each stone, including both sides of every capstone. Each
internal joint must also be bridged by a single stone in the course below,
with at least 150 mm of lap on either side of the joint. They do not check
overturning, sliding, or material strength.

### Timber marsh boardwalk (`marsh-boardwalk`)

A raised crossing with a narrow `footpath` and a three-stringer
`wide-deck` variant. Seeded layouts put stringer splices directly over
crossheads and keep bays at or below 2.4 m. The transverse deck uses
individual 45 mm boards no wider than 145 mm, with 6 mm drainage gaps.
Bearing checks follow the deck down through stringers, crossheads and
posts to concrete pads; wide deck boards must also bear on a middle
stringer. This is a modular geometry model, not a construction design:
railings, lateral bracing, connections and site foundations are not modeled.

### Timber lattice shade court (`lattice-shade-court`)

An open shade pavilion with `open-court` and two-aisle `double-walk`
variants. Seeded layouts vary bay count and louver pitch. Each bay is built
from pad-supported posts, headers no longer than 3 m, transverse joists no
longer than 3.5 m, and separate 55 × 100 mm shade louvers. All louvers
need seats at both ends and at midspan. Joists require full-width seating
and at least 80 mm of bearing at each end. Where two joists meet between
aisles, they must share one centered header. The open lattice provides shade,
not a weatherproof roof; connections and lateral stability are not modeled.

### Industrial north-light weaving shed (`north-light-weaving-shed`)

Inspired by the daylighting layout of British textile sheds: opaque slate slopes
face away from vertical north-facing clerestories, while a brick perimeter and
repeated iron bays define the working floor below. North is local **−Z**.

The plan fits the requested footprint by adding bays rather than stretching a
preset building. Beam bays are at most 4 m and roof teeth run at most 6 m. Seeds
vary the roof rise and can add a monitor row where the plan permits it. Each roof
slope is built from separate slate courses. The front has a real entry opening
and glazed brick window openings; taller windows are divided by iron transoms.

Supported dimensions are 8–60 m wide, 8–48 m deep and 5–9 m tall. The geometric
checks detect missing or reversed roof courses and missing or misaligned
clerestories. The model does not verify connection design or structural capacity.

```sh
blockn make north-light-weaving-shed --width 28 --depth 24 --height 6.5 --seed 19 --bundle weaving-shed
```

### Venetian Gothic canal palace

`venetian-gothic-palazzo` interprets the stacked canal loggias of Venice's
Ca' d'Oro, rather than reproducing that building. The front faces −Z. An odd
number of bays keeps the water entrance centered; widening the plan adds
aligned bays so no module exceeds 3 m. Each arch meets at a point formed by two
circular arcs. Limestone voussoirs and pier caps frame real openings, with
recessed brickwork and paired panes behind the upper gallery. A terracotta
hip roof covers the range. The seed selects arch curvature and varies roof
rise. Choose `open-loggia` or `balustraded-loggia`.

```sh
blockn make venetian-gothic-palazzo --width 18.4 --height 12 --depth 11 --seed 34 --variant balustraded-loggia --bundle palazzo
```

Supported dimensions: 9–36 m wide, 9–16 m high, 7–20 m deep. The model checks
architectural geometry, not structural capacity or canal foundations.

### Streamline Moderne ferry terminal

`streamline-ferry-terminal` uses the rounded corners, ribbon windows, flat
roofline, and horizontal color bands of 1930s Streamline Moderne. A continuous
corner radius controls the façade and slab outlines. Longer halls add bays
rather than widening glazing modules beyond 3.6 m. The bay count is always
odd so both long façades have a centered, physically open ground-floor entry.
Taller envelopes add a deck and repeat the pier grid above it. The seed varies
the corner radius; `ivory-and-teal` and `ivory-and-oxblood` set the accent band.

Supported envelopes: 16–96 m wide, 4–11 m high, and 7–22 m deep. This is an
architectural exterior model, not a passenger circulation or structural design.

```sh
blockn make streamline-ferry-terminal --width 38 --height 8 --depth 13 \
  --seed 23 --variant ivory-and-oxblood --bundle ferry-terminal
```

## New England saltbox (`new-england-saltbox`)

The form follows the colonial New England saltbox: two storeys toward the street,
with a single-storey rear lean-to under the long continuation of the main roof.
The generator holds the front and rear eaves at different heights, then solves for
an off-center ridge with the same pitch on both slopes. It cuts the cedar roof
courses around a brick stack at the ridge. The frontage gets more bays as it
widens, keeping aligned divided-light sash windows and an open central doorway.
Choose `ochre-clapboard` or `red-clapboard`.

| Parameter | Range |
| --- | --- |
| Width | 7–20 m |
| Height (including chimney) | 7.4–9.2 m |
| Depth | 6.5–10 m |

Width and depth include the overhang. This is an architectural shell, not a
furnished or structurally engineered house. The quality checks inspect the sash
layout and roof coverage directly from the generated geometry.

```sh
blockn make new-england-saltbox --width 12.4 --height 8.2 --depth 8.6 \
  --seed 13 --variant red-clapboard --bundle saltbox
blockn roll new-england-saltbox --seed 13
```

### Ottoman courtyard han (`ottoman-courtyard-han`)

This non-voxel road inn follows the Ottoman han plan: one arched street gate,
an open court, and rows of inward-facing lodging cells behind a plain outer
wall. An odd number of bays in the front wing leaves a straight passage from
street to court. Larger footprints add cells rather than widening the arches;
shallow roof strips run over timber joists and leave the court uncovered.
Seeds vary wing depth. The two material variants are `limestone` and
`brick-and-stone`. Width and depth each accept 18–62 m; height accepts 5.2–8 m.
These are rules for the building type, not a reconstruction of a specific inn.

```sh
blockn make ottoman-courtyard-han --width 28 --height 6 --depth 34 \
  --seed 31 --variant brick-and-stone --bundle han
```

### New Orleans single shotgun — `new-orleans-shotgun`

A narrow, raised weatherboard house with a street-facing gabled porch and rooms
arranged one behind another, rather than off a hall. This is an interpretation
of the [single shotgun type](https://www.britannica.com/technology/shotgun-house),
not a reconstruction of one particular house.

Depth adds rooms, with a side sash on each side of each room and a clear line
through the offset street, partition, and rear doorways. Brick piers, floor
framing, porch posts, rafters, and slate courses are modeled as separate members.
The seed varies porch depth, floor elevation, and roof pitch; the palette is
selectable independently. Envelope: 3.8–5.8 m wide, 4.8–6.4 m high, and 11–32 m
long. The width range preserves the single-room-wide plan.

```sh
blockn make new-orleans-shotgun --width 4.8 --height 5.5 --depth 18 \
  --seed 17 --variant blue-and-white --bundle shotgun-house
```

### English aisled tithe barn (`english-tithe-barn`)

Inspired by the medieval timber barns at [Cressing Temple](https://www.explore-essex.com/places-to-go/find-whats-near-me/cressing-temple-barns),
this generator lays out two rows of braced oak arcade posts inside an unbroken
pitched roof. Opposing wagon openings lead into the central threshing bay.
The walls are vertically boarded above a sandstone plinth; the gable boards are
cut to the roof pitch and the clay tile courses break joint along the ridge.

Length adds transverse frames rather than stretching the bays beyond 4.5 m.
The bay count stays odd to keep the threshing passage centered. The seed
varies the arcade spacing and pitch inside the requested envelope. This is a
visual interpretation of the type, not a reconstruction or engineered design.
Width: 8–14 m; height: 8–12 m; length (`--depth`): 16–64 m, including eaves.
Palettes: `weathered-oak-and-clay` and `tarred-oak-and-clay`.

```sh
blockn make english-tithe-barn --width 11 --height 9 --depth 28 \
  --seed 29 --variant tarred-oak-and-clay --bundle tithe-barn
```

### Bernese timber chalet (`bernese-timber-chalet`)

Inspired by the timber chalets of the Bernese Oberland: a low granite socle
lifts the timber walls off the ground, horizontal timber courses wrap framed
and shuttered windows, and deep gable eaves protect a bracketed front gallery.
The slate covering is laid in staggered courses over paired rafters and purlins.

Width and depth add structural bays rather than stretching individual openings.
An odd number of front bays keeps the entry and gallery doors on the centerline.
Seeds change the eaves and gable rise; `honey-timber` and `smoked-timber` select
the finish. Dimensions include the eaves: **8–16 m wide, 7–11 m high and
9–22 m deep**. This is a procedural architectural model, not an engineered plan.

```sh
blockn make bernese-timber-chalet --width 12.8 --height 9 --depth 16 \
  --seed 23 --variant smoked-timber --bundle chalet
```

### Icelandic turf farm (`icelandic-turf-farm`)

Inspired by the Icelandic *burstabær*: a row of timber-fronted gables with
sod roofs and basalt side and rear walls. The rooms share dividing walls and
connect through a low cross-passage behind the front gables. One gable has an
open entrance; the rest have recessed glazing.

- Width **8–36 m**: wider farms add gables rather than exceeding a 5.2 m span.
- Height **3.8–5.4 m** and depth **6–16 m**: longer farms add paired rafter
  frames at no more than 2.2 m centres. Turf courses cover timber deck planks.
- The seed varies roof pitch, entrance position, and turf colour. Choose
  `tarred-board` or `red-board` for the timber fronts.

```sh
blockn make icelandic-turf-farm --width 16.2 --height 4.6 --depth 8.1 \
  --seed 17 --variant red-board --bundle turf-farm
```

### `catalan-cooperative-cellar`

A single-nave interpretation of the early 20th-century Catalan Modernista wine
cooperatives associated with Cèsar Martinell. Transverse parabolic brick arches
spring from stone-footed buttresses. Short uprights over the arches carry the
longitudinal purlins beneath a clay-tiled gable. Recessed side lights fill the
bays between buttresses, and a stepped triplet marks each gable. The two end
entrances open onto the same column-free handling aisle.

Within **8–15 m width, 7–12 m height, and 13–65 m depth**, longer cellars add
frames rather than stretching the roof bays. Wider spans add arch segments;
seeds vary the roof rise and target frame spacing. Choose `red-brick` or
`ochre-brick`. Rule checks detect missing or displaced arch segments and
obstructions in the aisle. This is a geometric interpretation, not a structural
capacity calculation.

```sh
blockn make catalan-cooperative-cellar --width 11.6 --height 8.3 --depth 24.2 \
  --seed 17 --variant ochre-brick --bundle catalan-cellar
```

### `town-lattice-covered-bridge`

A New England covered bridge based on Ithiel Town's timber lattice truss.
Two layers of crossing planks run between continuous chord lines; at either
end the grid is clipped against the portal posts. Longer crossings add lattice
modules and floorbeams rather than scaling the planks. Vertical siding leaves
an air gap under the eaves, and cedar shingle courses cover paired rafters.
The clear crossing sits above stone bearing abutments at either end.

- Width **4.8–7 m**, height **5.4–7.4 m**, span envelope **12–45 m**.
- `barn-red` or `weathered-pine`; seeds vary lattice spacing and roof rise.
- The audit checks the position and completeness of the crossed plank grid and
  that the crossing remains open. This is visual geometry, not a load rating.

```sh
blockn make town-lattice-covered-bridge --width 5.9 --height 6.4 --depth 25.3 \
  --seed 27 --variant barn-red --bundle covered-bridge
```

### Bornean Iban longhouse (`iban-longhouse`)

A raised timber longhouse arranged around the **ruai** (shared gallery), with a row
of private **bilik** (family apartments) behind it. Each apartment opens onto the
ruai and has a shuttered opening on the rear elevation. Stairs at both ends reach
the gallery without passing through a private room. The model represents the
covered residential range, not every space found in a traditional longhouse.

- **Growth rule:** Increase length by inserting transverse frames and family bays.
  The seed selects a target bay run; the actual run stays below 4.09 m. Width is
  allocated to the gallery and apartments, not used to scale the doors.
- **Construction:** Three stilt lines carry the raised board floor. The shared
  gable roof repeats paired rafters on transverse frames and uses individual shingles.
- **Envelope:** 8–12 m wide, 5.7–8.5 m tall, and 14–72 m long. Seeds vary the
  roof pitch and target bay run. Variants are `ironwood-and-shingle` and `silvered-timber`.

```sh
blockn make iban-longhouse --width 9.6 --height 6.8 --depth 30 \
  --seed 23 --variant silvered-timber --bundle longhouse
```

### Masonry coastal lighthouse (`masonry-coastal-lighthouse`)

A non-voxel lighthouse inspired by battered coastal masonry towers. Its hollow
shaft is built in staggered annular ashlar beds with a lintelled entrance and
repeated slit openings. A sectional iron spiral reaches the flagged, corbelled
gallery and its glazed lantern. Increasing height adds beds and stair treads;
increasing plan dimensions adds stones around the shaft. Seeds vary the batter,
stone-bed spacing and azimuth of the window stack.

Width and depth each support **5.5–8 m**, yielding a round or elliptical plan;
height supports **12–32 m**. Finishes: `granite-and-copper` and
`whitewash-and-iron`. This is a geometric model, not an engineered lighthouse.

```sh
blockn make masonry-coastal-lighthouse --width 6.8 --depth 6.8 --height 21 \
  --seed 17 --variant granite-and-copper --bundle coastal-light
```

### Belfast timber bowstring hangar (`belfast-bowstring-hangar`)

Inspired by Belfast timber lattice roofs used over industrial sheds and early
hangars, this non-voxel architect builds a circular bow above a horizontal
spliced tie. Diagonal timber webs connect the two. Brick piers carry the
trusses at the perimeter, leaving a clear crossing between opposing portals.
Purlins support sheet-metal roofing; staggered brickwork frames side-light openings.

- **Growth rule:** Wider spans gain web panels; deeper buildings gain trusses.
  The seed varies the bow rise and target truss spacing without adding interior columns.
- **Envelope:** 12–32 m wide, 7–13 m high, and 16–72 m deep. Finishes:
  `galvanized-and-brick` and `oxide-red-and-brick`.
- **Scope:** A geometric interpretation, not a load-rated truss design.

```sh
blockn make belfast-bowstring-hangar --width 18.5 --height 8.7 --depth 24.6 \
  --seed 21 --variant oxide-red-and-brick --bundle belfast-hangar
```

### SoHo cast-iron loft (`soho-cast-iron-loft`)

A late 19th-century New York commercial loft: a cast street front with a tall
storefront, stacked round columns, recessed divided sash assemblies, and a
stepped bracketed cornice. The plan sets timber girders and joists behind the
iron front, with brick party walls and separate rear window openings. The
centered street entry stays open below its glazed transom. The model covers the
shell and floor framing, not a fitted interior or a structural calculation.

Frontage grows in odd numbers of bays no wider than 3.3 m, depth adds girder
lines, and height adds loft floors above the tall street level. Seeded storefront
height varies the ground-to-upper-storey proportions. Width **9–33 m**, height
**12–29 m**, depth **9–30 m**. Finishes: `ivory-and-red-brick` and
`sage-and-buff-brick`. Historical reference: NYC Landmarks Preservation
Commission, *SoHo–Cast Iron Historic District Designation Report* (1973).

```sh
blockn make soho-cast-iron-loft --width 15.8 --height 17.2 --depth 13.5 \
  --seed 21 --variant sage-and-buff-brick --bundle soho-loft
```

### Shaker round stone barn (`shaker-round-stone-barn`)

Inspired by the Round Stone Barn at Hancock Shaker Village, Massachusetts. A
coursed stone ring encloses an outer stock aisle and inward-facing feeding
bays. The annular loft leaves a central opening for hay; radial principals
carry cedar shingles to a louvered cupola. The livestock portal and recessed
windows are cut into the masonry bond rather than painted onto a solid wall.
This is a procedural interpretation, not a reconstruction of the Hancock barn.

Width and depth are independently **16–32 m** (equal spans give a circular
plan; unequal spans give an oval). Height is **8–15 m**. Larger spans add
radial frames, intermediate loft supports, and shingle courses. The seed
varies eave height, hay-well radius, and stone bed spacing. The two finishes
are `grey-limestone-and-cedar` and `warm-sandstone-and-red-trim`.

```sh
blockn make shaker-round-stone-barn --width 21 --depth 18 --height 10.2 \
  --seed 17 --variant warm-sandstone-and-red-trim --bundle shaker-barn
```

### Alsatian timber market hall — `alsatian-timber-market-hall`

A covered market inspired by Alsatian oak *colombage*: paired posts on sandstone
plinths carry transverse ties and a boarded upper room. The ground floor has no
end walls or internal posts. Upstairs, chevron braces flank framed casements in
lime-rendered brick infill panels. A steep gable roof uses paired rafters, longitudinal purlins,
and staggered clay tiles.

The hall grows lengthwise by adding complete frames. Width governs the cross-span
and the number of gable panels; the seed varies bay spacing, arcade height, and
roof pitch. Supported dimensions are **6–11 m wide, 7.6–11 m high, and 9–40 m deep**.
Choose `cream-and-terracotta` or `ochre-and-smoked-oak`.

```sh
blockn make alsatian-timber-market-hall --width 8.6 --height 9.4 --depth 19.2 \
  --seed 21 --variant ochre-and-smoked-oak --bundle market-hall
```

## Roman courtyard horreum

`roman-courtyard-horreum` adds a commercial building to the Roman civic and
monumental catalog. Inspired by the repeated storage ranges at Ostia, it is a
simplified two-range layout, not a reconstruction of the Grandi Horrea. Brick
cells stand on stone socles; stone lintels carry the masonry above the doors;
timber frames and tiled gables span each range separately. The cell doors open
onto an uncovered loading court. Increasing depth adds cells. The seed varies
cell pitch and roof rise. The footprint ranges from 12–22 m across and 12–45 m
along the court, with heights from 6–8 m.

```sh
blockn make roman-courtyard-horreum --width 16 --height 7 --depth 24 \
  --seed 23 --variant buff-brick-and-terracotta --bundle horreum
```

### Roman, cathedral, and castle coverage

| Family | Implemented | Still distinct work |
| --- | --- | --- |
| Roman | Five classical orders; porticoes, peristyles, classical and clerestory civic basilicas, rotundas, arches, aqueducts, theatres, amphitheatres, fora, villas, baths, a warehouse, an Ostian-style insula with tabernae, a tholos market, a racing circus, and a stone road bridge | Other urban housing layouts, road networks, and historically differentiated temple plans and masonry bonds |
| Cathedral | Early English, High Gothic, and Rayonnant; pointed arcades, ribs, flying buttresses, chevet, and tracery; separate Romanesque barrel-vaulted chapel | Aisled Romanesque plans and late Gothic systems, regional east-end plans, and independent chapter house, cloister, and crypt layouts |
| Castle | Norman great tower, shell keep, and curtain enclosure, with square and round tower options | Later concentric castles, terrain-following hilltop enclosures, and other regional building traditions |

These families model construction geometry; they do not claim complete
historical coverage or certify structural capacity.

## Roman brick insula

`roman-brick-insula` is an Ostian-inspired apartment shell with open street-facing
*tabernae*, stacked window openings, and a tiled gable roof. Widening the street
front adds shop bays and load-bearing party walls; taller envelopes add apartment
storeys. Deepening the plan adds floor joists without increasing their span.
The seed varies the bay pitch, shop storey height, and roof pitch. There are two
brick finishes. Supported envelopes are 9–28 m wide, 9–18 m high, and 7–13 m deep.
This is a masonry and timber shell, not a reconstruction or a fitted interior:
internal stairs and apartment subdivisions are not modeled.

```sh
blockn make roman-brick-insula --width 14 --height 12 --depth 9 \
  --seed 23 --variant red-brick-and-travertine --bundle insula
```

### Romanesque barrel-vaulted chapel

`romanesque-barrel-chapel` models a single-nave Romanesque church: a round-arched
west portal, narrow side lights, an enclosed east end, and a semicircular stone
barrel vault beneath a separate timber and tile or slate weather roof. Transverse
arches rise from interior responds aligned with external stepped buttresses.
Length adds complete bays and wider naves add voussoirs around each arch. The seed
varies longitudinal bay spacing and the vault spring height within the envelope.
This is a geometric model, not a masonry thrust or capacity calculation.

Supported dimensions (width × height × depth): **6–10 × 8–15 × 12–36 m**.

```sh
blockn make romanesque-barrel-chapel --width 7.4 --height 10.2 --depth 17.8 \
  --seed 19 --variant sandstone-and-slate --bundle romanesque-chapel
```

### English hammerbeam hall (`english-hammerbeam-hall`)

This late-medieval English great hall takes its cues from Perpendicular
mullioned-and-transomed windows and the open oak roof of Westminster Hall.
Short hammerbeams project from wall posts and carry hammerposts under the
principal rafters. Braces support the projecting ends, collars connect the
rafter pairs high overhead, and longitudinal purlins link the frames. The hall
has no central columns or full-width low ties.

Length adds whole roof frames, buttresses, and intervening window bays. Width
and height determine the roof profile, with the rise limited to leave room for
the windows and entrance. The seed varies the target frame spacing and roof
rise. The ranges are 8–14 m wide, 9–16 m tall, and 15–48 m deep. Choose
`limestone-and-lead` or `sandstone-and-slate`. This is a procedural building
model, not a structural analysis or an exact reconstruction of Westminster Hall.

```sh
blockn make english-hammerbeam-hall --width 10.4 --height 10.2 --depth 17.8 \
  --seed 19 --variant sandstone-and-slate --bundle hammerbeam-hall
```

## Roman racing circus

`roman-racing-circus` builds a U-shaped Roman racing venue, not a closed oval
amphitheatre. Two straight seating banks join at one semicircular turn, while
round-arched starting stalls (*carceres*) face the track at the opposite end.
A low central divider (*spina*) carries clusters of turning posts (*metae*).
Straight-bank stair aisles cut through the stepped seating to the track.

Wider circuses add radial seating bays; longer circuses add straight bays;
taller circuses add rows. The seed varies the tread depth and straight bay
spacing. The supported envelope is 44–74 m wide, 5.5–10 m high, and 95–190 m
deep. This is a compact interpretation with a simplified straight start bank,
not a reconstruction of the Circus Maximus; gates, service tunnels and an
exterior arcade are not modeled.

```sh
blockn make roman-racing-circus --width 48 --height 6.4 --depth 112 \
  --seed 23 --variant brick-and-limestone --bundle racing-circus
```

## Roman stone road bridge

`roman-stone-road-bridge` models a Roman masonry crossing with semicircular
barrel arches, pointed cutwaters on the intermediate piers, and a continuous
paved carriageway between low parapets. Radial voussoirs break joint across
the width of each barrel. Longer crossings add complete spans; wider decks add
rows of stones across the barrels. The seed varies the target pier spacing.

The supported envelope is 5–9 m wide (including the cutwaters), 6–11 m high,
and 17–66 m long. Choose `limestone-and-basalt` or `sandstone-and-granite`.
The model does not include terrain, approach roads, or hydraulic analysis.

```sh
blockn make roman-stone-road-bridge --width 6.5 --height 8 --depth 32 \
  --seed 17 --variant limestone-and-basalt --bundle roman-bridge
```

## Kyoto courtyard machiya

`kyoto-courtyard-machiya` is a non-voxel interpretation of a Kyoto merchant
house. Close-set cedar lattice screens the street frontage. The side entrance
opens onto a low earthen passage (*tōriniwa*) beside a raised timber floor.
Stepping stones connect the two wings across an open light court (*tsuboniwa*).
Transverse tile roofs shelter the wings without covering the court.

Deeper lots gain frames rather than longer bays; wider frontages gain lattice
slats. The seed varies court depth and roof rise. Supported dimensions are
4.8–8 m wide, 4.4–6 m tall, and 12–23 m deep. Choose
`dark-cedar-and-white-plaster` or `silvered-cedar-and-earth`. This model does
not include a furnished interior or an upper storey.

```sh
blockn make kyoto-courtyard-machiya --width 5.8 --height 5.2 --depth 17 \
  --seed 17 --variant dark-cedar-and-white-plaster --bundle machiya
```

## Dutch stepped-gable canal house

`dutch-stepped-gable-canal-house` is a non-voxel interpretation of early modern
Dutch canal houses: narrow lots, brick party walls, tall windows set behind
masonry reveals, and a stone-capped crow-stepped gable masking the clay-tile
roof. Open street and rear doors occupy the left bay. Oak floor joists span
between the party walls, and paired roof rafters and ties repeat down the lot.

Wider houses gain window bays and gable steps; taller houses gain storeys;
deeper houses gain joists and roof frames. Seeds vary the gable rise. Choose
`red-brick-and-sandstone` or `brown-brick-and-limestone`. Supported dimensions
are 4.4–8.4 m wide, 9–18 m tall, and 8–19 m deep. This is a building shell;
it does not include stairs, rooms, canal foundations, or adjoining houses.

```sh
blockn make dutch-stepped-gable-canal-house --width 5.8 --height 12.5 --depth 12 \
  --seed 17 --variant brown-brick-and-limestone --bundle canal-house
```

## Apulian stone trullo

`apulian-stone-trullo` models a single round-plan limestone dwelling inspired
by the trulli of Apulia. Thick coursed walls surround a hollow chamber with a
lintelled entrance. The cone is assembled from inward-stepping stone courses
with a separate outer skin inspired by the *chiancarelle* (flat roofing stones),
finished with a capstone and ball pinnacle.

Larger spans gain more stones and more courses; taller cones gain courses when
needed to keep the rise per course bounded. The seed varies eave height. Equal
width and depth produce a circular plan; unequal dimensions produce an oval.
The envelope is 4–7 m across either plan axis and 4.2–6.7 m high. Choose
`limewashed-limestone` or `exposed-limestone`. The model does not include
adjoining rooms or certify the stability of a dry-stone structure.

```sh
blockn make apulian-stone-trullo --width 5.2 --height 5.1 --depth 5.2 \
  --seed 17 --variant exposed-limestone --bundle trullo
```

## Kentish roundel oast

`kentish-roundel-oast` models the round hop kiln of a Kentish oast house.
Coursed brick encloses the lower kiln; above it, an open-lath drying floor lets
warm air rise into a rafter-framed conical roof and out through a white wind
cowl. A ground-level door and a rear loading hatch are cut into the brickwork.
The adjoining stowage barn, furnace and rotating mechanism are not modelled.

Larger spans gain rafters, drying-floor members and roof tiles; taller roofs
also gain tile courses. The seed varies eave height and cowl orientation.
Choose `red-brick-and-tile` or `stock-brick-and-slate`. Width and depth each
range from 5–9 m; height ranges from 7–12 m. Equal plan axes give a circular
roundel; unequal axes give an oval interpretation.

```sh
blockn make kentish-roundel-oast --width 6.4 --height 9.2 --depth 6.4 \
  --seed 17 --variant stock-brick-and-slate --bundle kentish-oast
```

## Roman civic basilica

`roman-civic-basilica` models the Roman public hall, not a church plan. Two
rows of coursed piers and timber architraves divide the tall central nave
from lower side aisles. Open clerestory windows admit light above the aisle
roofs. Both end portals open onto the same clear nave. The gabled nave and
lean-to aisles have separate timber roof frames and staggered clay tiles.

The seed varies nave roof pitch and frame spacing. Longer plans gain complete
bays; wider ones gain purlins and tile rows. The envelope is 12–24 m wide,
9–16 m high, and 18–54 m deep. Choose `limestone-and-red-tile` or
`brick-and-buff-tile`. This is a civic-hall shell, not a reconstruction of a
specific monument or a structural design.

```sh
blockn make roman-civic-basilica --width 15.2 --height 11.5 --depth 26 \
  --seed 19 --variant brick-and-buff-tile --bundle basilica
```

## Yazd windcatcher room

`yazd-windcatcher-room` models a Yazd-inspired *bâdgir*: high intake slots on
opposite faces lead into vertical channels that open below a flat timber-and-earth
terrace. A solid central partition separates the two faces; narrower divider walls
split each face into lanes. The room has two open, lintelled doorways. This is a
visual building shell, not a simulation or prediction of cooling performance.

Wider towers gain intake slots rather than stretching them. Taller towers gain
masonry courses. The seed varies the room height, tower width and intake height.
Use `buff-brick` or `whitewashed-adobe`; the supported envelope is 5–10 m wide and
deep, and 7–14 m tall.

```sh
blockn make yazd-windcatcher-room --width 7.4 --height 10.1 --depth 8.3 \
  --seed 23 --variant whitewashed-adobe --bundle yazd-room
```

## English staddle granary

`english-staddle-granary` models a raised timber grain store. The oak sill
beams bear on paired limestone staddles: tapered feet with projecting caps
that interrupt a rodent's climb. The undercroft remains open to air and the
front loading doorway starts at the raised floor. A removable ladder and
internal grain bins are not modeled.

Longer stores add staddle pairs and roof frames, not longer unsupported bays.
The seed varies bay spacing and roof pitch. Choose `tarred-oak-and-clay` or
`silvered-oak-and-slate`. The envelope is 4–7 m wide, 4.5–6.5 m high, and
5–18 m deep.

```sh
blockn make english-staddle-granary --width 5.4 --height 5.3 --depth 9.7 \
  --seed 23 --variant silvered-oak-and-slate --bundle staddle-granary
```

## Byzantine groin-vault cistern

`byzantine-groin-vault-cistern` is a cutaway of a Byzantine covered reservoir,
with brick groin vaults on a grid of stone piers. Each bay is formed by two
intersecting barrel profiles: the courses meet along diagonal groins and
spring from the pier capitals and perimeter masonry. Wider and longer plans
add whole bays. The seed varies bay spacing and vault rise. Choose
`rose-brick-and-marble` or `dark-brick-and-limestone`.

The envelope is 8–24 m wide, 4.4–9 m high, and 8–30 m deep. The overburden,
water, and hydraulic works are omitted to expose the vaults and pier grid.

```sh
blockn make byzantine-groin-vault-cistern --width 10.4 --height 5.7 --depth 13.7 \
  --seed 23 --variant dark-brick-and-limestone --bundle cistern
```

## Japanese azekura storehouse

`japanese-azekura-storehouse` is inspired by raised Japanese treasure stores
such as the Shōsōin. Horizontal hinoki timbers have projecting triangular
faces, and the through direction alternates at each corner from one course
to the next. The floor stands on timber posts over granite pads, and the
front opening starts at the loading sill. The model simplifies internal
joinery and omits shutters and access steps.

Taller walls gain timber courses; deeper plans add support pairs and roof
frames. The seed varies course height, bay spacing and roof pitch. Choose
`warm-hinoki-and-grey-tile` or `silvered-hinoki-and-charcoal-tile`. The
supported envelope is 5–9 m wide, 5.5–9 m tall, and 5–11 m deep.

```sh
blockn make japanese-azekura-storehouse --width 6.4 --height 6.8 --depth 8.1 \
  --seed 23 --variant silvered-hinoki-and-charcoal-tile --bundle azekura
```

### Italian arcaded market loggia — `italian-arcaded-market-loggia`

An open-sided shelter inspired by Italian civic market loggias. Two rows of
coursed piers carry semicircular stone arches with fitted masonry above them.
Oak tie beams and kingposts span the unobstructed aisle under a terracotta roof.
Longer shelters add matching arcade bays and roof frames; seeds vary bay spacing
and roof pitch. The supported envelope is 5–9 m wide, 6.2–10 m high, and 9–36 m
long. Choose cool grey sandstone (`pietra-serena-and-terracotta`) or
`warm-limestone-and-terracotta`. The model omits foundations and market fittings.

```sh
blockn make italian-arcaded-market-loggia --width 6.8 --height 7.4 --depth 16.2 \
  --seed 23 --variant warm-limestone-and-terracotta --bundle market-loggia
```

### Lombard Romanesque campanile

`lombard-romanesque-campanile` models a Northern Italian bell tower: a heavy
coursed shaft, projecting stone stringcourses, and three upper stages with
single, paired, then triple round-headed lights on every face. The lights are
open through the wall, with individual voussoirs rather than applied arch
trim. A tiled four-sided hip caps the tower. Bells, stairs, and internal
floors are not modeled.

Width and depth independently range from 5 to 8 m; height ranges from 14 to
30 m. Height adds courses to the shaft rather than scaling up the doorway or
adding arbitrary belfry stages. Each face fits its lights to the available
span, and the seed varies stage height and roof pitch. Finishes are
`red-brick-and-terracotta` and `limestone-and-slate`.

```sh
blockn make lombard-romanesque-campanile --width 6.4 --height 19.3 --depth 5.9 \
  --seed 23 --variant limestone-and-slate --bundle campanile
```

### Roman hypocaust bath — `roman-hypocaust-bath`

A longitudinal cutaway of a Roman heated room. Stacks of fired-clay tiles
(*pilae*) carry the suspended floor (*suspensura*); half the floor is omitted
so the underfloor chamber is visible. A lintelled furnace throat opens into
that chamber, and hollow ceramic risers along the surviving wall connect to
it through apertures in the floor. Wider and deeper rooms gain rows of pilae
instead of increasing tile spans. Seeds vary the spacing and chamber height.
This is a model of the heating geometry, not a complete bathhouse or a thermal
simulation; the roof, pools, and external furnace are omitted.

Supported dimensions: 5–9 m wide, 4–7 m high, and 7–16 m deep. Finishes:
`red-brick-and-marble` or `buff-brick-and-limestone`.

```sh
blockn make roman-hypocaust-bath --width 6.4 --height 4.8 --depth 10.2 \
  --seed 23 --variant buff-brick-and-limestone --bundle hypocaust
```

### Tinian slate dovecote — `tinian-slate-dovecote`

Inspired by the dovecotes of Tinos, Greece: a plain masonry service room sits
below an elevated loft patterned with dark slate diamonds, open bird entries,
projecting landing ledges, and a stepped parapet. The upper floor is carried
on timber joists; internal nesting cells and access ladders are not modeled.

Wider façades add entries, and taller envelopes add loft rows rather than
stretching the holes. Seeds vary entry spacing and the loft row count. Width
and depth independently range from 3.6 to 8 m; height ranges from 4.8 to 8 m.
Choose `whitewash-and-slate` or `rubble-and-slate`.

```sh
blockn make tinian-slate-dovecote --width 4.8 --height 5.8 --depth 4.2 \
  --seed 23 --variant whitewash-and-slate --bundle dovecote
```

### Dutch brick polder windmill — `dutch-brick-polder-windmill`

Inspired by the brick drainage mills of Kinderdijk. A tapered, coursed brick
shaft with a side doorway carries a timber bonnet and projecting windshaft.
Two crossed oak stocks carry four open sail lattices; their bars sit on the
same side of each stock relative to rotation. The rotor is parked without
cloth. The pump, gearing, and internal floors are not modeled.

Width is the **sail diameter**, height is measured to the highest sail tip,
and depth includes the rotor and plinth. Width ranges from 8 to 14 m, height
from 15 to 21 m, and depth from 4.5 to 7.5 m. Wider rotors add lattice bays;
taller towers add masonry courses. Seeds vary tower taper, sail chord, and bar
spacing. Choose `red-brick-and-green-cap` or `brown-brick-and-tarred-cap`.

```sh
blockn make dutch-brick-polder-windmill --width 11.4 --height 16.2 --depth 5.6 \
  --seed 23 --variant brown-brick-and-tarred-cap --bundle polder-mill
```

### Galician granite hórreo

`galician-granite-horreo` models a Galician grain store in the stone-walled
tradition. Narrow open joints between upright granite slats ventilate both long
walls. Pairs of raised stone feet carry projecting rodent stops below the floor;
there are no permanent stairs to bypass them. A gable door, staggered roof courses,
and a cross and stone pinnacle distinguish the silhouette.

Width **2.3–3.5 m**, height **3.8–5.2 m**, depth **4.8–14 m**. Height includes
the ridge cross. Longer stores gain complete support and ventilation bays; seed
varies the roof pitch and target bay spacing. Variants: `granite-and-slate` and
`granite-and-clay-tile`. Ventilation paths are geometry, not simulated drying.

```sh
blockn make galician-granite-horreo --width 2.8 --height 4.3 --depth 8 \
  --seed 23 --variant granite-and-clay-tile --bundle galician-horreo
```

### Shirakawa gasshō farmhouse — `shirakawa-gassho-farmhouse`

Inspired by the gasshō-zukuri farmhouses of Shirakawa-go. Paired timber
principals and collars carry a steep, thick thatched roof. A raised boarded
attic and open slatted gable lights evoke the traditional silkworm-rearing loft;
the ground floor is an open shell without partitions or a modeled stair.
Longer plans add transverse frames; wider roofs add thatch courses. Seeds vary
frame spacing and roof pitch. This is a geometric model, not a snow-load analysis.

Width **6–10 m**, height **8–13 m**, depth **9–24 m**. Finishes:
`golden-thatch-and-cedar` and `weathered-thatch-and-smoked-cedar`.

```sh
blockn make shirakawa-gassho-farmhouse --width 8 --height 10 --depth 14 \
  --seed 23 --variant weathered-thatch-and-smoked-cedar --bundle farmhouse
```

### Shetland dry-stone broch — `shetland-dry-stone-broch`

Inspired by Iron Age brochs such as Mousa, Shetland. A lintelled radial
passage cuts through the solid base into an open court. Above the base, two
battered masonry leaves enclose a real passage inside the wall. Radial slabs
bridge its ceiling, and an inward-projecting scarcement marks the court face.
The exposed wall head shows the two leaves in section. This is a typology,
not a reconstruction of Mousa: stairs, timber floors, and roof are omitted.

Width and depth **11–17 m**, height **5.5–10 m**. Match width and depth for a
circular plan. Wider towers gain stones per course; taller towers gain upper
courses. Seeds vary outer wall batter and course rise. Finishes:
`grey-flagstone` and `warm-sandstone`.

```sh
blockn make shetland-dry-stone-broch --width 13.2 --height 7 --depth 14 \
  --seed 23 --variant warm-sandstone --bundle broch
```

### Roman tholos market — `roman-tholos-macellum`

This interpretation of a Roman *macellum* pairs inward-facing shop ranges with a
freestanding columned pavilion. The market courts at Pompeii and Puteoli inform
its layout; the timber roof and shop elevations are procedural interpretations,
not claims about the exact appearance or use of either archaeological site.

- The stall pitch determines the number of crosswalls, lintels, and tiled roof
  bays. Shops open toward the court rather than through the rear wall.
- The pavilion radius follows the shorter court dimension, leaving circulation
  on both sides. Larger pavilions gain column stations in multiples of four.
  Stone drums sit between separate bases and capitals; timber ring beams and
  radial rafters carry a faceted tile roof. The stepped floor is laid in stone units.
- The seed varies stall spacing, pavilion radius, and roof rise. Finish options
  are `red-brick-and-limestone` and `buff-brick-and-sandstone`.
- The envelope is 16–30 m wide, 5–9 m tall, and 16–42 m deep. Rule checks count
  the column and lintel members and probe clearance in the court and at the shops.
  The model omits shop fittings and does not certify structural stability.

```sh
blockn make roman-tholos-macellum --width 20.8 --height 6.7 --depth 24.2 \
  --seed 23 --variant buff-brick-and-sandstone --bundle market
```

### Norwegian timber naust — `norwegian-timber-naust`

A western Norwegian shore boathouse: an open gable faces the water, two
inclined timber haulway runners climb into the shed on stacked granite pads,
and paired rafters and purlins carry staggered slate courses. Longer sheds
add frames and runner spans; wider roofs add slate courses and purlins. The
seed varies frame spacing, roof pitch, and the boarded or louvered land gable.
Finishes are oxide red and slate or silvered pine and slate. Supported
width, height and depth are **4.8–8 m**, **4.7–7 m**, and **8–24 m** respectively.
The model omits shore terrain, doors, and winch equipment.

```sh
blockn make norwegian-timber-naust --width 6.4 --height 5.9 --depth 15.3 \
  --seed 23 --variant silvered-pine-and-slate --param land-gable=louvered --bundle naust
```

### Egyptian stepped nilometer — `egyptian-stepped-nilometer`

An open masonry flood gauge inspired by Nile works that used stairs and a
marked staff to read river levels. It combines these features in a procedural
section, not a reconstruction of a particular monument. A broad ashlar stair
descends to a paved basin. Twin lintelled inlets open through the river-facing
wall, and longer marks on the granite staff distinguish whole metres above
the basin datum from quarter-metre divisions. The markings are illustrative,
not a reproduction of historic units or inscriptions.

- Taller wells add uniform risers, wider wells add tread stones, and deeper
  wells extend the basin rather than stretching the steps. Seeds vary riser
  count and tread depth within bounded ranges.
- Width **4.5–8 m**, height **3–5.5 m**, depth **13–23 m**. Finishes are
  `limestone-and-red-granite` and `sandstone-and-grey-granite`.
- Checks cover stair completeness and clearance along the stair, basin
  approach, and both inlet throats. No river terrain or water is simulated.

```sh
blockn make egyptian-stepped-nilometer --width 6.4 --height 4.3 --depth 16.2 \
  --seed 23 --variant sandstone-and-grey-granite --bundle nilometer
```

## Najdi courtyard guesthouse

`najdi-courtyard-guesthouse` is a single-storey interpretation of central
Arabian earthen courtyard architecture. Guests enter through a thick adobe
street wall into a shaded gallery. Four flat terraces frame an open paved
court; high triangular perforations admit light without exposing the gallery
at eye level. The façade is crowned by a rhythm of pale triangular merlons.

- Wider and deeper plans add post-and-girder bays, palm-timber joists, and
  adobe courses rather than enlarging a fixed model. Seed variation controls
  gallery depth, post spacing, and the rhythm of the triangular openings.
- Width **9–19 m**, height **3.7–5.4 m**, depth **10–23 m**. Finishes are
  `ochre-earth-and-palm` and `pale-earth-and-dark-timber`.
- Checks cover gallery support stations, the street doorway, and the
  open-to-sky court. The model does not simulate ventilation or drainage.

```sh
blockn make najdi-courtyard-guesthouse --width 13.4 --height 4.6 --depth 16.2 \
  --seed 23 --variant pale-earth-and-dark-timber --bundle najdi
```

## Roman water distribution castellum

`roman-water-distribution-castellum` models the junction between an aqueduct
and a town's distribution network. A higher, open inlet feeds a pink-lined
settling basin. Three separate lintelled outlets leave the opposite wall and
feed descending, masonry-supported channels. The outlet sills sit above the
basin floor, leaving a low pocket for sediment. The three-way layout evokes
Vitruvius's distribution scheme; this is not a reconstruction of a specific
site or a hydraulic simulation.

The supported envelope is **5–12 m wide, 1.65–3.5 m tall, and 8–20 m deep**.
Larger envelopes add masonry courses and units while preserving the throat
sizes and three branches. The seed varies branch spacing and basin length.
Choose `limestone-and-pink-lining` or `brick-and-pink-lining`.

```sh
blockn make roman-water-distribution-castellum --width 7.6 --height 2.65 --depth 12.8 \
  --seed 23 --variant brick-and-pink-lining --bundle castellum
```

## Roman brick columbarium

`roman-brick-columbarium` models a Roman funerary chamber with ranks of blind
urn niches. Three masonry walls face the central aisle; the near wall and
roof are omitted to expose the interior. Every niche has a stone sill,
recessed back panel, and seven individual brick voussoirs. Above the arch,
cut infill blocks follow the same chords as the voussoirs.

Larger plans add complete niche bays, and taller walls add rows instead of
scaling the openings. The seed varies bay and row spacing, including the rhythm of neighboring bays. Choose red brick
with limestone or buff brick with pale lime plaster lining. Supported
size: 4–9 m wide, 2.6–5.2 m high, and 4–12 m deep.

```sh
blockn make roman-brick-columbarium --width 4.8 --height 2.9 --depth 5.2 \
  --seed 23 --variant buff-brick-and-plaster --bundle columbarium
```

## Roman street tabernae

`roman-street-tabernae` is a Pompeian-inspired row of independently entered
street shops. A low stone threshold and a broad opening under an oak lintel
face the street. Shared masonry walls separate the units. Inside each shop, a
ladder reaches a rear loft on individual timber joists, leaving the front open
up to the lean-to roof. Oak rafters and battens carry rows of flat terracotta
tegulae with raised imbrices over their longitudinal joints.

The grammar supports 7–28 m of frontage, 4.4–6.6 m of height, and 5–9 m of depth.
Wider frontages add complete tenancies, deeper shops add loft joists and tile
rows, and taller shops add masonry courses without enlarging the entrances.
The seed varies the bay rhythm, opening height and roof pitch. Choose
`red-brick-and-terracotta` or `lime-plaster-and-terracotta`. The plaster finish
is represented by color over the brick, not a separate mass-bearing layer. The shopfronts are
shown open, without shutters or fixtures; this is a procedural reconstruction,
not a survey of a specific building.

```sh
blockn make roman-street-tabernae --width 10.2 --height 4.8 --depth 5.6 \
  --seed 23 --variant lime-plaster-and-terracotta --bundle tabernae
```

## Roman communal latrine

`roman-communal-latrine` is an interpretive cutaway of Roman public sanitation,
not a reconstruction of a specific site. Two stone benches flank a paved aisle.
Each seat is an individual slab with a circular through-hole over a drain that
passes through the rear wall. Shallow wash gutters beside the aisle are modeled
separately from the deeper drains. The roof and front wall are omitted to expose
this section; water supply and flow are not simulated.

Depth and seed determine the number of seat bays; the seat holes, bench section,
and gutter widths stay fixed. Width changes the aisle, and height adds courses
to the enclosure. The supported envelope is 4–8 m wide, 2–4 m tall, and
4–12 m deep. Finishes are brick with marble or limestone with sandstone.

```sh
blockn make roman-communal-latrine --width 5.5 --height 2.9 --depth 7.4 \
  --seed 23 --variant limestone-and-sandstone --bundle latrine
```

## Roman single-bay triumphal arch

`roman-single-bay-triumphal-arch` models a Roman commemorative gateway: paired
masonry piers on projecting plinths carry a semicircular barrel of individual
voussoirs. A projecting impost marks the spring line; cornice bands frame an attic
with blank stone panels where inscriptions would go. This is a typology, not
a reconstruction of a specific monument.

The opening radius is constrained by both width and height; the seed varies
the span inside those limits. A larger span adds voussoirs, and greater depth
adds full barrel rings. Taller proportions leave more room for the attic
without elongating the arch stones. The supported envelope is 7–13 m wide,
8–15 m tall, and 3–7 m deep. Finishes are limestone with marble trim or tuff
with limestone trim.

```sh
blockn make roman-single-bay-triumphal-arch --width 9 --height 11 --depth 4.5 \
  --seed 23 --variant tuff-and-limestone --bundle triumphal-arch
```

## Gothic cloister walk

`gothic-cloister-walk` builds one open-ended range of a medieval cloister, not
an entire quadrangle. The court side is a pointed masonry arcade; the sheltered
side is an ashlar wall. Two circular arcs define each pointed opening, with
separate cut voussoirs, projecting imposts and stone infill under an oak roof.
The lean-to falls toward the courtyard and leaves the paved walk open end to end.

Depth adds complete arcade bays and rafters; width changes the roof span and
adds roofing courses. The seed varies bay spacing and roof pitch subject to
headroom and masonry constraints. Width is 3–6 m, height 4.8–8 m, and depth
7–32 m. Finishes are limestone with slate or sandstone with clay tiles.

```sh
blockn make gothic-cloister-walk --width 4.4 --height 6.2 --depth 14 \
  --seed 23 --variant sandstone-and-clay --bundle cloister
```

### Gothic octagonal chapter house

`gothic-octagonal-chapter-house` models an English Gothic meeting room using
an eight-sided plan, seven open pointed lights and one pointed entrance.
The sides meet through mitred ashlar courses and stepped corner buttresses;
stone benches face a central drum-built pier supporting the timber roof.
Each principal rafter follows a hip. Common rafters and tile courses increase
as the octagon widens, while opening sizes stay human-scaled. The seed varies
opening span and roof rise. The lights are unglazed and the model is not a
structural analysis or a reconstruction of any one monument.

- **Envelope:** 8–14 m wide and deep, 8–13 m high.
- **Variants:** `limestone-and-slate`, `sandstone-and-clay`.

```sh
blockn make gothic-octagonal-chapter-house --width 10 --height 10 --depth 11 \
  --seed 23 --variant sandstone-and-clay --bundle chapter-house
```

### Gothic flying-buttress nave

`gothic-flying-buttress-nave` is a roofless cutaway of a Gothic nave range.
A pointed arcade opens into the side aisles below unglazed clerestory lights.
At each bay division a pair of quarter-circle masonry flyers crosses the
side aisles, meeting the upper nave walls and landing on stepped outer
piers with pinnacles. Each curved ring is assembled from separate voussoirs.
The cutaway shows how the elements meet; it does not model vault thrust or
predict stability.

Longer ranges gain complete bays, wider ranges gain more stones along each
flyer, and taller ranges gain masonry courses. The seed varies bay spacing.
The envelope is 10–16 m wide, 9–15 m high, and 9–27 m deep. Finishes are
`pale-limestone` and `rose-sandstone`.

```sh
blockn make gothic-flying-buttress-nave --width 12.4 --height 11.3 --depth 15.8 \
  --seed 23 --variant rose-sandstone --bundle gothic-nave
```

### Medieval machicolated curtain

`medieval-machicolated-curtain` builds a straight castle wall range in
running-bond masonry. Four overlapping stone corbels at every station
carry lintels beneath the projecting crenellated parapet. The wall-walk
has real open floor slots between those corbels, not recesses carved into
its façade. The exposed ends show how the deck and inner guard meet the wall.

Longer walls gain complete corbel bays; taller walls gain masonry courses.
The seed varies bay spacing; wider walls broaden the walk without widening
its floor slots. Width measures the full cross-wall envelope and depth is
length along the wall. This is a visual model, not a structural assessment.

- **Envelope:** 2.8–4.5 m wide, 6–12 m tall, 7–28 m long.
- **Variants:** `honey-limestone`, `red-sandstone`.

```sh
blockn make medieval-machicolated-curtain --width 3.4 --height 8.6 --depth 13.5 \
  --seed 23 --variant red-sandstone --bundle machicolated-curtain
```

### Roman arcaded nymphaeum

`roman-arcaded-nymphaeum` takes its cue from Roman monumental public
fountains such as the Nymphaeum at Jerash: a dominant central niche, mirrored
subsidiary niches, and a shared receiving basin. The generator builds blind
recesses in coursed masonry with separate voussoirs, a projecting cornice,
and open stone outlet channels above the basin. It shows the fountain dry;
it does not model plumbing behind the façade or simulate flow.

Wider façades gain complete pairs of niches. Taller façades gain masonry
courses; deeper plans enlarge the basin without lengthening the outlets.
The seed chooses a `compact` or `broad` niche rhythm, which you can also pin.

- **Envelope:** 8–18 m wide, 4–8 m high, 4–8 m deep.
- **Variants:** `limestone-and-marble`, `brick-and-limestone`.

```sh
blockn make roman-arcaded-nymphaeum --width 12 --height 5 --depth 6 \
  --seed 23 --variant brick-and-limestone --param niche-rhythm=broad --bundle fountain
```

## Roman semicircular theater

`roman-semicircular-theater` follows the Roman theater plan: a semicircular
*cavea* (seating bank) faces a raised stage across an open orchestra. Individual
stone seating blocks cap shallow concrete lifts. Radial aisles interrupt the
seating and provide two stair treads per row. Pilasters and an entablature mark
an abbreviated *scaenae frons* behind the stage. This model omits the full-height
stage house and underground circulation; it does not model acoustics or capacity.

Taller theaters add seating rows; wider theaters add blocks along the curved
rows. Narrow, tall layouts reduce tread depth to preserve the orchestra. The
seed varies tread depth and selects three or five radial aisles; pin the latter
with `cavea-rhythm`. Dimensions are 24–36 m wide, 3.4–5.6 m high, and 23–32 m deep.

```sh
blockn make roman-semicircular-theater --width 30 --height 4.6 --depth 27 \
  --seed 23 --variant brick-and-limestone --param cavea-rhythm=three-aisles --bundle theater
```

## Gothic quadripartite vault

`gothic-quadripartite-vault` models an open Gothic aisle, not a complete church.
Clustered stone piers gather the diagonal ribs, transverse arches and formerets
(the ribs along the sides). Each bay has four masonry web sectors and a pendant
boss where the diagonals meet. The model exposes the vault from above and below;
it does not model the exterior roof or the buttressing needed to resist thrust.

Longer aisles add complete bays. Larger spans gain stone joints, concentrated
near the steep springers. Seeds vary bay spacing and select a slender or bold
rib profile. Choose pale limestone or rose sandstone. The supported envelope is
5–9 m wide, 6–11 m high, and 9–24 m deep.

```sh
blockn make gothic-quadripartite-vault --width 7 --height 8 --depth 15 \
  --seed 23 --variant rose-sandstone --param rib-profile=bold --bundle vault
```

### Roman compluvium atrium

`roman-compluvium-atrium` builds the central hall of a Roman house, not the
entire domus. Four tiled roof fields fall inward toward the *compluvium*;
a recessed, stone-lined *impluvium* extends beyond the drip edge on all sides.
Coursed brick walls, a timber entrance lintel, tapering rafters and a timber
frame around the opening are separate members. The model is dry and does not
simulate drainage or roof loads.

The envelope is 6–10 m wide, 4–7 m tall and 7–13 m deep. Larger plans gain
roof courses and rafters without enlarging the doorway or rain opening. The
seed varies the roof fall and selects the opening size unless pinned. Choose
`lime-plaster-and-marble` (plastered brick appearance) or `red-brick-and-limestone`.

```sh
blockn make roman-compluvium-atrium --width 8 --height 5 --depth 10 \
  --seed 23 --variant red-brick-and-limestone --param rain-opening=broad --bundle atrium
```

### Romanesque wheel-window gable

`romanesque-wheel-window-gable` builds a church façade fragment inspired by
Italian Romanesque wheel windows, not a complete church. Tapered stone spokes
join a carved hub to a ring of individual wedge stones. Cut stones bond the
ring into the surrounding wall, and inclined coping caps the gable. The
radial lights are open through the wall, without glass.

The supported envelope is 4–8 m wide, 5–9 m high and 0.48–0.85 m thick.
Wider or taller façades gain masonry units; the wheel radius varies by seed
and is capped to leave masonry beneath it. Seeds select eight or twelve
lights unless pinned with `wheel-rhythm`. Choose `ivory-limestone` or
`rose-sandstone`.

```sh
blockn make romanesque-wheel-window-gable --width 6 --height 7 --depth 0.64 \
  --seed 23 --variant rose-sandstone --param wheel-rhythm=twelve-lights --bundle wheel
```

### English Gothic double bellcote

`gothic-double-bellcote` builds the bell-bearing gable of a small medieval
church, not the nave beneath it. Two-centred arches are laid with individual
voussoirs over three piers. Oak headstocks seat into the jambs; hollow cast
bronze bells hang above a clear sill. Coursed masonry and cut coping close
the steep gable. The model does not simulate ringing or include a clapper.

Larger façades gain masonry courses and cut stones. The seed varies the clear
span, and the `arch-profile` can be pinned to `drop` or `lancet`. The bells
shrink if necessary to leave space above the sill in low, broad layouts.
Choose `ivory-limestone` or `honey-sandstone`. The envelope is 3.2–5.6 m wide,
3.6–6 m tall and 1–1.6 m deep.

```sh
blockn make gothic-double-bellcote --width 4.4 --height 4.8 --depth 1.25 \
  --seed 23 --variant honey-sandstone --param arch-profile=lancet --bundle bellcote
```

## Pompeian stepping-stone street

`pompeian-stepping-stone-street` models a Roman streetscape after Pompeii:
individual basalt setts crown the carriageway between raised sidewalks, and
stepping stones meet sidewalk level without filling the gaps between them.
The model shows paving and crossing geometry, not a buried sewer or a verified
cart clearance. It can stand alongside the Roman street shops as a separate asset.

Width adds independently laid setts and, when space permits, crossing stones.
Depth adds courses and sidewalk flags. The seed varies the camber, paving rhythm,
and choice of one central or two spaced crossings. Choose limestone or tuff for
the sidewalk flags; both use limestone curbs and basalt road surfaces.
The supported envelope is 5–9 m wide, 0.40–0.72 m high, and 6–24 m long.

```sh
blockn make pompeian-stepping-stone-street --width 6.4 --height 0.52 --depth 12 \
  --seed 23 --variant basalt-and-tuff --param crossings=paired --bundle street
```

### Gothic vice stair turret

`gothic-vice-stair-turret` models a compact spiral stair of the kind used to
connect floors in medieval churches and castles. Each wedge-shaped tread and
its segment of the central newel are carved as one stone. The rear half of the
coursed turret survives in the model; the front half is cut away to expose the
stair. Width and depth set the rectangular paved base, while the shorter side
limits the circular turret diameter.

Height adds risers rather than stretching a fixed staircase. The seed varies
the target riser height and the number of treads per turn; `hand` can pin the
ascent direction as viewed from above. The dimension range is 3.4–4.6 m wide
and deep, and 3.8–8 m tall. The model stops at the upper tread: it has no upper
landing or guardrail and is not a buildable stair specification.

```sh
blockn make gothic-vice-stair-turret --width 4.1 --height 6.2 --depth 4.4 \
  --seed 23 --variant red-sandstone --param hand=counterclockwise --bundle vice
```

### Roman domestic peristyle

`roman-domestic-peristyle` models the garden court of a Roman house, inspired by
Pompeian peristyles. Four columned walks surround an open central court. The
columns share single corner stacks and are assembled from individual bases,
stone drums, and capitals. Timber architraves and rafters carry terracotta tiles
that fall toward the court and meet along mitered corners. This is the peristyle
alone, not the rooms of a complete domus or a drainage simulation.

Wider and deeper plans add bays and roof tiles; height adds drum courses. The
seed varies the bay pitch and roof fall. Pin `gallery-depth` to `compact` or
`deep`, and choose limestone or marble columns. The envelope is 9–16 m wide,
4–6 m tall, and 10–20 m deep.

```sh
blockn make roman-domestic-peristyle --width 12 --height 4.5 --depth 15 \
  --seed 23 --variant marble-and-terracotta --param gallery-depth=deep --bundle peristyle
```

### Roman *opus spicatum* pavement

`roman-opus-spicatum-pavement` builds a bordered pavement from individual
fired-clay bricks, cut stone edging flags, and coursed limestone bedding. The
brick field uses a repeating pair of perpendicular bricks with a 2:1 nominal
proportion. Bricks at the perimeter are cut to fit the fixed-width stone
border. Larger pavements gain more bricks and flags rather than stretching the
pattern. The seed varies nominal brick size and chooses a brick lay unless
pinned: `diagonal` places the herringbone at 45° to the border, and `square`
aligns its two brick directions with the sides.

Supported envelopes are 2–5 m wide, 2–7 m deep, and 0.12–0.32 m thick. Choose
`red-brick-and-limestone` or `buff-brick-and-tuff`. The generated meshes show a
dry, close-jointed finish; they do not model mortar or pavement loading.

```sh
blockn make roman-opus-spicatum-pavement --seed 23 --variant buff-brick-and-tuff \
  --param brick-lay=diagonal --bundle pavement
```

### Roman *opus sectile* floor

`roman-opus-sectile-floor` is a mesh architect inspired by Roman cut-stone
inlay. Individual slabs form a geometric field of regular octagons and square
insets turned on the diagonal. Half- and quarter-insets finish the field at a
marble border, above a stone bed. This is fitted slab work, not a small-tessera
mosaic or a herringbone brick bond.

The seed sets the nominal panel pitch. Wider or deeper floors add complete
panel rows when they fit; the border absorbs the remaining space. Choose
`light-field` for all-marble octagons or `checkerboard` to alternate marble
and accent stone. Supported sizes are 2.4–7 m wide, 2.4–9 m deep, and
0.12–0.30 m thick. Accent stones are basalt or red-toned granite.

```sh
blockn make roman-opus-sectile-floor --seed 23 --variant marble-and-granite \
  --param inlay-rhythm=checkerboard --bundle inlay
```

### Gothic stone choir screen

`gothic-stone-choir-screen` generates a straight run of open stone choir
enclosure: a solid coursed dado, moulded sill and impost bands, and pointed
lancets beneath a projecting coping. This is a screen panel run, not a whole
choir enclosure with returns and doors. Each pointed head is drawn from two
circular arcs and built from individual voussoirs with fitted spandrel stones.

Wider runs gain complete bays; taller runs gain masonry courses and taller
jambs without stretching the arch stones. Seeds vary the target bay pitch;
choose `drop` or `lancet` to fix the arch profile. Width is 3.6–12 m, height
2.8–5 m and depth 0.50–0.82 m.

```sh
blockn make gothic-stone-choir-screen --seed 23 --variant honey-sandstone \
  --param arch-profile=lancet --bundle choir-screen
```

## Roman barrel-vaulted drain (`roman-barrel-vaulted-drain`)

This dry, open-ended section models the construction logic of a Roman masonry
sewer rather than reconstructing a specific phase of the Cloaca Maxima. A dished
invert collects toward the center, coursed abutments carry the springers, and
individual radial stones close the barrel. Adjacent angular lanes stagger their
joints by half a bed; the short end stones complete the bond at the section cuts.
The crown runs through a keystone lane rather than a continuous joint at the apex.

Width (1.8–3.2 m) adds vault lanes as the barrel opens, height (2.4–4 m) raises the
springing on coursed abutments, and depth (3–16 m) adds beds without stretching
stones. A seed varies the target bed length. Use `tuff-and-basalt` or
`limestone-and-brick`. The generator checks that all wedge positions are occupied
and samples end-to-end clearance. It does not model burial, loading, or flow.

```sh
blockn make roman-barrel-vaulted-drain --seed 23 --variant limestone-and-brick --bundle drain
```

## Flemish crow-stepped gable (`flemish-crow-stepped-gable`)

A standalone street façade inspired by Low Countries brick townhouses. Coursed
brickwork rises in mirrored steps, with dressed stone capping only the exposed
shoulders and crown. The street windows and centered loft light are open through
the wall, with projecting sills and lintels seated into the jambs. This is the
front wall, not a complete house or roof.

Width (4.8–12 m) adds window bays and, where height permits, more steps. Height
(6–11 m) adds masonry and limits how finely the gable can step. Depth (0.45–1 m)
sets wall thickness, not window span. The seed varies the target window spacing
and selects `broad` or `fine` steps unless you pin the rhythm.

```sh
blockn make flemish-crow-stepped-gable --seed 23 \
  --variant buff-brick-and-sandstone --param step-rhythm=fine --bundle gable
```

## English oak lychgate (`english-oak-lychgate`)

An open shelter inspired by English churchyard entrances. Low coursed stone
plinths carry oak posts and side benches. Knee braces meet transverse ties below
paired rafters, and the pitched roof is laid in staggered tile courses. The
processional way between the benches is open from end to end; no gate leaves or
enclosing walls are modeled.

Depth (3.2–7.2 m) adds complete frames and bench bays. Width (3.4–5.6 m) opens
the passage and adds roof courses. Height (4.2–6.1 m) sets the ridge; low, wide
builds reduce the pitch to preserve headroom. Seeds vary the target frame
spacing and pitch. Use `steep` or `moderate` for the target roof profile, with
`limestone-and-clay` or `sandstone-and-slate` for the finish.

```sh
blockn make english-oak-lychgate --seed 23 --variant sandstone-and-slate \
  --param roof-pitch=moderate --bundle lychgate
```

## Medieval splayed mural gallery (`medieval-splayed-mural-gallery`)

An open-ended cutaway through a passage in a medieval castle wall. The exterior
lights have narrow faces and open into wider interior embrasures, formed by
individual tapered stones. Solid stone lintels close the heads. Stone flags pave
the passage beneath an oak joist and board deck. The generator checks for missing
reveal stones, missing lintels, and blocked sightlines; it does not model structural loads.

Depth (4.8–13.2 m) adds complete bays, with seed-driven variation in spacing.
Width (2.4–3.2 m) expands the passage without widening the exterior lights.
Height (2.65–3.9 m) adds masonry above them. Choose `grey-limestone` or
`golden-sandstone` and pin `reveal-profile` to `narrow` or `broad` if desired.

```sh
blockn make medieval-splayed-mural-gallery --seed 23 --variant golden-sandstone \
  --param reveal-profile=broad --bundle gallery
```

### Roman fish-salting vats — `roman-fish-salting-vats`

A roofless battery of rectangular vats inspired by Roman coastal fish-processing
sites such as Baelo Claudia. Adjacent vats share coursed masonry partitions.
Each well has a separate mortar floor and side lining, with mitered, two-slope
coves modeled at the floor junction. The pink finish evokes crushed-ceramic
hydraulic mortar (*opus signinum*); the material registry uses lime mortar as
its physical proxy. No waterproofing or fermentation is simulated.

Width (4.4–8 m) and depth (4.4–13.5 m) add complete vats once the seeded target
pitch is exceeded. Height (1.05–1.85 m) changes wall depth while foundation,
partition and cove dimensions stay fixed. Choose `compact` or `broad` spacing
and `limestone-and-red-mortar` or `tuff-and-pale-mortar` finishes.

```sh
blockn make roman-fish-salting-vats --seed 23 --variant limestone-and-red-mortar \
  --param vat-rhythm=compact --bundle salting-works
```

### Roman stepped bath pool — `roman-stepped-bath-pool`

An open-air bath pool (*natatio*) shown dry, with coursed retaining masonry,
a fitted slab lining and a full-width stair entering from one short end.
The stair starts flush with the coping and descends in equal risers to the
basin floor. Each tread is assembled from fitted slabs over masonry, not
modeled as a single sculpted stair mesh.

Width (4.5–8 m) adds slabs across the treads; height (1.2–2.1 m) adds steps
so risers stay at or below 18 cm. Depth (7–16 m) extends the clear basin
rather than stretching the stair. Choose `long-tread` or `short-tread`,
with small seeded changes in tread depth, and either `brick-and-marble`
or `limestone-and-terracotta`. The checks verify tread fit and clearance;
they do not simulate water, drainage or retaining loads.

```sh
blockn make roman-stepped-bath-pool --seed 23 --variant limestone-and-terracotta \
  --param entry-profile=short-tread --bundle pool
```

### Gothic stepped sedilia — `gothic-stepped-sedilia`

A standalone sanctuary wall section with three recessed clergy seats, inspired
by medieval English Gothic sedilia. The seat tops step from 42 to 60 cm, with
individual fitted slabs, coursed piers, projecting impost blocks and pointed
canopies built from wedge stones. The recesses are closed by a coursed back
wall; these are sheltered seats, not through-openings.

Width (3.1–4.5 m) gives the three bays more space while capping the seat span.
Height (2.65–3.8 m) raises the canopies without changing seat heights, and depth
(.8–1.15 m) deepens the recesses. The seed varies seat width; choose
`high-left` or `high-right` and `pale-limestone` or `red-sandstone`.

```sh
blockn make gothic-stepped-sedilia --seed 23 --variant red-sandstone \
  --param seat-order=high-right --bundle sedilia
```

### Pompeian rotary mill court — `roman-rotary-mill-court`

An open cutaway of the milling floor of a Roman bakery (*pistrinum*), inspired
by the hourglass mills found at Pompeii. Each station has a fixed conical
basalt stone (*meta*) under a hollow upper stone (*catillus*), a dressed stone
plinth, and opposed oak handles. The upper bell forms an open grain hopper;
the lower bell fits over the fixed cone. This is a static reconstruction of
the milling area, not a complete bakery or a working mill simulation.

Choose limestone flags or terracotta pavers, and one axial row or two rows
flanking a clear central aisle. Longer courts add complete mill stations;
wider courts expand the circulation and add paving units. The seed controls
station spacing and millstone diameter without stretching stones with the plan.
Supported dimensions are 5.5–10 m wide, 1.25–1.65 m high, and 6.5–17 m deep.

```sh
blockn make roman-rotary-mill-court --seed 23 --variant terracotta-pavers \
  --param mill-layout=paired-rows --bundle mill-court
```

### Roman updraft tile kiln — `roman-updraft-tile-kiln`

A rectangular kiln cutaway based on the Roman updraft type: a lower stoking
chamber feeds an upper firing chamber through a perforated clay floor.
Segmental arches of individual wedge bricks sit on sloping skewbacks and
carry the firing-floor tiles. The front and top are left open to show the
stoking chamber and the floor ports; this is not a working kiln design or an
airflow simulation.

Longer kiln plans add complete support bays. Wider plans add arch bricks
and rows of ports without widening the ports. The seed varies arch spacing;
choose `close-spaced` or `wide-spaced` flues, with `red-brick-and-tuff` or
`buff-brick-and-limestone`. Supported dimensions are 2.6–4.2 m wide,
2.9–4.3 m high, and 3.2–7.2 m deep.

```sh
blockn make roman-updraft-tile-kiln --seed 23 --variant buff-brick-and-limestone \
  --param flue-rhythm=wide-spaced --bundle kiln
```

### Roman tessellated mosaic — `roman-opus-tessellatum-floor`

Unlike *opus sectile*, which cuts slabs to the outlines of the design, this
*opus tessellatum* floor draws geometric motifs with individual square stone
tesserae. A dark–light–dark border closes at all four corners. The centered
field repeats complete stepped lozenges or four-petal rosettes, with fitted
marble flags taking up the space between the border and the room edges.

The seed varies the tessera gauge (about 4.4–5.2 cm); changing the room size
adds whole repeats without scaling the stones. This is a coarse decorative
pavement, not a reconstruction of a specific excavated mosaic. Supported
sizes are 1.55–3.5 m wide, 0.10–0.24 m thick, and 1.55–4.1 m deep.

```sh
blockn make roman-opus-tessellatum-floor --seed 23 \
  --variant marble-and-red-limestone --param motif=four-petal-rosettes --bundle mosaic
```

### Roman reticulate masonry — `roman-opus-reticulatum-wall`

This standalone wall models *opus reticulatum*: small tuff blocks present
square faces turned diagonally, with narrower tails against a Roman concrete
core. Both faces carry the net pattern. Half-units close the field against
coursed brick returns, a brick base, and a brick cap. Recessed joints expose
the backing; the model does not simulate mortar or structural strength.

Wider or taller walls gain complete diagonals at a fixed stone gauge for
that seed; extra depth goes into the core. Choose `fine-net` or `broad-net`,
with `golden-tuff-and-red-brick` or `grey-tuff-and-buff-brick`. Supported sizes
are 2.2–6 m wide, 1.4–3.2 m high, and 0.42–0.82 m deep.

```sh
blockn make roman-opus-reticulatum-wall --seed 23 \
  --variant grey-tuff-and-buff-brick --param net-gauge=broad-net --bundle wall
```

### Roman domed bread oven — `roman-domed-bread-oven`

Inspired by the raised masonry ovens of Pompeian bakeries, this standalone oven
has a coursed stone podium, a brick hearth with a working apron, and a hollow,
low-domed baking chamber. Radial brick beds step inward toward a solid crown.
The loading mouth interrupts the two lowest courses and is bridged by a fitted
lintel. The mouth is actual open geometry, not a dark patch on a solid dome.

Width and depth determine how much chamber fits on the podium while keeping an
apron; taller ovens add dome courses rather than stretching the bricks vertically.
The seed varies chamber radius and selects a narrow or wide mouth unless pinned.
The two palettes are tuff with red brick and limestone with buff brick.

```sh
blockn make roman-domed-bread-oven --seed 23 --variant limestone-and-buff-brick \
  --param loading-mouth=wide-mouth --bundle oven
```

This is architectural geometry, not a working thermal or structural model.

### Gothic sanctuary piscina — `gothic-recessed-piscina`

This standalone sanctuary wall fragment models the medieval basin used to
rinse liturgical vessels. A pointed arch of fitted voussoirs frames a recessed
bowl carved from a single stone. Its sloping interior leads to an open bore;
the projecting corbel supports the rear of the bowl without plugging the bore.
The cutaway stops below the bowl rather than modeling a drain to the ground.

Wall height adds masonry without raising the bowl. Width changes the jambs
and recess up to a capped span; the seed varies the recess gauge. Choose a
low pointed `drop` arch or a taller `lancet` and either `pale-limestone` or
`honey-sandstone`. Supported dimensions are 1.15–2.4 m wide, 1.95–3.2 m high,
and 0.65–1.05 m deep.

```sh
blockn make gothic-recessed-piscina --seed 23 --variant honey-sandstone \
  --param arch-profile=lancet --bundle piscina
```

### Medieval castle draw-well — `medieval-castle-draw-well`

This courtyard wellhead uses staggered radial masonry courses beneath a projecting stone
coping. Fitted footing stones join a rectangular apron to the open circular bore. Two oak
posts carry an oak windlass drum with wrought-iron bearings and a hand crank.

Wider and deeper layouts add paving flags rather than stretching the well. Height changes
raise the windlass frame without raising the coping. The seed varies the bore within the
selected `compact` or `broad` profile; the broader bore adds joints to keep stone sizes
in proportion. Choose `limestone-and-oak` or `sandstone-and-oak`. This is a static wellhead,
not an underground shaft or a simulation of water or lifting loads.

```sh
blockn make medieval-castle-draw-well --seed 23 --variant sandstone-and-oak \
  --param bore-profile=broad --bundle well
```

### Gothic oak bell frame — `gothic-oak-bell-frame`

A freestanding cutaway of the timberwork inside a cathedral bell tower. Two
coursed stone strips carry oak sills and braced trestles. Iron journals run
from each oak headstock to bearings on the neighboring trestles. The bronze
castings have flared lips and open mouths rather than solid bell silhouettes.

Wider frames add whole bell bays. Extra height raises the bearings and adds
post length without elongating the bells; extra depth spreads the supports.
The seed varies bay spacing and bell gauge. Choose an `even-peal` of matching
castings or a `graded-peal` with progressively smaller bells, in
`limestone-and-oak` or `sandstone-and-dark-oak`. Supported dimensions are
3.6–8.4 m wide, 2.9–4.8 m high, and 2.5–4.1 m deep.

```sh
blockn make gothic-oak-bell-frame --seed 23 --variant sandstone-and-dark-oak \
  --param peal-layout=graded-peal --bundle bell-frame
```

The model depicts a stationary hanging, not bell motion, tuning, or tower loads.

### Roman schola exedra — `roman-schola-exedra`

A Pompeian-style open-air semicircular bench with a paved forecourt. Individual
radial ashlar blocks form the plinth, seat, back and coping. Adjacent courses
stagger their joints and finish with fitted end stones; the open side faces the
forecourt. This is a standalone architectural fragment, not a complete tomb.

Width and depth limit the seeded sweep radius; larger sweeps add radial stones
and larger forecourts add paving flags. Extra height adds back courses without
raising the seat above its 46 cm seating level. Choose `shallow-seat` (42 cm) or
`deep-seat` (54 cm) and `limestone-and-tuff` or `marble-and-travertine`.
Supported dimensions are 3.6–8.4 m wide, 1.05–2.1 m high and 2.7–6.4 m deep.

```sh
blockn make roman-schola-exedra --seed 23 --variant marble-and-travertine \
  --param seat-profile=deep-seat --bundle exedra
```

## Gothic Abbey Night Stair

In medieval abbeys, a night stair gave monks direct access from the dormitory
level to the church for night offices. `gothic-abbey-night-stair` models a
straight, open cutaway of the stair, not the adjoining church or dormitory.
Staggered masonry beds retreat by one going at each rise, carrying separate
stone treads and an upper landing. Stepped coping caps the two cheek walls
without encroaching on the flight.

- **Height** adds risers, each no higher than 18 cm. Overall height includes
  the cheek coping, 62 cm above the upper landing.
- **Width** adds slabs across the stair while keeping the cheeks 34 cm thick.
  Extra **depth** extends the approach and landing, not the treads.
- Pick `compact-going` or `easy-going`; the seed varies the going slightly
  within the selected profile. Use `pale-limestone` or `red-sandstone`.
- Envelope: 2.2–3.8 m wide, 2.8–4.4 m high, 8.5–13 m deep. This is geometric
  reconstruction, not a code-compliant stair or a structural design.

```sh
blockn make gothic-abbey-night-stair --seed 23 --variant red-sandstone \
  --param flight-profile=easy-going --bundle night-stair
```

### Medieval portcullis bay — `medieval-portcullis-bay`

This gatehouse cutaway models the medieval practice of sliding an oak grille
between grooves in massive masonry jambs. Alternating courses break the joints
in the piers; split rows of oak lintels leave the grille's lift slot open.
Individual stiles, back-fixed rails and wrought-iron shoes make up the grille.
In the raised configuration its shoes clear the passage head; in the lowered
configuration they reach the threshold. This depicts two static positions, not
the winch, upper gatehouse or a structurally rated gate.

Width (4.2–7.2 m) adds stiles while holding member sizes fixed. Height
(6–9 m) adds masonry courses, and depth (1.4–3.2 m) adds stones through the
jambs. The seed varies the passage width within the pier envelope. Choose
`limestone-and-oak` or `sandstone-and-oak`, and `raised` or `lowered`.

```sh
blockn make medieval-portcullis-bay --seed 23 --variant sandstone-and-oak \
  --param gate-position=raised --bundle gate
```

## Roman Prostyle Temple

`roman-prostyle-temple` models a complete small sanctuary in the Roman frontal
podium tradition: one axial stair, a deep columned porch, an enclosed cella
with an open doorway, and a tiled gable roof. The column order is confined to
one end; this is not a Greek-style colonnade wrapped around all four sides.
Individual tapered drums carry the architrave, sloping end stones fit the
pediments, and the roof is laid in staggered clay tiles over timber rafters.

- Choose `tetrastyle` (four columns) or `hexastyle` (six columns). Both leave
  a wider central intercolumniation aligned with the stair and cella door.
- Choose `travertine-and-clay` or `marble-and-clay`; both retain a travertine podium.
- Width sets out the front order and adds roof tile rows. Height changes the
  shaft drum count; depth extends the cella and adds rafter frames and tiles.
  The seed varies the roof pitch and rafter spacing.
- Supported envelope: 6.4–10.8 m wide, 5.6–8.4 m high, 8–14 m deep. This is
  a visual grammar, not a reconstruction of a specific temple or a load model.

```sh
blockn make roman-prostyle-temple --seed 23 --variant marble-and-clay \
  --param front-order=hexastyle --bundle temple
```

## Medieval Manorial Dovecote

`medieval-manorial-dovecote` models a complete gabled pigeon house in the
medieval manorial tradition. A low keeper's doorway and three high flight
holes serve different entrances. A projecting landing ledge sits below the
flight holes, and fitted stone shelves and dividers form blind nesting
recesses against three interior walls. The roof is assembled from oak
rafters, staggered tile courses, and separate ridge caps.

- Choose `aligned` or `staggered` nesting bays, in `limestone-and-clay` or
  `sandstone-and-slate`. The seed varies roof pitch and chooses the rhythm
  if it isn't pinned.
- More height adds nesting tiers; more depth adds nesting bays and rafters;
  more width adds bays along the back wall and courses on the roof.
- Supported envelope: 4–6 m wide, 5–8 m high, and 4–7 m deep. This is a visual
  architectural model, not a structural design or a bird-housing specification.

```sh
blockn make medieval-manorial-dovecote --seed 23 --variant sandstone-and-slate \
  --param nest-rhythm=staggered --bundle dovecote
```

## English Oak Market Hall

`english-oak-market-hall` is a complete open-sided market shelter inspired
by English timber market houses such as the one at Wymondham. Two rows of
stone-founded oak posts carry tie beams and longitudinal wall plates. Oak
knees brace both directions without enclosing the trading floor. Four tiled
roof slopes meet at a short ridge and are framed with common and hip rafters.

- Choose `straight-knees` or `bowed-knees`, with `limestone-and-clay` or
  `sandstone-and-slate`.
- Longer plans add whole frames and aisle bays. The seed varies bay spacing and
  roof pitch; low, wide halls use a shallower roof to preserve headroom. The
  longitudinal aisle and the crossings between posts stay clear.
- Supported envelope: 4.6–6.4 m wide, 4.6–6.8 m high, and 7.2–12 m deep. This is
  a visual grammar, not a survey reconstruction or a structural specification.

```sh
blockn make english-oak-market-hall --seed 23 --variant sandstone-and-slate \
  --param brace-profile=bowed-knees --bundle market-hall
```

## English Octagonal Market Cross

`english-octagonal-market-cross` builds an open civic shelter in the tradition
of polygonal English market shelters, such as the timber Yarn Market at
Dunster. Eight stone-founded oak posts and paired knees support a continuous
ring of wall plates. Eight roof hips meet below a finial, with fitted tiles
and jack rafters on every facet. It models a shelter, not a reproduction of
any particular monument.

- Choose `straight-hips` or `bell-cast`; the latter flares outward below a
  change in pitch. Material palettes are `limestone-and-slate` and
  `sandstone-and-clay`.
- Larger plans add paving flags, rafters, and roof tiles while preserving
  eight open bays. The seed varies roof rise; low envelopes preserve aisle
  headroom by reducing the pitch.
- Supported envelope: 5–8 m wide and deep, 4.8–7 m high. Unequal width and
  depth produce an elongated octagon, not stretched copies of the members.

```sh
blockn make english-octagonal-market-cross --seed 23 --variant sandstone-and-clay \
  --param roof-profile=bell-cast --bundle market-cross
```

## Roman Round Temple

`roman-round-temple` uses the Roman round peripteral plan seen at Tivoli and
in Rome: a circular masonry cella, a surrounding ring of columns, and a
single stair aligned with the door. The roof is a modeled timber-and-clay
cover, not a claim about the lost roof of any particular monument.

- The `twelve-columns` and `sixteen-columns` orders seat the roof bearings
  over stacked drums and reserve a wider entrance bay when needed.
- The smaller plan dimension governs the circular sanctuary; surplus width
  or depth goes to the paved forecourt. Increasing the diameter adds fitted
  platform flags and tiles. Low envelopes reduce roof rise before cutting
  into the door or the height of the ambulatory.
- Choose `travertine-and-clay` or `marble-and-clay`. The supported envelope
  is 8–13 m wide and deep, and 5.5–8 m high.

```sh
blockn make roman-round-temple --seed 23 --variant marble-and-clay \
  --param column-order=sixteen-columns --bundle round-temple
```

## Medieval Cloister Lavabo

`medieval-cloister-lavabo` models the freestanding wash pavilion found in
some medieval monastic cloisters. Four coursed stone piers carry braced oak
wall plates under a tiled hipped roof. The open bays let people approach
an elevated basin from all four sides. Fitted stone panels form a raised rim
and a bed pitched toward a central drain opening; underground plumbing is not
modeled.

- Select `eight-sided` or `twelve-sided` with `bowl-plan`, and choose
  `limestone-and-slate` or `sandstone-and-clay`.
- The smaller plan dimension governs the square pavilion. Extra width or
  depth becomes paved forecourt. Larger spans add tiles and rafters rather
  than enlarging the basin, and low envelopes reduce roof pitch before
  sacrificing headroom. The seed varies bowl diameter and roof pitch.
- Supported envelope: 4.6–8 m wide and deep, 3.9–6 m high.

```sh
blockn make medieval-cloister-lavabo --seed 23 --variant sandstone-and-clay \
  --param bowl-plan=twelve-sided --bundle lavabo
```

## Georgian estate icehouse

`georgian-estate-icehouse` models the masonry shell of a country-estate icehouse:
a circular storage well below a raised loading passage, with a corbelled brick cap
above it. The model omits the surrounding bank so the radial masonry and the
passage remain visible. It does not model drainage or thermal performance.

The `straight-well` and `tapered-well` profiles share the same chamber and
loading opening. The taper narrows toward the floor. The smaller plan dimension
sets the chamber diameter; spare depth extends the loading passage and spare
width extends the paved base. Larger caps add complete brick rings to keep the
inward step at or below 115 mm. The seed varies the chamber diameter inside the
footprint without resizing the loading opening.

```sh
blockn make georgian-estate-icehouse --seed 23 \
  --variant buff-brick-and-sandstone --param well-profile=tapered-well \
  --bundle icehouse
```

## Georgian estate orangery

`georgian-estate-orangery` builds a Georgian-inspired lean-to garden hall with
high sash windows facing south (`−Z`), a doorway on the central axis, and an
opaque masonry back wall. The side returns use level masonry courses cut to
the roof rake. Separate oak rafters, staggered roof tiles, and individually
framed panes make up the roof and south front.

Choose `six-light` or `eight-light` sashes in `red-brick-and-slate` or
`buff-brick-and-clay`. Wider plans add mirrored pairs of window bays rather
than stretching the panes indefinitely. The seed varies bay spacing and roof
pitch; low, deep halls reduce the pitch to preserve height at the front.
Supported envelope: 7–19 m wide, 4.2–6 m high, and 3.4–5.6 m deep. The model
does not simulate heating, sunlight, or moving sashes.

```sh
blockn make georgian-estate-orangery --seed 23 --variant buff-brick-and-clay \
  --param sash-pattern=eight-light --bundle orangery
```

## Roman barrel-vaulted mithraeum

`roman-barrel-vaulted-mithraeum` models a cave-like Roman Mithraic sanctuary
in section: opposed raised benches frame a central aisle terminating at a
stepped plinth. A brick barrel vault with staggered longitudinal joints
spans the chamber. The entrance end is open to reveal the interior; the
rear end is closed. Surrounding ground and cult sculpture are not modeled.
This is a typological interpretation, not a reconstruction of a single site.

Choose a lower `segmental` or higher `round-headed` vault in
`tuff-and-red-brick` or `limestone-and-buff-brick`. Vault rise is limited to
preserve headroom; longer plans add brick units without widening the aisle.
The seed varies aisle width and the target brick pitch. Supported envelope:
4–6.4 m wide, 3.5–5.2 m high, and 6–16 m deep.

```sh
blockn make roman-barrel-vaulted-mithraeum --seed 23 \
  --variant limestone-and-buff-brick --param vault-profile=round-headed \
  --bundle mithraeum
```

## Medieval warming-house hearth

`medieval-warming-house-hearth` models a fireplace assembly inspired by monastic
warming rooms. Coursed stone jambs carry a single dressed lintel; a brick
fireback closes the rear. Four tapered masonry faces form a hollow smoke hood
that meets an open rectangular brick flue. This is an architectural model,
not a smoke-draft simulation or a construction specification.

Set `hood-profile` to `low-hood` or `tall-hood`. The seed varies the fireplace
span within the range allowed by its lintel and bearings. Added height goes to
chimney courses; added depth goes to the paved approach. Width grows the cheek
masonry and paving rather than enlarging the firebox. Supported dimensions
are 3.6–6 m wide, 3.8–6 m tall, and 2–4.8 m deep.

```sh
blockn make medieval-warming-house-hearth --seed 23 \
  --variant sandstone-and-buff-brick --param hood-profile=tall-hood \
  --bundle warming-hearth
```

## Gothic passage triforium

`gothic-passage-triforium` builds an open-ended cutaway of a cathedral's intermediate wall gallery. A pointed subarcade screens the flagged passage from the nave; a coursed rear wall defines the other side. Individual wedge stones follow two circular arcs per opening, with fitted spandrel blocks above and a stone cornice. The surrounding nave, aisle roofs, and upper floor are outside this cutaway.

Width (5.8–14 m) adds full arcade bays instead of stretching stones. Height (3.3–5 m) adds courses above the openings, and depth (1.8–3.1 m) widens the passage without thickening the arcade. The seed varies the opening span; `arch-profile=drop-arch|lancet` selects the pointed head, and `pale-limestone` or `red-sandstone` sets the masonry palette.

```sh
blockn make gothic-passage-triforium --seed 23 --variant red-sandstone \
  --param arch-profile=lancet --bundle triforium
```

## Medieval castle window bay

`medieval-castle-window-bay` models a thick-walled chamber window as a masonry cutaway. The narrow exterior light widens toward the chamber, where two fitted stone seats face one another. Individual coursed stones follow the angled reveals, with a dressed stone head outside and fitted oak lintels inside. There is no glazing or surrounding chamber in the model.

Choose `close-splay` or `wide-splay` in pale limestone or red sandstone. The seed varies the exterior light. Wider bays add masonry beside the recess; taller ones add courses above it. Depth changes the length of the reveals without scaling the sill and seat heights.

```sh
blockn make medieval-castle-window-bay --seed 23 --variant red-sandstone \
  --param reveal-profile=wide-splay --bundle window-bay
```

## Medieval corbelled garderobe

`medieval-corbelled-garderobe` builds a castle-wall cutaway with a projecting
stone privy resting on two stepped corbel stacks. A lintelled doorway leads
from the interior to the chamber. Four fitted seat stones surround an opening
aligned with the opening in the flag floor, so the drop discharges clear of
the wall. The chamber has a slit light and a stone slab cover. The surrounding
rooms and ground are omitted; the model does not assess structural capacity.

Choose `three-offsets` or `four-offsets` in `pale-limestone` or `red-sandstone`.
The seed varies doorway width. The projection and chamber stay the same size:
extra height adds masonry below the chamber, and extra width or depth grows
the host wall. Supported dimensions: 3.2–6.4 m wide, 4.3–8.2 m tall, and
3.4–4.8 m deep.

```sh
blockn make medieval-corbelled-garderobe --seed 23 --variant red-sandstone \
  --param corbel-profile=four-offsets --bundle garderobe
```

## Roman aqueduct arcade

`roman-aqueduct-arcade` builds a freestanding reach of Roman water-supply
arcade. Coursed piers carry semicircular rings of wedge-cut voussoirs and
fitted spandrel stones. Above them, a mortar-lined channel (the *specus*)
falls 2 mm per metre toward the downstream end. Both ends are exposed;
choose `open-section` to see the lining or `covered-specus` for stone covers.

Longer reaches add whole arches, taller reaches add pier courses, and wider
reaches thicken the masonry without widening the 0.86 m waterway. The seed
varies the target bay pitch. Supported dimensions: 2.1–3.6 m wide, 6–12 m
high, and 12–36 m long. This is a geometric model, not a hydraulic or
structural simulation.

```sh
blockn make roman-aqueduct-arcade --seed 23 --variant tuff-and-pale-lining \
  --param channel-profile=covered-specus --bundle aqueduct
```

## Roman opus africanum wall

`roman-opus-africanum-wall` recreates a masonry bond found in Roman North Africa
and at sites such as Pompeii. The defining feature is a series of dressed stone
chains: upright blocks alternate with wider transverse binders that project into
the panels of smaller coursed stone on both faces. Recessed mortar joints make
the panel courses distinct from the dressed chains. The terminal binders close
the end returns, and a separate coping course finishes the top.

Choose `close-chains` or `open-chains` with `chain-spacing`, and
`limestone-and-tuff` or `sandstone-and-basalt` for the materials. Width adds chain
bays; height adds paired upright and binder lifts; depth thickens the backing
and through-stones without thickening the facings. The seed varies chain pitch
and panel joints. The supported envelope is 2.8–10 m wide, 1.6–4 m high, and
0.38–0.72 m deep. This is a visual masonry model, not a structural specification.

```sh
blockn make roman-opus-africanum-wall --seed 23 --variant sandstone-and-basalt \
  --param chain-spacing=open-chains --bundle africanum
```

## Medieval splayed battlement

`medieval-splayed-battlement` builds the crown of a straight castle curtain:
individual ashlar courses, a flagged wall-walk, continuous breastwork, and
coped merlons separated by open crenels. Each merlon has a narrow exterior
slit; fitted jamb stones widen it toward the walk. The supported envelope is
3.6–15 m wide, 2.5–6 m high, and 1.45–2.8 m deep. Width adds complete bays,
height adds masonry under the walk, and depth widens the walk without
stretching the parapet. Half-crenels terminate the straight repeat at each end.

Use `loop-profile` to choose `narrow-reveal` or `wide-reveal`. The seed changes
the bay pitch, crenel width, and exterior slit width. This is a visual wall
section, not a structural model or a complete castle enclosure.

```sh
blockn make medieval-splayed-battlement --seed 23 --variant red-sandstone \
  --param loop-profile=wide-reveal --bundle battlement
```

## Gothic stepped portal

`gothic-stepped-portal` models a Gothic chapter-house entrance as an open
masonry assembly. Two or three pointed arch orders spring from matching
recessed jambs. Each order is cut into individual voussoirs, and fitted
spandrel stones meet the outer arch before level courses resume above it.
The doorway is a clear opening, not a panel painted to resemble one.

The seed varies the clear span within a narrow range. Greater width and
height add wall courses and stones around the opening; extra depth extends
the flagged approach without stretching the arch orders. The supported
size is 3.6–8 m wide, 3.8–6 m high and 1.15–3.2 m deep. This is a portal
assembly, not a complete chapter house or a structural assessment.

```sh
blockn make gothic-stepped-portal --seed 23 --variant red-sandstone \
  --param arch-orders=three-orders --bundle portal
```

Use `two-orders` for the shallower reveal and `pale-limestone` for the lighter
stone palette.

## English Perpendicular fan vault

`gothic-perpendicular-fan-vault` models an open aisle in the late English
Gothic tradition. In contrast to a quadripartite vault, each corner of a bay
carries a fan: its ribs share one circular profile and radiate from the same
springer. Fitted web stones follow that curve up to a level crown infill.
Longer aisles gain complete bays, and on rectangular bays the shorter half-span
sets the common fan radius so the fans remain circular in plan. The model
omits the enclosing walls and does not certify the thrust or bearing capacity.

Widths 4.8–8 m, heights 5.4–10 m, depths 6–19 m. Choose `six-ribs` or
`ten-ribs` per corner fan, with `pale-limestone` or `honey-sandstone`.

```sh
blockn make gothic-perpendicular-fan-vault --seed 23 --variant honey-sandstone \
  --param fan-pattern=ten-ribs --bundle fan-vault
```

## Irish corbelled oratory

`irish-corbelled-oratory` is a complete small sandstone chapel inspired by
Gallarus Oratory on Ireland's Dingle Peninsula. Opposing stone beds step inward
from the long walls; a line of ridge caps closes the gap and fitted masonry
fills each gable. There is a clear lintelled west doorway and a small east
light. The model uses stepped faces to expose the corbelling; it is not a
survey reconstruction or an assessment of the stonework's structural capacity.

Choose `straight-batter` for a constant setback or `boat-batter` for a convex
outline. Wider spans and taller roofs add courses to limit each course's
setback and height. Longer chapels add stones to each bed, breaking the joints
on alternate courses. The seed varies the doorway without scaling it with the
building. Width 3.6–5.8 m, height 3.6–5.8 m, depth 5–9 m.

```sh
blockn make irish-corbelled-oratory --seed 23 --variant warm-sandstone \
  --param roof-profile=boat-batter --bundle oratory
```

Use `grey-sandstone` for the cooler palette.

## Modernist butterfly platform

`modernist-butterfly-platform` models a mid-century island-platform shelter.
Central concrete piers carry paired tapered cantilevers, keeping both platform
edges open. Standing-seam roof pans pitch inward to a continuous central
valley; the gutter drops 5 mm per metre toward the negative-Z end. The outlet
is open in the model; downpipes and structural or hydraulic certification are
outside its scope.

Longer platforms add frames and sheet pans rather than stretching the bays.
The roof pitch is limited on low, wide shelters to preserve headroom. Width
5–9 m, height 3.8–6 m, depth 8–30 m. Choose `low-wings` or `steep-wings`, with
`ivory-concrete-and-copper` or `grey-concrete-and-lead`.

```sh
blockn make modernist-butterfly-platform --seed 23 --variant ivory-concrete-and-copper \
  --param wing-profile=steep-wings --bundle butterfly-platform
```

## Byzantine cloisonné wall

`byzantine-cloisonne-wall` models the Middle Byzantine Greek masonry tradition
in which brick frames each dressing stone. Unlike the brick-striped walls of
our Constantinopolitan church, the two faces here use upright tiles in the
head joints as well as horizontal brick beds. Half cells break the vertical
joints on alternating lifts. Both faces have recessed lime joints and fitted
brick end closures. The coping finishes this standalone wall specimen.

Use `single-bed` or `double-bed` with `limestone-and-red-brick` or
`tuff-and-umber-brick`. Width adds cells, height adds lifts, and wall thickness
changes the space between the facing leaves, not their facing depth. The
mortar backing is a visual proxy, not a structural masonry specification.

```sh
blockn make byzantine-cloisonne-wall --seed 23 --variant limestone-and-red-brick \
  --param brick-bands=double-bed --bundle cloisonne
```

### Japanese Myōjin torii (`japanese-myojin-torii`)

An open shrine gateway with two round, inward-raking timber posts on granite
feet. The projecting *nuki* tie has visible locking keys, and a central tablet
rises to the *shimaki* below the upswept *kasagi*. The model shows the external
joinery; it does not cut hidden mortises or simulate structural loads.

The grammar spans 3.2–7.5 m wide, 3.1–6 m tall and 0.58–1.05 m deep. Width
moves the posts and lengthens the lintels while keeping the open centre;
depth adjusts the feet and caps the post section. The seed varies post rake
and eave rise. Choose `gentle-sweep` or `deep-sweep` and either
`vermilion-and-charcoal` or `natural-hinoki`.

```sh
blockn make japanese-myojin-torii --seed 23 --variant vermilion-and-charcoal \
  --param cap-sweep=deep-sweep --bundle torii
```

### Roman open-court tetrapylon (`roman-open-court-tetrapylon`)

Four round-headed arches meet on four shared corner piers. Both streets
cross at grade on staggered paving, and the attic and cornice wrap around
an open central court rather than closing it with a vault. This is an
open-crown interpretation of the Roman four-way monument, not a survey
reconstruction or a structural engineering model.

Width and depth range from 7–12 m and height from 6–11 m. The shorter plan
axis determines the square monument; extra length adds approach paving.
The seed varies the arch span, and larger arches add wedge stones. Choose
`single-fascia` or `stepped-cornice` with limestone and marble or tuff and
limestone.

```sh
blockn make roman-open-court-tetrapylon --seed 23 --variant tuff-and-limestone \
  --param crown-profile=stepped-cornice --bundle tetrapylon
```

### Norman chevron portal (`norman-chevron-portal`)

A Romanesque opening with a semicircular arch, central keystone, impost
blocks, and a clear paved throat. Each wedge carries one or two raised
zigzag bands; the pattern meets across the radial joints. The carved
relief is modeled separately from its stone for export.

Width spans 3.8–7.4 m, height 3.65–6.2 m, and depth 1.15–2.8 m. Extra width
and height add masonry and extra depth extends the paving. The seed varies
the aperture; the wall envelope does not stretch the arch. Choose
`single-chevron` or `double-chevron` in `honey-limestone` or `red-sandstone`.

```sh
blockn make norman-chevron-portal --seed 23 --variant honey-limestone \
  --param carving=double-chevron --bundle norman-portal
```

### Medieval castle ditch bridge (`medieval-castle-ditch-bridge`)

A fixed castle approach crosses an open dry ditch on individual oak girders.
Each girder bears 280 mm on dressed stone beds at both ends. Transverse oak
planks meet the stone approaches at deck level, with no step. Guards are
built from individual posts and rails. This is not a drawbridge or a
structural design.

Width spans 2.8–5.4 m, height 2.8–5.2 m, and depth 5.8–9 m. Wider bridges
add girders, taller abutments add staggered courses, and longer approaches
add guard bays. The seed varies the clear ditch span, capped at 4.9 m.
Choose `single-rail` or `double-rail` in `limestone-and-oak` or
`sandstone-and-oak`.

```sh
blockn make medieval-castle-ditch-bridge --seed 23 --variant sandstone-and-oak \
  --param guard-profile=double-rail --bundle ditch-bridge
```

### Roman recessed quay stair

`roman-recessed-quay-stair` models a Roman-inspired river landing as a central stair recessed between coursed retaining wings. Individual stone treads lead from the upper promenade to a lower paved apron, with paired mooring stones off the stair axis. This is a dry architectural cutaway, not a hydraulic or structural simulation.

Choose `limestone-and-basalt` or `tuff-and-travertine`, with `landing-profile=narrow-landing` or `broad-landing`. The seed varies the stair gauge. Height adds risers (at most 175 mm tall), each exposed tread keeps a 340 mm going, width grows the wings, and depth grows the upper promenade. The supported envelope is 5–10 m wide, 1.6–2.6 m high, and 8–12 m deep.

```sh
blockn make roman-recessed-quay-stair --seed 23 --variant tuff-and-travertine \
  --param landing-profile=broad-landing --bundle quay
```

### English full cruck barn

`english-full-cruck-barn` uses paired oak blades that rise from a sandstone
plinth and meet beneath the ridge. Ties link each pair, longitudinal purlins
carry the roof covering, and boarded gables leave an open passage through the
barn. Longer barns add complete frames and bays rather than stretching the
purlins indefinitely. The seed varies the eave height.

Choose `low-tie` or `raised-tie`, in `oak-and-clay` or `dark-oak-and-slate`.
The supported envelope is 5.5–8.5 m wide, 5.2–7.4 m high, and 9–25 m deep.
This is a visual architectural model, not a structural design.

```sh
blockn make english-full-cruck-barn --seed 23 --variant dark-oak-and-slate \
  --param tie-position=raised-tie --bundle cruck-barn
```

### Kerala hipped padippura — `kerala-hipped-padippura`

A Kerala compound gatehouse with a walk-through passage between coursed
laterite walls. Broad eaves protect the wall faces. Hardwood wall plates,
cross ties, common rafters and four diagonal hip rafters sit under coursed clay
tiles. The four slopes share one pitch; the roof gets shallower on low, wide
requests to retain headroom even at the entrance eaves. Longer gates add tiles,
wall units and ties. The limewashed variant changes the finish color without
changing the laterite bill of materials. Boundary walls are not included.

```sh
blockn make kerala-hipped-padippura --seed 23 --variant limewashed-laterite \
  --param eave-profile=wide-eaves --bundle padippura
```

### Ottoman street sebil — `ottoman-grilled-sebil`

Inspired by Ottoman public water kiosks, this freestanding design has three
screened serving fronts and an open rear staff entrance. Stone sills set the
serving level, timber lintels span the openings, and a stepped stone cornice
sits beneath a flared roof of small metal sheets laid on oak decking. Larger
fronts add grille bars, stones and roof sheets instead of stretching these
members. The rear door keeps its width as the footprint changes. No plumbing
or water source is modeled.

```sh
blockn make ottoman-grilled-sebil --seed 23 --variant white-marble-and-copper \
  --param grille-pattern=tall-lattice --bundle sebil
```

## Japanese open shōrō

`japanese-open-shoro` models an open timber temple belfry (a shōrō). Four
cedar posts stand on individual granite feet. Cross ties carry a longitudinal
suspension beam over a stationary, hollow bronze bell; two hemp ropes suspend
the external striking log. The log and bell are modeled at rest, not animated.
The tiled gable has a flatter outer slope to turn up the eaves, with individual
rafters and coursed clay pieces on both slopes of each side.

Width 4.2–7.0 m; height 4.8–7.4 m; depth 4.4–7.6 m. Larger roofs add tile
pieces and rafters; the pier sections and seed-selected bell diameter do not
scale with the footprint. To avoid low eaves on broad, short frames, the
main roof pitch is capped by the available height. Use `shallow-eave-kick`
or `deep-eave-kick` with dark cedar or vermilion framing.

```sh
blockn make japanese-open-shoro --seed 23 --variant vermilion-and-kawara \
  --param eave-profile=deep-eave-kick --bundle builds/architect-stage/japanese-open-shoro
```

## Slovenian double hayrack

`slovenian-toplar-hayrack` models a **toplar**, a Slovenian double hayrack:
parallel rows of open drying rails share a steep gable and a boarded hay loft.
Stone feet lift the oak posts off the ground. Knee braces stiffen the transverse
frames, and short king posts carry the ridge purlin. Both ends of the ground
aisle stay open. This is an empty working structure; hay is not modeled.

Width 4–6.5 m; height 4.8–7 m; depth 6–20 m. Longer racks add entire bays rather
than stretching the rails. Broader racks add loft boards and roof courses, and
the pitch eases where necessary to keep the aisle clear. Choose `close-rails`
or `open-rails`, with weathered oak and clay tiles or dark oak and shingles.

```sh
blockn make slovenian-toplar-hayrack --seed 23 --variant weathered-oak-and-clay \
  --param drying-pattern=close-rails --bundle builds/architect-stage/slovenian-toplar-hayrack
```

## Japanese nagayamon long gate

`japanese-nagayamon-gate` models a central drive between two timber-framed
wings under one tiled gable. Lattice screens face the approach, plaster skins
cover timber lath, and individually cut boards close the gable ends.

Width 9–21 m; height 4.7–7 m; depth 3.8–7 m. Wider gates add wing bays
rather than stretching the wall frames. Roof pitch eases on low, deep
requests, and reported drive clearance includes the projecting rafter tails.
Choose `service-gate` or `broad-gate`, in white plaster with charcoal tiles
or ochre plaster with grey tiles.

```sh
blockn make japanese-nagayamon-gate --seed 23 --variant ochre-plaster-and-grey-tile \
  --param gate-profile=broad-gate --bundle builds/architect-stage/japanese-nagayamon-gate
```

## Medieval timber hoarding

`medieval-timber-hoarding` builds a covered oak gallery against a coursed
stone curtain wall. Cantilevered joists carry the plank deck, diagonal braces
return into the masonry, and a shingled lean-to shelters the gallery. Choose
narrow slits or wider openings with open shutters. This is a curtain segment;
access is through the open ends, not through the host wall.

Width 5–18 m; height 5.5–10 m; depth 2.8–4.2 m. Wider walls add complete
frames, taller walls add courses, and greater depth thickens the host wall
rather than widening the gallery. The seed varies frame spacing.

```sh
blockn make medieval-timber-hoarding --seed 23 --variant sandstone-and-dark-oak \
  --param screen-profile=shuttered-screen --bundle builds/architect-stage/medieval-timber-hoarding
```

### Venetian stepped canal bridge

`venetian-stepped-canal-bridge` builds a pedestrian crossing over an open canal:
individual wedge stones form a segmental barrel between coursed abutments.
Fitted spandrel courses support symmetric flights of stone treads, with stepped
parapets and coping alongside. The seed varies the span; wider decks add masonry
wythes. Each flight uses a uniform riser constrained by the arch below it.
Choose `low-segment` or `raised-segment` and either `istrian-stone-and-brick`
or `limestone-and-grey-paving`. The supported envelope is 2.4–4.8 m across
the deck, 3.4–5 m tall, and 8–15 m along the crossing.

```sh
blockn make venetian-stepped-canal-bridge --seed 23 --variant istrian-stone-and-brick \
  --param arch-profile=raised-segment --bundle venetian-bridge
```

### Javanese joglo pendopo

`javanese-joglo-pendopo` builds an open Central Javanese reception pavilion.
Four principal posts (*saka guru*) carry stepped rings of timber inspired by
*tumpang sari* construction. A steep hipped crown rises above a shallow skirt;
the skirt bears on independently spaced perimeter posts. Fitted tile courses,
hip timbers, rafters, and basalt paving are individual members.

Width 7–12 m; height 5.5–8 m; depth 8–15 m. Enlarging the footprint adds
perimeter posts and roof courses instead of scaling up the post sections.
The seed varies the span of the central frame. Choose `three-tier` or
`five-tier`, and `dark-timber-and-terracotta` or `honey-timber-and-smoked-tile`.

```sh
blockn make javanese-joglo-pendopo --seed 23 --param beam-stack=five-tier \
  --bundle builds/architect-stage/javanese-joglo-pendopo
```

### Korean open maru pavilion

`korean-open-maru-pavilion` builds a Korean-inspired open hall with a raised pine
plank deck, tapered round posts on granite feet, cross-arm brackets, and a tiled
gable. The tile courses follow three progressively steeper slopes from eave to
ridge. Two outside post rows leave the center unobstructed, and a short granite
stair reaches the deck.

Wider pavilions add complete frames (at most 2.95 m apart), not oversized bays.
The seed varies the roof rise within the height budget. Choose `quiet-eaves` or
`swept-eaves` and `natural-pine-and-grey-tile` or `painted-pine-and-charcoal-tile`.
Width × height × depth range: 5.5–13 × 4.2–6.8 × 4.5–8 m.

```sh
blockn make korean-open-maru-pavilion --seed 23 --param eave-profile=swept-eaves \
  --variant painted-pine-and-charcoal-tile \
  --bundle builds/architect-stage/korean-open-maru-pavilion
```

### Finnish log smoke sauna

`finnish-log-smoke-sauna` builds a Finnish-inspired chimneyless *savusauna*.
Each hewn timber has complementary half-lap cuts at its crossings, with the
upper and lower halves alternating by course. A shake gable shelters the
plank floor, granite heater, and rear bench. The entry is left open to show
how the jambs interrupt the log courses.

Taller buildings add log courses; longer roofs add rafters. Seeded pitch
and doorway width vary within the rule limits. Choose `low-gable` or
`steep-gable` with `tarred-pine-and-shake` or `silvered-pine-and-shake`.
Low envelopes cap the pitch to preserve entry headroom.
Width × height × depth range: 3.8–6.5 × 3.4–5.2 × 4.2–8 m.

```sh
blockn make finnish-log-smoke-sauna --seed 23 --param roof-profile=steep-gable \
  --variant silvered-pine-and-shake --bundle builds/architect-stage/finnish-log-smoke-sauna
```

### French mansard townhouse

`french-mansard-townhouse` builds a coursed townhouse with a shallow upper
roof and a steep slate skirt. Fitted timber cheeks, mullioned glazing, and
slate caps form dormers in actual openings in the lower roof. The same bay
spacing aligns the dormers with the window openings in the masonry below.

Longer elevations add bays and taller ones add masonry courses and window
levels. The seed varies the roof break setback. Choose `narrow-lucarnes` or
`broad-lucarnes` with `limestone-and-slate` or `sandstone-and-zinc-grey-slate`.
Width × height × depth range: 5–9 × 7.2–12 × 6–16 m.

```sh
blockn make french-mansard-townhouse --seed 23 --param dormers=broad-lucarnes \
  --variant limestone-and-slate --bundle builds/architect-stage/french-mansard-townhouse
```

### Cape Dutch gabled homestead

`cape-dutch-gabled-homestead` interprets Cape Dutch farmhouses of the Western
Cape. The long façade is mirrored around a central doorway, with divided
window lights on each side and a shaped masonry gable above the entry. Oak
rafters and staggered thatch bundles form the main roof behind it.

Choose `curved-shoulders` or `stepped-shoulders`, with
`whitewash-and-dark-thatch` or `creamwash-and-golden-thatch`. The seed varies
center-gable width; longer façades add window bays, and deeper roofs add
thatch courses without stretching the bundles.
Width × height × depth range: 7–15 × 4.8–6.8 × 4–7 m.

```sh
blockn make cape-dutch-gabled-homestead --seed 23 --param gable-profile=curved-shoulders \
  --bundle builds/architect-stage/cape-dutch-gabled-homestead
```

### Florentine rusticated palazzo (`florentine-rusticated-palazzo`)

A Renaissance palace shell inspired by Florence's Palazzo Medici Riccardi: a heavy rusticated base, a quieter middle register of round-headed mullioned windows, a smooth upper register, and a projecting bracketed cornice over all four elevations. Under the low hipped clay-tile roof are individual rafters. The building has an open central entrance and floor decks, but no interior room plan or stairs.

Width **10–20 m**, height **9–13 m**, depth **7–12 m**. Wider street elevations add pairs of bays around the central door; deeper plans add side bays. The seed varies bay pitch. End walls and window arches are separately coursed. Rustication uses beveled faces tied to the underlying stones, not a texture overlay.

- `variant`: `pietra-forte-and-terracotta` (sandstone) or `pale-limestone-and-terracotta`.
- `parameters.rustication`: `beveled-base` or `bold-base`; both reduce the relief at the middle storey and omit it at the top.

```json
{"product":"florentine-rusticated-palazzo","width":14,"height":10.8,"depth":9,"seed":23,"variant":"pietra-forte-and-terracotta","parameters":{"rustication":"bold-base"}}
```

Save as `florentine.json` and run `python -m blockn build florentine.json --bundle builds/florentine`.

### Pueblo adobe terrace

`pueblo-adobe-terrace` is a Northern Rio Grande Pueblo-inspired dwelling with
coursed adobe, timber lintels, round projecting vigas, and flat earthen roofs.
The upper front wall bears over a ground-storey cross wall. An inclined timber
ladder meets a break in the lower parapet; a doorway opens from the terrace
into the upper rooms. Wider plans add vigas and window bays; taller ones add
adobe courses and ladder rungs. The seed varies the setback and viga spacing.

Choose `compact` or `deep` terraces in `red-adobe-and-pine` or
`buff-adobe-and-dark-pine`. Width × height × depth: 6–12 × 5.8–8 × 6.5–10 m.

```sh
blockn make pueblo-adobe-terrace --seed 23 --param terrace=deep \
  --variant red-adobe-and-pine --bundle builds/architect-stage/pueblo-adobe-terrace
```

### Andean kallanka hall (`andean-kallanka-hall`)

An Inca-inspired long hall with battered, coursed stone walls, a row of
trapezoidal entrances, stone lintels, and a steep ichu-thatch roof. The clear
interior has no post arcade. Longer halls add doors and roof frames; masonry
courses are cut to the jamb and gable slopes. The seed varies doorway width.
This is a reconstruction-inspired shell, not a site-specific replica.

Choose `restrained-batter` or `pronounced-batter` and
`grey-granite-and-ichu` or `rose-sandstone-and-ichu`. Width × height × depth:
5.8–9 × 5.5–8 × 12–28 m.

```sh
blockn make andean-kallanka-hall --seed 23 --param wall-batter=pronounced-batter \
  --variant rose-sandstone-and-ichu --bundle builds/architect-stage/andean-kallanka-hall
```

### Irish monastic round tower

`irish-monastic-round-tower` models the Irish monastic tower tradition as a
hollow, battered drum of radial ashlars. A raised, lintelled doorway faces
south (−Z); four narrower lights open just below the crown. The masonry cone
starts directly above the drum and sheds courses of wedge stones toward its
small cap. Increasing the diameter or height adds stones, while the seeded
wall batter and door sill vary independently of the cone profile.

Choose `low-cone` or `steep-cone` and `grey-limestone` or `warm-sandstone`.
Diameter: **4–6 m** (width and depth must match); height: **16–28 m**.
This is an exterior architectural model, not a climbable tower: no ladder or
internal landings are modeled.

```sh
blockn make irish-monastic-round-tower --seed 23 --param spire-profile=steep-cone \
  --variant grey-limestone --bundle builds/architect-stage/irish-monastic-round-tower
```

### Maltese gallarija townhouse

`maltese-gallarija-townhouse` models a street house with enclosed Maltese timber
balconies (*gallariji*), limestone ashlar, and a flat roof behind a low stone
parapet. Paired projecting stone corbels bear each balcony floor. Recessed
panels and individual glazed lights sit between painted timber stiles, and
actual openings in the stone façade connect the balconies to the interior.

Width adds repeated street bays, height adds storeys, and depth adds roof and
floor joists. The seed varies balcony projection without changing the overall
requested envelope (which includes the balcony). The supported ranges are
4.8–10 m wide, 6.8–13 m high, and 6–13 m deep. This is a visual shell; interior
stairs and structural engineering are outside the model.

```sh
blockn make maltese-gallarija-townhouse --seed 19 --variant pale-limestone-and-blue \
  --param balcony-lights=five-lights --bundle builds/gallarija
```

Choose `three-lights` or `five-lights` and either `honey-limestone-and-green`
or `pale-limestone-and-blue`.

### Moroccan arcaded riad

`moroccan-arcaded-riad` builds an inward-facing Moroccan-inspired courtyard
house. Four galleries open through fitted arch rings onto an open-air court
with a diagonal glazed-tile border and a hollow octagonal basin. Cedar joists
span from the arcade heads to the outer walls, below a flat roof terrace and
parapet. The street entrance aligns with a gallery bay.

Width and depth independently add bays; height raises the spring line and
adds wall courses. The seed varies gallery depth. Supported dimensions are
9–17 m wide and deep and 4.6–6.4 m tall. Choose `round-arcade` or the taller
`raised-arcade`, in `fez-blue-and-ivory` or `marrakesh-green-and-ochre`.
This is a visual architectural model, not a surveyed reconstruction.

```sh
blockn make moroccan-arcaded-riad --seed 19 --variant fez-blue-and-ivory \
  --param arcade-profile=raised-arcade --bundle builds/architect-stage/moroccan-arcaded-riad
```

### Santorini Barrel-Vault House (`santorini-barrel-vault-house`)

A Santorini-inspired limewashed dwelling with an open doorway, a rear window,
and an uninterrupted room beneath a masonry barrel vault. Staggered wedge
courses spring from continuous side walls; the end walls fit the underside
of the vault. Width adds wedge courses, depth adds stones along each course,
and taller walls add masonry courses. The seed varies the vault rise within
limits that keep the entrance clear. This is a visual model, not a surveyed
reconstruction or a structural design.

Dimensions: 3.6–6.2 m wide, 3.5–5.2 m tall, and 5–12 m deep. Choose
`low-barrel` or `high-barrel` and `whitewash-and-aegean-blue` or
`creamwash-and-oxide-red`.

```sh
blockn make santorini-barrel-vault-house --seed 19 --variant whitewash-and-aegean-blue \
  --param vault-profile=high-barrel --bundle builds/architect-stage/santorini-barrel-vault-house
```

### Prairie School ribbon house

`prairie-ribbon-house` is a one-storey Prairie School interpretation: low brick
sill walls and glazed ribbons draw long horizontal lines under a broad hipped
roof. The real, open end doorway is recessed beneath the eaves rather than
cutting either glazed side. The roof has four equally pitched faces built in
staggered cladding courses, with separate boards below the eaves.

Width is **6–11 m**, height **4.2–5.8 m**, and depth **12–22 m**, measured to the
roof perimeter and ridge. The seed varies hip pitch and casement spacing.
Longer houses add casements, masonry units, and roofing instead of stretching
those members. At low heights the hip flattens to retain the same sill and head
heights. Set `eaves` to `sheltering-eaves` (0.73 m) or `deep-eaves` (1.12 m).
The palettes are `red-brick-and-clay` and `buff-brick-and-slate`.

```sh
blockn make prairie-ribbon-house --seed 19 --variant buff-brick-and-slate \
  --param eaves=deep-eaves --bundle builds/architect-stage/prairie-ribbon-house
```

### Victorian railway signal box

`victorian-railway-signal-box` takes its layout from British mechanical signal
boxes: a coursed brick locking room below a glazed timber operating cabin.
The exterior stair meets the upper doorway at floor level. Its 12 equal
risers, 250 mm goings, twin stringers, and landing stay the same size as the
building grows. Wider or deeper cabins add sash bays, floor joists or roof
courses instead of stretching window frames. The seed varies the sash module
and transom height.

- **Envelope:** 5.8–10 m wide, 5–6.2 m high, 3.9–6.2 m deep.
- **Stair:** `left-hand` or `right-hand`, named for the approach end as viewed from the front.
- **Finishes:** `red-brick-and-cream` or `blue-brick-and-green`, both with slate roofs.

```sh
blockn make victorian-railway-signal-box --seed 37 --variant blue-brick-and-green \
  --param stair=right-hand --bundle builds/architect-stage/victorian-railway-signal-box
```

### Japanese Namako Kura

`japanese-namako-kura` is a Japanese-inspired plastered storehouse. A granite
plinth carries thick earthen masonry walls around a clear entrance with deep
timber jambs. The lower wall has a *namako* skirt: dark, individually fitted
ceramic diamonds against pale plaster joints, with cut pieces at the corners
and door. A tiled gable sits on individual cedar rafters.

- **Envelope:** 4.4–7.4 m wide, 4.4–6.8 m high, 5.2–11 m deep.
- **Skirt:** `low-skirt` (1.12 m) or `high-skirt` (1.80 m), measured from grade.
- **Finishes:** `white-plaster-and-charcoal` or `ivory-plaster-and-blue-grey`.

The seed varies the tile grid module and gable pitch. Longer walls add tiles
and rafters rather than stretching them. Low buildings flatten the roof to
preserve the 1.30 m × 2.26 m clear doorway above the stone floor.

```sh
blockn make japanese-namako-kura --seed 19 --variant ivory-plaster-and-blue-grey \
  --param skirt=high-skirt --bundle builds/architect-stage/japanese-namako-kura
```

### Greek Market Stoa

`greek-market-stoa` builds a sheltered public walk: a long, open Doric-inspired
colonnade faces the street above two stone steps. Tapered drums and flared
capitals carry individual lintels, whose joints land over the columns. A
coursed rear wall and short returns shelter the aisle. Tied oak rafters and
purlins support a clay gable roof with staggered tile joints.

- **Envelope:** 9–26 m frontage, 4.6–7 m high, 4.2–7.2 m deep.
- **Spacing:** `close-bays` or `wide-bays`.
- **Finishes:** `honey-limestone-and-red-clay` or `pale-marble-and-ochre-clay`.

The seed varies the target bay spacing and roof pitch. Longer walks add
complete column-and-lintel bays; deeper roofs add tile courses.

```sh
blockn make greek-market-stoa --seed 23 --variant pale-marble-and-ochre-clay \
  --param spacing=wide-bays --bundle builds/architect-stage/greek-market-stoa
```

### Toraja Alang Granary

`toraja-alang-granary` is inspired by the raised rice granaries of Sulawesi's
Toraja highlands. The roof ridge rises toward both ends, above a boarded rice
bin carried on two rows of hardwood posts with granite feet. A leaning timber
ladder reaches the small bin hatch without enclosing the shaded space below.
The swept shape is built from straight purlin chords between rafter stations,
with staggered hardwood shakes and contrasting bargeboards.

- **Envelope:** 3.6–5.8 m wide, 5.6–8.2 m high, 6–10 m deep.
- **Sweep:** `low-sweep` or `high-sweep`. The seed varies the amount of end rise.
- **Finishes:** `dark-hardwood-and-red` or `silvered-shakes-and-ochre`.

Longer granaries add support frames, rafters, and roofing courses rather than
stretching them. Low builds limit the roof sweep to preserve storage volume.

```sh
blockn make toraja-alang-granary --seed 23 --variant silvered-shakes-and-ochre \
  --param sweep=high-sweep --bundle builds/architect-stage/toraja-alang-granary
```

### Fujian Ring Tulou

`fujian-ring-tulou` models a Fujian-inspired communal dwelling: a circular
rammed-earth wall on a granite footing, a single open entrance, and timber
rooms and galleries facing an open-air court. The ring roof has radial rafters,
curved purlin sections, and separate clay-tile courses.

- **Envelope:** 16–28 m diameter (width and depth must match), 9–12 m high.
- **Gallery plan:** `two-galleries` or `three-galleries` (storeys including ground level).
- **Finishes:** `ochre-earth-and-charcoal` or `red-earth-and-grey`.

The seed varies the target room-bay width. Larger diameters add complete
room and roof bays without scaling up the building's cross-section.

```sh
blockn make fujian-ring-tulou --seed 23 --variant red-earth-and-grey \
  --param gallery-plan=three-galleries --bundle builds/architect-stage/fujian-ring-tulou
```

### Newar Pati Street Resthouse

`newar-pati-resthouse` is inspired by the open public shelters of the
Kathmandu Valley. Two stone steps lead from the street to a paved brick
plinth. A timber colonnade with flared capitals leaves the entire frontage
open. A continuous bench runs along the brick back wall beneath a clay-tile
gable.

- **Envelope:** 5–13 m wide, 3.6–5.4 m high, 3–5 m deep.
- **Colonnade:** `close-bays` or `wide-bays`.
- **Finishes:** `red-brick-and-blackwood` or `ochre-brick-and-redwood`.

The seed varies the target bay spacing and roof pitch. More frontage adds
complete post, plate and bench bays; deeper roofs add tile courses. On low
builds, the pitch is capped to keep the entrance clear.

```sh
blockn make newar-pati-resthouse --seed 23 --variant ochre-brick-and-redwood \
  --param colonnade=wide-bays --bundle builds/architect-stage/newar-pati-resthouse
```

### Lofoten Stilt Rorbu

`lofoten-stilt-rorbu` is inspired by the fishing cabins of Norway’s Lofoten
islands. Granite pads step up toward shore while paired timber piles and
knee braces carry a level floor. The uphill doorway opens onto a short
landing. Board cladding and glazed sash sit under an individually laid
slate gable.

- **Envelope:** 4–6 m wide, 4.9–7 m high, 6–14 m deep.
- **Shore profile:** `shallow-shore` (0.58 m rise) or `steep-shore` (1.12 m rise).
- **Finishes:** `iron-red-and-slate` or `ochre-and-slate`.

The seed varies target frame spacing and roof pitch. A longer cabin adds
complete stilt, floor and window bays; a low cabin flattens the roof to
preserve headroom above the landing.

```sh
blockn make lofoten-stilt-rorbu --seed 23 --variant ochre-and-slate \
  --param shore=steep-shore --bundle builds/architect-stage/lofoten-stilt-rorbu
```

### Appalachian Dogtrot Cabin

`appalachian-dogtrot-cabin` builds two notched-log rooms on stacked stone
piers beneath one shake roof. The room doors face a covered, open-ended
breezeway. Paired eave plates span between the rooms above the passage;
the front sash openings are cut into the log courses.

- **Envelope:** 8–14 m wide, 4.2–6 m high, 4–6.5 m deep.
- **Passage:** `narrow-passage` (1.6 m) or `wide-passage` (2.3 m).
- **Finishes:** `weathered-oak` or `warm-chestnut` (color treatments).

The seed varies joist spacing and roof pitch. More frontage adds joists,
rafter pairs and shakes while keeping the selected passage width. On a low
build, the pitch flattens to preserve headroom.

```sh
blockn make appalachian-dogtrot-cabin --seed 23 --variant warm-chestnut \
  --param passage=wide-passage --bundle builds/architect-stage/appalachian-dogtrot-cabin
```

### Hebridean Thatched Blackhouse

`hebridean-thatched-blackhouse` is inspired by the thatched blackhouses of
Scotland's Outer Hebrides. Two staggered stone faces enclose packed stone
hearting; paired lintels bridge a doorway through both leaves. A hipped roof
sits inside the wall head. Transverse lashings follow the roof and end in
paired stone weights on the exposed ledges.

- **Envelope:** 5–7 m wide, 3.65–5 m high, 8–17 m deep.
- **Lashings:** `close-lashings` or `wide-lashings`.
- **Finishes:** `grey-granite-and-straw` or `dark-basalt-and-reed`.

The seed varies wall-head height and lashing spacing. Longer houses add stone,
rafters and lashings without thickening the walls or stretching roof members.

```sh
blockn make hebridean-thatched-blackhouse --seed 23 --variant dark-basalt-and-reed \
  --param lashings=close-lashings --bundle builds/architect-stage/hebridean-thatched-blackhouse
```

### Chesapeake air-curing barn

`chesapeake-air-curing-barn` models a timber air-curing barn with vertical
side boards that swing outward rather than a sealed shed with decorative
vents. Stone piers carry the transverse timber frames, which support hanging
tiers and a shingled gable on rafters and purlins. Opposing gable openings
leave the ground-level loading route clear.

Longer barns add complete framed bays and more hinged boards. Taller barns
add hanging tiers above the loading route. The seed varies bent spacing and
roof pitch; low envelopes limit roof rise to preserve working headroom.
Use `ventilation=half-open-vents` (38°) or `wide-open-vents` (72°), and
`weathered-oak-and-cedar` or `red-oak-and-slate`. Supported envelopes are
5–8 m wide, 5.5–8 m tall and 7–18 m deep.

```sh
blockn make chesapeake-air-curing-barn --seed 23 --variant red-oak-and-slate \
  --param ventilation=wide-open-vents --bundle builds/architect-stage/chesapeake-air-curing-barn
```

### Musgum ribbed shell house

`musgum-ribbed-shell-house` draws on the *tòlék* earthen dwellings of the
Musgum people of Cameroon and Chad. Horizontal earthen lifts form one hollow,
self-enclosing shell, not a wall with a separate roof. Relief ribs follow its
curvature, part around the entry, and continue above it. The rounded doorway
is cut through the shell and a small circular opening is left at the crown.

- **Size:** circular plans 4–7 m across and 5–9 m tall (`depth` equals `width`).
- **Rib spacing:** `spaced-ribs` or `close-ribs`. Wider houses add radial
  segments and ribs; taller shells add lifts. Seeds vary the shell curvature
  while keeping the requested envelope and the human-scale entry.
- **Earth tones:** `golden-earth` or `red-earth`.

```sh
blockn make musgum-ribbed-shell-house --seed 23 --variant red-earth \
  --param rib-spacing=close-ribs --bundle builds/architect-stage/musgum-ribbed-shell-house
```

This is a visual reconstruction, not a structural specification for earth building.

### Florida palm-thatch chickee

`florida-palm-thatch-chickee` is inspired by the open-sided shelters built by
Seminole and Miccosukee people in Florida. Paired timber bents carry a raised,
planked deck and a four-sided hip roof. Diagonal hip rafters meet the ridge,
and short thatch bundles follow the eaves and are cut to the hip seams.

Wider roofs add complete timber bays and deeper roofs add rafters and thatch
courses. Seeds vary bay spacing and pitch; low envelopes flatten the roof to
retain headroom. Use `platform=low-platform` (0.48 m) or `high-platform`
(0.78 m), with `fresh-palm` or `weathered-palm`. The supported roof envelope
is 7–13 m wide, 4.6–6.2 m high and 3.6–5 m deep. The material catalog uses
softwood and generic thatch as proxies for cypress and palmetto.

```sh
blockn make florida-palm-thatch-chickee --seed 23 --variant weathered-palm \
  --param platform=high-platform --bundle builds/architect-stage/florida-palm-thatch-chickee
```

### Pamiri chorkhona house

`pamiri-chorkhona-house` is inspired by Pamiri houses in the western Pamirs.
Five posts stand inside a rectangular earthen room with raised side benches.
The flat roof stops at a square well. Each successive timber frame turns
45° and bears at its corners on the frame below, leaving an open skylight.

- **Envelope:** 6–11 m wide, 3.5–5.5 m high, and 6–10 m deep.
- **Crown:** `three-tiers` or `four-tiers`. The seed varies the span of the well.
- **Finishes:** `buff-earth-walnut` or `whitewash-dark-timber`; the material
  catalog uses softwood as the generic timber proxy for both finishes.
- Longer walls add earthen blocks, deeper roofs add joists and decking, and
  taller shells add wall courses rather than stretching the entrance.

```sh
blockn make pamiri-chorkhona-house --seed 23 --variant whitewash-dark-timber \
  --param crown=four-tiers --bundle builds/architect-stage/pamiri-chorkhona-house
```

### Læsø eelgrass longhouse

`laesoe-eelgrass-longhouse` takes its cues from the Danish island's timber-framed
seaweed houses. An odd number of cross frames reserves the middle bay for an
open doorway. Each added pair of bays brings more posts, ties, divided windows,
and plaster infill. Rafters and laths carry staggered courses of eelgrass;
individual rolls wrap the tails to make the thick, rounded lower edge. The
physical catalog uses thatch as a proxy for the dried eelgrass, not as a claim
about its engineering properties.

Generate a footprint 8–16 m long and 5–8 m deep, with a ridge 5–7 m high.
Choose `eaves=rolled-eaves` or `eaves=deep-eaves` and either
`silver-grass-whitewash` or `brown-grass-ochre`. The seed varies bay spacing
and bundle bulk; deeper plans add roof courses rather than stretching bundles.

```sh
blockn make laesoe-eelgrass-longhouse --seed 23 --variant brown-grass-ochre \
  --param eaves=deep-eaves --bundle builds/architect-stage/laesoe-eelgrass-longhouse
```

### Adriatic trabucco fishing stage

`adriatic-trabucco-fishing-stage` is inspired by the shore-based timber lift-net
rigs of Italy’s Adriatic coast. Braced pile bents support a plank deck. Two
stayed booms reach over the water, and four lift lines suspend an open,
individually meshed net. The net is shown at rest, not animated.

- **Envelope:** 5–10 m wide, 5–8 m high, and 9–14 m deep including the net.
- **Rig:** `shallow-net` or `deep-net` changes the sag without moving the corners.
- **Finishes:** `silver-pine-hemp` or `tarred-pine-light-hemp`.
- Wider stages add braced deck bays. The net adds cells in both directions to
  retain roughly half-metre spacing. The seed varies bent spacing and net sag.

```sh
blockn make adriatic-trabucco-fishing-stage --seed 23 --variant tarred-pine-light-hemp \
  --param rig=deep-net --bundle builds/architect-stage/adriatic-trabucco-fishing-stage
```

### Andalusi river noria — `andalusi-river-noria`

Inspired by Iberian river-driven water lifters. Two coursed limestone piers carry
an oak axle and twin, mitred timber rims. Crossbars carry river paddles and open
wooden scoops around the wheel; a raised stone trough stands at the bank end. This is a
static architectural model, not a flow or machinery simulation.

Width spans **3.4–5.4 m**, height **5–7 m**, and depth **5–9 m**. Larger wheels
add complete rim segments and scoops. Choose `close-scoops` or `wide-scoops`,
and `honey-limestone-oak` or `pale-limestone-dark-oak`. The seed varies wheel
radius without changing the requested envelope.

```sh
blockn make andalusi-river-noria --seed 23 --variant pale-limestone-dark-oak \
  --param scoops=wide-scoops --bundle builds/architect-stage/andalusi-river-noria
```

### Mongolian felt ger — `mongolian-felt-ger`

A low oval enclosure of crossed timber slats and wool felt surrounds an open room.
A framed doorway interrupts the wall; the upper tension belt stays continuous
above the lintel. Individual radial poles rise to an open timber smoke crown
supported by two posts. There is no solid roof cap or center wall.

Wider plans add complete lattice and roof bays. The seed varies bay spacing and
crown diameter, and the profile sets a narrow or wide crown. Choose ivory felt
with vermilion woodwork or oat felt with blue woodwork. Width and depth span
4.5–8 m at a depth-to-width ratio of 0.8–1.25; height spans 2.8–4.4 m.

```sh
blockn make mongolian-felt-ger --seed 23 --variant oat-felt-blue \
  --param crown=wide-crown --bundle builds/architect-stage/mongolian-felt-ger
```

### American Veranda Octagon House

`american-veranda-octagon-house` interprets the mid-19th-century American
Octagon Mode as two storeys of timber framing behind eight clapboard façades.
A lower slate roof wraps the veranda; eight hip lines lead to a glazed roof
lantern. The street façade reserves its central ground-floor bay for a real,
open doorway aligned with the stone steps and a break in the railing.

- Width and depth: 10–16 m each, with depth/width between 0.84 and 1.19.
  Height: 8–11 m, including the lantern cap.
- `veranda=narrow-veranda` or `veranda=deep-veranda` changes the setback of
  the house within the same outer envelope. `cream-and-green` and
  `ochre-and-oxblood` are the material palettes.
- The seed varies veranda setback, roof rise and target bay spacing. Longer
  faces add framed window bays, clapboards, balusters and slate pieces. The
  front face uses an odd bay count to keep the doorway centered.

```sh
blockn make american-veranda-octagon-house --seed 23 --variant ochre-and-oxblood \
  --param veranda=deep-veranda --bundle builds/architect-stage/american-veranda-octagon-house
```

## Pennsylvania Forebay Bank Barn

`pennsylvania-forebay-bank-barn` uses the split-level access of Pennsylvania
bank barns: a stone stable level opens downhill, under a projecting timber
forebay, while a central threshing-floor door opens uphill at deck height.
The uphill terrain itself is not exported; place a bank at the rear threshold.

The `forebay` control selects `short-forebay` or `deep-forebay`. Choose
`red-oak-grey-limestone` or `silver-oak-warm-limestone`. Width adds complete
stable bays and timber bents in pairs, leaving a central wagon bay. Depth adds
joist length and shingle courses; the roof pitch shallows on lower envelopes to
preserve upper door headroom. Supported envelopes are 12–22 m wide, 8–12 m
high, and 8–12 m deep. The seed varies frame spacing, projection, and roof pitch
within those bounds. Quality checks inspect both entries and lintel bearing.

```sh
blockn make pennsylvania-forebay-bank-barn --seed 71 --param forebay=deep-forebay \
  --variant red-oak-grey-limestone --bundle builds/architect-stage/pennsylvania-forebay-bank-barn
```

## Basque pelota fronton

`basque-pelota-fronton` builds an open-air pelota court around a smooth
striking wall backed by coursed masonry and piers. The baseline stays open;
four stone spectator tiers sit outside the clear playing run. The
`court=open-square` layout has a single striking wall, while `court=left-wall`
adds a rendered side wall without enclosing the court. Choose
`green-limestone` or `white-sandstone`.

The supported envelope is 11–19 m wide, 6–11 m high, and 22–42 m deep. Width
adds pier bays, height adds rendered lifts, and depth adds terrace bays and
court lines. The seed shifts the piers within their bays. This is a vernacular
visual model, not a regulation competition court or a structural design.

```sh
blockn make basque-pelota-fronton --seed 71 --param court=left-wall \
  --variant white-sandstone --bundle builds/architect-stage/basque-pelota-fronton
```

## Lake Garda terrace limonaia

`garda-terrace-limonaia` models the seasonal citrus shelters of Lake Garda.
A high uphill masonry wall, stepped cheeks and a line of downhill piers
remain in place year-round. Set `season=summer-open` for roofless bays open
to the terrace, or `season=winter-covered` to fit the same stone structure
with removable timber rafters, roof boards, lower shutters and glazed sashes.
The model does not include citrus trees or the surrounding hillside.

Choose `honey-limestone-cedar` or `grey-limestone-painted-pine`. Supported
envelopes are 8–24 m wide, 4–7 m high and 4–8 m deep. Wider terraces add
complete pier bays; deeper terraces add cheek-wall steps. The seed varies
pier spacing and roof pitch, capped on low buildings to preserve headroom.
Quality checks detect missing seasonal members and blocked summer bays.

```sh
blockn make garda-terrace-limonaia --seed 71 --param season=winter-covered \
  --variant grey-limestone-painted-pine --bundle builds/architect-stage/garda-terrace-limonaia
```

## Okinawan hinpun courtyard house

`okinawan-hinpun-courtyard-house` places a timber house behind a coursed
coral-limestone compound wall. A detached *hinpun* interrupts the view from
the gate into the yard; two lanes let visitors turn around the screen. The
house has a raised timber veranda, sliding-panel bays, and a four-sided clay
tile hip on individual rafters. This is a visual interpretation, not a
structural design or a survey of a particular surviving house.

Select `gate=east-gate` or `gate=west-gate` and either `red-tile-pale-stone`
or `aged-tile-grey-stone`. The supported envelope is 8–16 m wide, 3.8–6 m
high and 9–15 m deep. Wider plans add timber bays; deeper plans extend the
hip up to its aspect-ratio limit and then open up the courtyard. The seed
varies gate position, bay spacing and roof pitch within clearance limits.

```sh
blockn make okinawan-hinpun-courtyard-house --seed 71 --param gate=west-gate \
  --variant aged-tile-grey-stone --bundle builds/architect-stage/okinawan-hinpun-courtyard-house
```

## Cornish beam engine house

`cornish-beam-engine-house` builds a Cornish mine pumping house around its
machinery. The thick granite *bob wall* carries the pivot of a cast-iron
beam. The beam projects through a high slot to a vertical rod over an open
shaft collar. The rear service door stays clear, and a tapering corner
chimney rises from granite courses to a brick upper stack. The export depicts
an above-ground assembly at rest; it does not model the underground workings,
steam plant, or engine motion.

Choose `chimney=left-stack` or `chimney=right-stack` (viewed from the shaft),
and `silver-granite-red-brick` or `warm-granite-dark-brick`. The supported
layout is 5.8–9 m wide, 8–13 m high and 7–12 m deep. The built footprint is
narrower than the layout envelope on the side opposite the stack. Greater
depth adds side-window bays, rafters and slates without stretching the
pump fittings. The seed varies the roof pitch and window-bay spacing.

```sh
blockn make cornish-beam-engine-house --seed 71 --param chimney=right-stack \
  --variant warm-granite-dark-brick --bundle builds/architect-stage/cornish-beam-engine-house
```

## Provençal basin lavoir

`provencal-basin-lavoir` builds an open public washhouse inspired by Provençal
*lavoirs*. Two staggered limestone courses enclose a common basin, and inclined
washing slabs drain back over the rim. Braced oak frames carry clay-tiled sheds
that slope toward an open sky slot. A clear aisle runs behind each working bank.
The export shows the dry masonry and shelter, not water or plumbing.

Choose `banks=single-bank` for one sheltered working side or `banks=opposed-banks`
for two, with `honey-limestone-and-clay` or `grey-limestone-and-aged-clay`.
The supported envelope is 8–18 m wide, 3.4–5.6 m high and 6–9 m deep. More width
adds timber bays, washing stones and rim blocks; more depth adds roof courses and
widens the working aisle without changing the basin's clear width. The seed varies
bay spacing and shed pitch, subject to headroom and the open slot.

```sh
blockn make provencal-basin-lavoir --seed 71 --param banks=opposed-banks \
  --variant grey-limestone-and-aged-clay --bundle builds/architect-stage/provencal-basin-lavoir
```

## German blackthorn graduation tower

`german-blackthorn-gradierwerk` models a timber saltworks tower. A continuous
open wooden flume sits over courses of faceted blackthorn bundles. Braced bents
carry a pitched roof; below the packing, a sandstone curb encloses the return
basin without closing either side walk. The model shows the dry structure,
not the circulating brine or pumps.

Choose `packing=thin-bed` (0.68 m) or `packing=deep-bed` (1.18 m), and
`silver-larch-and-slate` or `tarred-larch-and-red-tile`. The supported envelope
is 9–25 m wide, 4.8–9 m high, and 4.6–7 m deep. Wider builds add complete timber
bays, taller builds add packing courses, and deeper builds widen the side walks
without stretching the tower. The seed varies the bay spacing, roof rise and
projection of individual bundles.

```sh
blockn make german-blackthorn-gradierwerk --seed 71 --param packing=deep-bed \
  --variant tarred-larch-and-red-tile --bundle builds/architect-stage/german-blackthorn-gradierwerk
```

## Venetian squero boatyard

`venetian-squero-boatyard` is inspired by Venetian boatbuilding sheds: the
canal-facing gable is open, timber frames shelter the work area, and a sloped
stone slip continues beyond the roof to a 2.2 m uncovered apron. The model
ends at the canal edge; it does not include water or a boat.

- `slip=gentle-slip` uses a 5.5% grade; `slip=steep-slip` uses a 9.5% grade.
- `weathered-pine-and-terracotta` and `tarred-pine-and-aged-clay` change the
  timber and roof finish independently of the slip profile.
- Width 6–10 m, height 5.6–8 m, depth 10–18 m. Longer sheds add braced frames,
  siding bays and stone courses. The seed varies roof pitch and frame spacing.
  At low heights the roof flattens to preserve headroom under the cross ties.
- The quality check looks for members intruding into the central 2.7 m wide,
  2.3 m high launch corridor above the sloped floor.

```sh
blockn make venetian-squero-boatyard --seed 71 --param slip=steep-slip \
  --variant tarred-pine-and-aged-clay --bundle builds/architect-stage/venetian-squero-boatyard
```

## Scottish loch crannog

`scottish-loch-crannog` is a reconstruction-inspired loch roundhouse. It builds
an oak pile platform, a wattle enclosure under a conical thatched roof, and a
braced timber causeway aligned with the doorway. The height is measured from
the pile bases; the model does not include loch water or a shoreline.

- `deck=low-deck` sets the walking surface at 1.25 m; `deck=high-deck` at 1.95 m.
- Choose `silver-oak-and-reed` or `dark-oak-and-straw` independently of deck height.
- Width 6–9 m, height 5.8–8.5 m, depth 13–22 m. Width adds pile rows, wall bays,
  and rafters; at fixed width, extra depth adds complete causeway bays. The seed
  varies roof rise and causeway bent spacing. The quality checks verify an
  unobstructed approach and continuous causeway decking.

```sh
blockn make scottish-loch-crannog --seed 71 --param deck=high-deck \
  --variant dark-oak-and-straw --bundle builds/architect-stage/scottish-loch-crannog
```

## Japanese yatsuhashi garden bridge

`japanese-yatsuhashi-garden-bridge` is inspired by the low zigzag crossings
of Japanese gardens. Flush deck joints turn across the pond without rails;
paired timber piles on stone feet carry the stringers and plank deck. The
model does not include water or banks; height is measured from the footing base.

- `crossing=three-flight` or `crossing=five-flight` selects the zigzag plan.
- Choose `silver-hinoki-and-granite` or `warm-hinoki-and-basalt` with either plan.
- Width 3.7–5 m, height 0.85–1.5 m, depth 11–19 m. Width sets the lateral
  sweep; extra depth adds bearing bays and boards. The seed varies flight lengths.

```sh
blockn make japanese-yatsuhashi-garden-bridge --seed 71 --param crossing=five-flight \
  --variant warm-hinoki-and-basalt --bundle builds/architect-stage/japanese-yatsuhashi-garden-bridge
```

## Gujarati terraced vav

`gujarati-terraced-vav` is an open architectural study inspired by Gujarat's
stepwells. A broad stair descends through narrowing sandstone terraces to a
round draw well, whose individually cut ring stones alternate their radial
joints by course. The shaft has an open center and a paved bottom; water,
surrounding ground, and structural certification are not included.

- `descent=two-terrace` or `descent=three-terrace` changes the number of
  flights and landings. Either works with `honey-sandstone` or `rose-sandstone`.
- Width 7–11 m, height 3.2–5.2 m, depth 16–24 m. Wider builds add masonry
  units across the terraces; taller builds add risers, and deeper builds add
  landing courses. The seed varies step going.

```sh
blockn make gujarati-terraced-vav --seed 71 --param descent=three-terrace \
  --variant rose-sandstone --bundle builds/architect-stage/gujarati-terraced-vav
```

## Anti-Atlas agadir granary

`anti-atlas-agadir-granary` is a study of Moroccan Anti-Atlas communal granaries:
blank outer walls enclose an open court, with two banks of stacked storage
cells opening inward. Separate corbelled footholds lead to the upper cells,
and cedar lintels and flat joisted decks sit within the coursed masonry.
Doors and stored goods are left out so the cell interiors remain visible.

- `cells=two-storey` or `cells=three-storey` changes the number of cells and
  sets of access stones. Both work with `ochre-sandstone-and-cedar` or
  `grey-limestone-and-dark-cedar`.
- Width 8–12 m, height 5.8–7.2 m, depth 12–20 m. Longer courts add cell bays;
  wider banks add decking boards and taller tiers add access stones as needed.
  The seed varies the nominal bay pitch and the tone of individual stones.

```sh
blockn make anti-atlas-agadir-granary --seed 71 --param cells=three-storey \
  --variant ochre-sandstone-and-cedar --bundle builds/architect-stage/anti-atlas-agadir-granary
```

### San Francisco Italianate rowhouse (`san-francisco-italianate-rowhouse`)

A timber street house with a side stoop, stacked three-sided bay windows, and a
bracketed cornice. Each bay contains six inset panes in three double-hung sash
assemblies. Clapboard runs stop at openings and alternate their end joints.
The entrance and upper bays stay registered as the building grows: widths from
7.8 m add a second bay, heights from 9.5 m add a third storey, and longer
plans add floor framing and board runs. The seed varies the bay width.

- Envelope: 5.2–10.4 m wide, 7.4–12 m high, 7–15 m deep.
- `bay-profile`: `shallow-bay` (0.55 m) or `deep-bay` (0.82 m).
- Finish: `sage-and-ivory` or `blue-and-ochre`.

```sh
blockn make san-francisco-italianate-rowhouse --seed 71 \
  --param bay-profile=deep-bay --variant blue-and-ochre \
  --bundle builds/architect-stage/san-francisco-italianate-rowhouse
```

### Kerala nalukettu courtyard house (`kerala-nalukettu-courtyard-house`)

A Kerala courtyard-house study: four tiled wings share a rectangular ridge.
Each wing sheds rain both outward and toward the open court. Individual rafters
bear on the outer masonry and inner timber colonnade, and the axial front
entrance is kept clear between the posts. The model omits room partitions,
furnishings, and drainage infrastructure.

- Envelope (width × height × depth): 10–18 × 4.6–6.2 × 12–21 m.
- `plan=wide-court` gives each roof wing a 2.65 m horizontal span;
  `plan=deep-gallery` gives it 3.4 m. At fixed profile, growing the plan adds
  more tiles along each course and more post bays rather than making the roof deeper.
- `red-clay-and-laterite` or `aged-clay-and-granite`; the seed varies pitch,
  post bay spacing, and tile tones. Oak is the material catalog's hardwood proxy.

```sh
blockn make kerala-nalukettu-courtyard-house --seed 71 --param plan=deep-gallery \
  --variant aged-clay-and-granite --bundle builds/architect-stage/kerala-nalukettu-courtyard-house
blockn roll kerala-nalukettu-courtyard-house --seed 71
```

### Svan stone tower house (`svan-stone-tower-house`)

A study of the tower houses of Georgia's Upper Svaneti. Coursed masonry tapers
inward from a rectangular base, with a raised entry, narrow shaft lights, and
an arcaded upper storey projecting over stepped corbels. Individual slates
follow four hip faces. This is an exterior shell study, without interior
floors or ladders.

- Envelope: 4.8–7 m wide and deep, 13–21 m high. Larger envelopes add masonry
  courses and slate units; the arches retain their span.
- `crown=paired-lights` or `crown=triple-lights` sets the arches per face.
- `grey-limestone-and-slate` or `warm-sandstone-and-slate` sets the finish.
  The seed varies the wall batter and roof rise.

```sh
blockn make svan-stone-tower-house --seed 71 --param crown=triple-lights \
  --variant warm-sandstone-and-slate --bundle builds/architect-stage/svan-stone-tower-house
```

### North Holland stolp farmhouse (`north-holland-stolp-farmhouse`)

A low brick perimeter sits beneath a steep four-sided roof. Inside, four
stone-footed oak posts, ties and knee braces define the tall central hay bay.
Principal rafters pass over the posts; shorter rafters and separate covering
units follow the four hips. This is an open interior study, without domestic
partitions, stall fittings, or a hay loft floor.

- Envelope (width × height × depth): 9–12 × 7.8–10.8 × 12.5–16 m.
- `plan=central-wagon-entry` or `plan=side-wagon-entry`; the 2.04 m opening
  retains its width while the perimeter adds masonry, window bays and roof units.
- `red-brick-and-reed` or `buff-brick-and-clay`. The seed varies the hay-frame
  span and hip pitch; the eaves stay high enough for the wagon opening.

```sh
blockn make north-holland-stolp-farmhouse --seed 71 --param plan=side-wagon-entry \
  --variant buff-brick-and-clay --bundle builds/architect-stage/north-holland-stolp-farmhouse-side-wagon-entry
blockn roll north-holland-stolp-farmhouse --seed 71
```

### Puno Altiplano putuco (`puno-altiplano-putuco`)

A procedural interpretation of the Altiplano's *champa* (cut sod) shelters:
small rectangular plans, low lintelled entrances and inward-stepped roofs
closed at the crown. The roof grows out of the wall courses, without rafters.
Alternating corner bonds tie the crown together. A course can step inward by
at most 135 mm; a wider plan adds courses and sod units instead of scaling
up the entrance or the units. The seed varies shoulder height and sod tones.

- **Envelope:** 3–5 m wide, 3.2–5.6 m high, 3–5 m deep.
- **Crown:** `straight-corbel` or `rounded-shoulder`.
- **Finish:** `golden-sod` or `grey-brown-sod`.

```sh
python -m blockn make puno-altiplano-putuco --seed 71 \
  --param crown=rounded-shoulder --variant golden-sod \
  --bundle builds/architect-stage/puno-altiplano-putuco
```

The corbel rules check geometry, not load capacity or weatherproofing.

### Lofoten stockfish rack (`lofoten-stockfish-hjell`)

An interpretation of Lofoten's triangular *hjell*: rack faces lean together
at the ridge, with no roof or cladding to block drying winds. The timber
bents sit on paired granite feet and carry collars, alternating longitudinal
braces and rows of hanging rails. The rails meet over the bents. Longer racks
add braced spans at a seeded pitch; taller racks add rail rows at fixed spacing.
The model represents the drying structure, without fish or terrain.

- **Envelope:** 3–5 m wide, 3.4–6 m high, 5–20 m long.
- **Rail spacing:** `open-spaced` (640 mm) or `close-spaced` (400 mm).
- **Finish:** `silvered-pine` or `warm-pine`.

```sh
blockn make lofoten-stockfish-hjell --seed 71 --param rails=close-spaced \
  --variant warm-pine --bundle builds/architect-stage/lofoten-stockfish-hjell-close
```

### Dartmoor granite clapper bridge (`dartmoor-granite-clapper-bridge`)

An unrailed crossing inspired by Dartmoor's dry-stone clapper bridges. Each
span is a single granite deck slab, not an arch. Slab joints land on broad
capstones atop stacked piers. Longer crossings add open water bays instead
of stretching the slabs; taller crossings add pier courses. Seeded variation
changes the target span length and the chamfers on the slab corners.

- **Envelope:** 1.2–2.4 m wide, 1–2.2 m high, 5–18 m long.
- **Pier plan:** `square-piers` or `pointed-cutwaters` (nose on both stream faces).
- **Finish:** `silver-granite` or `lichen-granite`.
- Water, banks, and approaches are not modeled; this is not a structural design.

```sh
blockn make dartmoor-granite-clapper-bridge --seed 71 \
  --param pier_plan=pointed-cutwaters --variant lichen-granite \
  --bundle builds/architect-stage/dartmoor-granite-clapper-bridge
```

### Welsh bank limekiln (`welsh-bank-limekiln`)

A masonry kiln inspired by Welsh bank-built limeworks. The front draw arch is
built from individual cut voussoirs and fitted spandrels. Behind it, the low
chamber meets an open charging pot lined with wedge-shaped stone courses.
The kiln models the masonry only; the charging bank and firing equipment
are not included.

- **Envelope:** 4.4–8 m wide, 3.6–7 m high, 4–7 m deep.
- **Pot:** `straight-pot` or `flared-pot`. The flared version opens in stepped
  courses toward its charging mouth. Taller builds add courses and wider
  builds add stones without scaling the draw arch.
- **Stone:** `grey-limestone` or `rust-sandstone`. The seed varies the draw span.

```sh
blockn make welsh-bank-limekiln --seed 71 --param pot=flared-pot \
  --variant rust-sandstone --bundle builds/architect-stage/welsh-bank-limekiln
```

### Shetland horizontal click mill (`shetland-horizontal-click-mill`)

Inspired by Shetland's small grain mills, this stone millhouse straddles an
open tailrace. An inclined three-board launder delivers water off-center to a
horizontal paddle wheel. A vertical spindle passes through the timber floor
and drives the upper millstone directly, without gearing. The model includes
the wheel, millstones, and coursed stone shell under a slate roof, but not the
stream, upstream dam, or raised approach bank.

- **Envelope:** 3.6–6 m wide, 4.3–6 m high, 6–11 m deep, including the launder.
- **Runner:** `eight-paddles` or `twelve-paddles`.
- **Finish:** `grey-stone-and-slate` or `warm-stone-and-slate`.
- Deeper plans add joists, rafters, and slates without lengthening the wheel's
  paddles. The seed varies roof pitch and rafter spacing.

```sh
blockn make shetland-horizontal-click-mill --seed 71 --param runner=twelve-paddles \
  --variant warm-stone-and-slate --bundle builds/architect-stage/shetland-horizontal-click-mill
```

### Dutch timber drawbridge (`dutch-timber-ophaalbrug`)

Inspired by Dutch single-leaf canal drawbridges. Twin timber balance beams
pivot on a braced portal and lift the road deck through two vertical iron
links. The upper and lower pivots are vertically aligned, with equal crank
radii, so the links stay vertical when the leaf is raised. The rear ends
carry cast-iron counterweights. Brick abutments stop at the navigation gap.

- **Size inputs:** 2.6–4.4 m wide, 3.2–5 m portal height, 6–10 m deep.
  The raised balance beams extend above the specified portal height.
- **Pose:** `road-open` (deck down) or `canal-open` (deck raised).
- **Finish:** `white-oak-and-red-brick` or `green-oak-and-buff-brick`.
- Longer spans add deck boards; wider decks add longitudinal stringers.
  The seed varies the raised angle. These are static poses, not a rigged
  mechanism or a structural specification. Water and towpaths are omitted.

```sh
blockn make dutch-timber-ophaalbrug --seed 71 --param pose=canal-open \
  --variant green-oak-and-buff-brick --bundle builds/architect-stage/dutch-timber-ophaalbrug
```

### Valais timber bisse (`valais-timber-bisse`)

Inspired by the timber sections of Swiss Valais irrigation channels. An open
wooden trough descends continuously across stone-footed timber trestles. The
floor and cheek joints meet over the caps, outside cleats hold the cheeks, and
longitudinal braces tie neighboring frames together. This models a freestanding
section, not a cliff anchorage or a water simulation.

- **Size inputs:** 1.5–2.8 m wide, 1.8–5 m at the upstream rim, 5–22 m long.
- **Bracing:** `knee-braced` or `raking-struts`.
- **Finish:** `silver-timber-and-granite` or `warm-timber-and-sandstone`.
- Longer runs add complete bays. The seed varies the downhill slope and trestle spacing.

```sh
blockn make valais-timber-bisse --seed 71 --param bracing=raking-struts \
  --variant warm-timber-and-sandstone --bundle builds/architect-stage/valais-timber-bisse
```

### Paris iron market pavilion (`paris-baltard-market-pavilion`)

Inspired by Victor Baltard's Paris market halls, this open-ended pavilion has
cast-iron transverse arches over a clear central nave, lower lean-to aisles,
and a raised clerestory. Slender columns sit on brick pedestals rather than
continuous walls, leaving the trading floor accessible from all sides.
This is an architectural interpretation, not a reconstruction of Les Halles.

- **Envelope:** 8–16 m wide, 6–10 m high, 8–24 m deep.
- **Clerestory:** `glazed` or `louvered`.
- **Finish:** `green-iron-and-red-brick` or `blue-iron-and-buff-brick`.
- Longer halls add transverse frames and window bays. Wider halls add slate
  courses; squat halls reduce the nave roof pitch to preserve headroom.
  The seed varies the frame spacing and roof pitch.

```sh
blockn make paris-baltard-market-pavilion --seed 71 --param clerestory=glazed \
  --variant green-iron-and-red-brick --bundle builds/architect-stage/paris-baltard-market-pavilion
```

### Charleston single house (`charleston-single-house`)

This narrow, street-gabled house takes its cues from Charleston's single-house
tradition: aligned sash windows face the street, while a separate privacy door
and brick steps lead into stacked side piazzas. The quieter opposite wall has
no openings. The model represents exterior architecture, not an interior plan.

- **Envelope:** 6–9 m wide, 7.5–11 m high, 9–19 m deep.
- **Piazza:** `right-piazza` or `left-piazza`, viewed from the street at −Z.
- **Finishes:** `cream-and-green` or `blue-and-white`.
- Length growth adds full post and deck bays. At 10 m high, the design adds a
  third gallery level instead of continuing to stretch the two-storey elevation.
  The seed varies bay spacing and roof rise; sash and door sizes remain fixed.

```sh
blockn make charleston-single-house --seed 71 --param piazza=right-piazza \
  --variant cream-and-green --bundle builds/architect-stage/charleston-single-house
```

### Takada gangi merchant arcade (`takada-gangi-merchant-arcade`)

Inspired by the covered walks of Takada in Niigata, Japan, this timber
merchant frontage keeps the pedestrian route open at both ends so adjacent
frontages can continue it. Granite footings carry an outer row of cedar
posts, while a ledger ties the lean-to back to the lattice shopfront. The
arcade roof pitches toward the street, away from the shop wall. The model
represents the exterior, not the shop interior or a snow-load assessment.

- **Envelope:** 5.8–10 m wide, 5.6–8 m high, 6–20 m deep.
- **Walk:** `compact-walk` or `deep-walk` (1.85 m or 2.45 m nominal, from shop face to post center).
- **Finishes:** `cedar-and-black-tile` or `dark-cedar-and-smoked-tile`.
- Longer frontages add complete post, ledger and lattice bays. The seed
  varies bay pitch and main roof rise; it does not scale the walk headroom.

```sh
blockn make takada-gangi-merchant-arcade --seed 42 --param walk=deep-walk \
  --variant dark-cedar-and-smoked-tile --bundle builds/architect-stage/takada-gangi-merchant-arcade-deep
```

## Akseki buttoned house (`akseki-dugmeli-house`)

Inspired by the *düğmeli ev* houses of Akseki in Türkiye, this dwelling
laces coursed limestone with pairs of horizontal timber rails. Short ties
cross the wall and project beyond its face as the characteristic “buttons.”
Timber lintels carry the masonry above the doorway and shuttered openings;
individual rafters and clay tiles form a gabled roof over the upper floor.

- **Envelope:** 5.4–9 m wide, 6.3–9.5 m high, 6–16 m deep.
- **Lacing:** `regular-lacing` or `close-lacing` (nominal maximum tie pitches
  of 0.74 m and 0.52 m before seeded variation).
- **Finishes:** `pale-limestone-and-red-clay` or `warm-limestone-and-aged-clay`.
- Longer walls add ties, window bays, and joists; taller walls add laced
  masonry lifts above the windows. The seed varies roof pitch and tie spacing.
  This is a visual construction model, not a structural assessment.

```sh
blockn make akseki-dugmeli-house --seed 42 --param lacing=close-lacing \
  --variant warm-limestone-and-aged-clay --bundle builds/architect-stage/akseki-dugmeli-house-close
```

## Wealden open hall house (`wealden-open-hall-house`)

Inspired by the late-medieval timber houses of southeast England. Two
jettied end chambers flank a recessed, double-height central hall. The
front roofline continues across the recess on a flying wall plate seated
on raking brackets. Oak framing surrounds lime-rendered infill, with a
continuous tiled gable roof over both chambers and the hall.

- **Envelope:** 9–18 m wide, 6.8–9.8 m high, 5.4–8 m deep.
- **Recess:** `shallow-recess` (0.48 m) or `deep-recess` (0.72 m).
- **Finishes:** `limewash-and-red-tile` or `ochre-and-weathered-tile`.
- Wider houses add central hall bays rather than extending the chamber
  floors into the hall. The seed varies the chamber span and roof pitch.

```sh
blockn make wealden-open-hall-house --seed 42 --param recess=deep-recess \
  --variant ochre-and-weathered-tile --bundle builds/architect-stage/wealden-open-hall-house-deep
```

## Chiloé tidal palafito (`chiloe-tidal-palafito`)

Inspired by the tidal-edge houses of Castro, Chile. A narrow, street-gabled
house stands on paired timber piles with diagonal bracing below a level
floor. Staggered courses of small overlapping shakes clad the walls; the
waterside gallery sits under the main roof and has its own doorway from
inside. This is a visual construction model, not a tidal foundation or
structural assessment.

- **Envelope:** 4.8–7.2 m wide, 6.4–9 m high, 7.5–16 m deep.
- **Gallery:** `open-gallery` with a timber balustrade, or `glazed-gallery`
  with a band of windows over a shingled apron.
- **Finishes:** `ochre-and-teal` or `indigo-and-ivory`.
- Longer houses add braced pile bays without stretching the 1.22 m gallery
  or the sash openings. The seed varies the bay spacing and roof pitch.

```sh
blockn make chiloe-tidal-palafito --seed 42 --param gallery=glazed-gallery \
  --variant indigo-and-ivory --bundle builds/architect-stage/chiloe-tidal-palafito-glazed
```

## Bologna masonry street portico (`bologna-masonry-street-portico`)

Inspired by Bologna’s covered streets. Repeated brick piers on stone plinths
carry individual arch wedges and plastered spandrels. A tiled shed canopy
covers an end-to-end pedestrian strip between the arcade and a continuous
shop wall with recessed timber doors. This is a street fragment rather than
an upper-storey building or a structural design.

- **Envelope:** 3–5 m wide, 4.8–6.4 m high, 7.5–21 m along the street (`depth`).
- **Arch:** `round-arch` or `low-arch` (a flattened elliptical profile).
- **Finishes:** `ochre-and-red-brick` or `rose-and-pale-stone`.
- The seed varies the target bay pitch. Longer frontages add bays while
  keeping shop doors and pier sections fixed; the clear walk stays open at both ends.

```sh
blockn make bologna-masonry-street-portico --seed 42 --param arch=low-arch \
  --variant rose-and-pale-stone --bundle builds/architect-stage/bologna-masonry-street-portico-low
```

## Queenslander verandah house (`queenslander-verandah-house`)

Inspired by Queensland’s raised timber houses. Stumps lift a bearer-and-joist
floor above open ground. A broad, balustraded verandah wraps the weatherboard
rooms on four sides, reached by a central outside stair. A shallow skirt roof
shades the verandah and meets the steeper hipped roof above the enclosed rooms.
This is a visual model, not a cyclone-rated structural design.

- **Envelope:** 7.6–12 m wide, 6.4–8.4 m high, 11–19 m deep including the stair.
- **Stumps:** `low-stumps` (0.95 m floor) or `high-stumps` (1.45 m floor).
- **Finishes:** `cream-and-oxide-red` or `sage-and-silver`.
- Larger plans add framing and window bays rather than widening the sashes.
  The verandah setback stays fixed at 1.77 m; the seed varies the target bay
  pitch and the hip length.

```sh
blockn make queenslander-verandah-house --seed 42 --param stumps=high-stumps \
  --variant sage-and-silver --bundle builds/architect-stage/queenslander-verandah-house-high
```

## Haut-Doubs tuyé smokehouse (`haut-doubs-tuye-smokehouse`)

Inspired by farmhouses of France’s Haut-Doubs. A masonry shell and boarded
end gables shelter a central hearth beneath a four-sided timber tuyé. Its
open mouth draws through a tapered, board-built hood. The tiled or slated
roof is cut at the actual intersection with the hood, not drawn across the
smoke path. This is a visual construction model, not a working chimney design.

- **Envelope:** 6.4–10 m wide, 7.4–10 m high, 8–16 m deep.
- **Throat:** `square-throat` (0.68 m outside width) or `broad-throat`
  (1.04 m outside width), both square in plan.
- **Finishes:** `limewashed-stone-and-slate` or `warm-limestone-and-tile`.
- Larger plans add stone courses, roof units, rafters and window bays without
  resizing the doorway. The seed varies the hood footprint and ridge height.

```sh
blockn make haut-doubs-tuye-smokehouse --seed 42 --param throat=broad-throat \
  --variant warm-limestone-and-tile --bundle builds/architect-stage/haut-doubs-tuye-smokehouse-broad
```

## Fijian yavu bure (`fijian-yavu-bure`)

Inspired by Fijian timber-and-thatch bure on raised stone platforms (yavu).
A deep, four-sided hipped roof shades panelled walls with a weave-like relief.
The model represents one rectangular form, not the full range of Fijian building traditions.

- **Roof envelope:** 5.4–8 m wide, 5.4–8 m high, 8–15 m deep. The stair
  projects roughly 0.33 m (low platform) or 0.83 m (high platform) beyond the eave.
- **Platform:** `low-yavu` (0.48 m) or `high-yavu` (0.84 m). The raised floor
  is reached by individual stone steps, with a fixed 0.98 × 1.86 m open entry.
- **Finishes:** `gold-thatch-and-grey-stone` or `weathered-thatch-and-dark-stone`.
- Larger footprints add masonry units, timber-framed wall bays, rafters and
  thatch courses. The seed varies the hip run and target wall-bay spacing.

```sh
blockn make fijian-yavu-bure --seed 42 --param platform=high-yavu \
  --variant weathered-thatch-and-dark-stone --bundle builds/architect-stage/fijian-yavu-bure-high
```

## Bergen Bryggen warehouse (`bergen-bryggen-warehouse`)

Inspired by the narrow timber warehouses of Bergen’s Bryggen waterfront.
The quay-facing gable stacks open loading mouths below a projecting hoist.
Folded-back timber doors flank the openings; plank floors sit on joists and
longitudinal girts. A steep roof is laid in staggered courses over battens.
This is a visual model of one warehouse, not a reconstruction of a particular building.

- **Envelope:** 5–7 m wide, 7.5–11 m high, 8–20 m deep.
- **Loading doors:** `single-leaf` (1.24 m nominal opening) or `double-leaf`
  (1.58 m nominal opening). Both have fixed 1.88 m nominal opening height.
- **Finishes:** `ochre-and-clay` or `oxide-red-and-slate`.
- Greater depth adds framed bays. At 9.2 m tall the warehouse gains a third
  loading storey. The seed varies frame spacing and roof pitch within the envelope.

```sh
blockn make bergen-bryggen-warehouse --seed 42 --param loading-doors=double-leaf \
  --variant oxide-red-and-slate --bundle builds/architect-stage/bergen-bryggen-warehouse-double
```

## Maltese dry-stone girna (`maltese-dry-stone-girna`)

A rural field shelter inspired by Malta’s dry-stone giren. The battered
limestone wall leaves a clear 0.80 m throat under a low 1.42 m lintel.
Inside, successive stone rings step inward, leaving a chamber beneath a
flat closure stone instead of a pointed roof. The doorway is intentionally low.

- **Nominal ground plan:** 3.8–6 m on each axis; equal spans give a round plan.
  The open doorway and inward batter reduce the measured front-to-back extent.
- **Height:** 2.7–4.2 m, with `low-shoulder` or `high-shoulder` profiles.
- **Finishes:** `honey-limestone` or `silver-limestone`.
- Bigger spans add stones and corbel courses without widening the entry throat.
  The seed varies the batter, target stone spacing, and limestone tones.

```sh
blockn make maltese-dry-stone-girna --seed 42 --param shoulder=high-shoulder \
  --variant silver-limestone --bundle builds/architect-stage/maltese-dry-stone-girna-high
```

## Sámi njalla pole cache (`sami-njalla-pole-cache`)

A raised food store inspired by Sámi njalla caches. One flared timber pole
supports a log chamber with a gable door and battened roof boards. Access
would use a removable ladder, not included in the model.

- **Envelope:** 1.8–2.8 m wide, 3.4–4.6 m tall, 2–3.2 m deep.
- **Pole:** `round` or `hewn-octagon`; **finishes:** `tarred-pine` or `silver-pine`.
- Longer caches add joists, rafters, and roof strips; taller chambers add log
  courses without enlarging the 0.68 × 1.02 m door aperture. The seed varies
  roof rise, board spacing, and log tones.

```sh
blockn make sami-njalla-pole-cache --seed 42 --param pole-shape=hewn-octagon \
  --variant silver-pine --bundle builds/architect-stage/sami-njalla-pole-cache-hewn
```

## Sana'a brick tower house (`sanaa-brick-tower-house`)

Inspired by the tower houses of Old Sana'a, Yemen: a coursed stone base carries
russet or umber brick upper floors, with white or ivory gypsum-look bands and
semicircular qamariya fanlights above recessed shutters. A stepped parapet
encloses the flat roof terrace. Timber joists carry the floors and roof deck.

Wider or deeper plans add façade bays; taller towers add complete storeys.
The fanlight opening stays 0.88 m wide. The seed varies target bay spacing and
masonry tones. Supported size: 4.8–8.4 m wide, 9–17 m high, 4.8–9.6 m deep.
Choose `clear-fanlights` or `colored-fanlights` independently of the finish.

```sh
blockn make sanaa-brick-tower-house --seed 42 --param fanlight=colored-fanlights \
  --variant umber-brick-and-ivory-gypsum --bundle builds/architect-stage/sanaa-brick-tower-house-colored
```

## Valais raccard granary (`valais-raccard-granary`)

Inspired by the raised log granaries of Valais, Switzerland. Two rows of short
wooden pedestals carry broad, overhanging stone discs below the sill beams.
The discs interrupt the climbing path from the ground to the grain store.
The loading door opens onto a 0.94 m nominal drying gallery under the gable
roof. The gallery ends are left open for access by a removable ladder (not
included in the model).

- **Envelope:** 4.8–8 m wide, 4.6–7.2 m high, 5–10 m deep.
- **Gallery:** `left-gallery` or `right-gallery`.
- **Finishes:** `dark-larch-and-stone` or `silver-larch-and-shingle`.
- Longer granaries add paired supports, joists, and roof members; taller ones
  add log courses. The loading aperture stays 0.86 × 1.56 m. The seed varies
  roof pitch, target support spacing, and log tones.

```sh
blockn make valais-raccard-granary --seed 42 --param gallery=right-gallery \
  --variant silver-larch-and-shingle --bundle builds/architect-stage/valais-raccard-granary-right
```

## Atlas tighremt courtyard house (`atlas-tighremt-courtyard-house`)

Inspired by southern Moroccan earthen tighremts: a sandstone base supports
battered earthen corner towers, with narrow upper openings and diamond reliefs.
Low, flat-roofed wings frame an open court. Aligned 1.34 m openings in the front
wing make an entry passage, and inward-facing openings serve the other three wings.

The envelope spans **10–20 m wide, 7.5–13 m high, and 10–22 m deep**. Wider plans
add wall panels and roof joists; taller towers add earthen lifts. The seed varies
wall tone, tower batter, and wing depth without changing the entry opening.
Choose `stepped-crown` or `plain-crown` independently of `red-earth` or `golden-earth`.
This is a visual interpretation, not a documented reconstruction or structural design.

```bash
blockn make atlas-tighremt-courtyard-house --seed 42 --param crown=stepped-crown \
  --variant red-earth --bundle builds/architect-stage/atlas-tighremt-courtyard-house
```

## Ine funaya boathouse (`ine-funaya-boathouse`)

Inspired by the boat houses of Ine, Japan. The waterfront face leaves open
boat slips beneath cedar-clad upper rooms. A shared tiled gable roof shelters
one, two, or three slips; the landward wall closes the back of each slip.
This is an architectural interpretation, without terrain, water, or interiors.

- **Envelope:** 4.4–15 m wide, 5.7–7.6 m high, 6–10 m deep.
- **Growth:** a second slip appears at 8.6 m and a third at 12.6 m. Each
  has a 2.65 m mouth. Deeper plans add frame stations and floor joists.
- **Seed:** varies frame spacing, roof pitch, and cedar board tones.
- **Options:** `timber-lattice` or `glazed-sashes`, independently of
  `cedar-and-charcoal-tile` or `silver-cedar-and-brown-tile`.

```sh
blockn make ine-funaya-boathouse --seed 42 --param screen=glazed-sashes \
  --variant silver-cedar-and-brown-tile --bundle builds/architect-stage/ine-funaya-boathouse-glazed
```

## Nilgiri Toda barrel house (`nilgiri-toda-barrel-house`)

Inspired by the low-entry, barrel-roof dwellings of the Toda people of the
Nilgiris. Curved ribs spring from the stone base and carry a continuous thatched
shell with staggered seams. Stone end walls are coursed to the vault profile;
the front bond leaves a **0.58 × 0.78 m** opening under a granite lintel.
This is a procedural interpretation, not a measured reconstruction.

- **Envelope:** 3.2–5.4 m wide, 2.5–3.9 m high, and 4.2–8.4 m deep.
- **Growth:** longer buildings add rib frames and thatch panels; taller vaults
  add curved roof segments and masonry courses. The entry stays fixed.
- **Seed:** varies shoulder curvature, target frame spacing, and member tones.
- **Options:** `round-vault` or `full-shoulder-vault`, independently of
  `gold-thatch-and-grey-granite` or `aged-thatch-and-dark-granite`.

```sh
blockn make nilgiri-toda-barrel-house --seed 42 --param vault=full-shoulder-vault \
  --variant aged-thatch-and-dark-granite --bundle builds/architect-stage/nilgiri-toda-barrel-house-full
```

## Georgian darbazi hall (`georgian-darbazi-hall`)

Inspired by the Georgian darbazi and its *gvirgvini* (timber crown). Alternating
pairs of beams cross at right angles and step inward, leaving an open oculus over
the central hearth. An earth-covered timber deck surrounds the oculus; coursed
stone walls frame a fixed **1.00 × 1.94 m** entrance. This is a procedural
interpretation, not a measured reconstruction or a structural design.

- **Envelope:** 4.8–8 m wide, 4.2–6.4 m high, and 5.2–9 m deep.
- **Growth:** larger spans add beam courses and roof boards. Corbel steps stay
  at or below 225 mm; rectangular plans keep their wider span at the base.
- **Seed:** varies the wall head and earth tones, and selects an unpinned crown.
- **Options:** `compact-crown` (0.64 m clear) or `wide-crown` (0.98 m clear),
  independently of `warm-rubble-and-dry-earth` or `dark-basalt-and-mossy-earth`.

```sh
blockn make georgian-darbazi-hall --seed 42 --param crown=wide-crown \
  --variant dark-basalt-and-mossy-earth --bundle builds/architect-stage/georgian-darbazi-hall-wide
```

### Maramureș wooden church (`maramures-wooden-church`)

Inspired by the historic timber churches of Maramureș, Romania: a horizontal-log
nave on a stone plinth, narrow side windows, and a tall west tower with an open,
railed gallery. Four continuous posts carry the gallery above the roof, and
shingle courses stop at the tower opening. This is a procedural interpretation,
not a measured reconstruction or structural design.

- **Envelope:** 5–8 m wide, 11–17 m high, and 9–16 m deep.
- **Growth:** longer plans add window bays and shingle courses retain bounded
  pieces. The west opening stays 1.03 m wide and side glazing stays 0.48 × 0.81 m.
- **Seed:** varies the wall head and target window spacing.
- **Options:** `single-eave` or `flared-eave` (a shallower lower skirt);
  independently, `silver-oak-and-grey-shingle` or `dark-oak-and-brown-shingle`.

```sh
blockn make maramures-wooden-church --seed 42 --param eaves=flared-eave \
  --variant silver-oak-and-grey-shingle --bundle builds/architect-stage/maramures-wooden-church
```

### Basque caserío farmhouse (`basque-caserio-farmhouse`)

A procedural interpretation of Basque farmhouses with lower masonry walls, a
recessed shelter (*atari*) below the timber-framed gable, and a broad clay-tile
roof. The sheltered entrance has two boarded doors set back 1.85 m. The upper
front is laid out as framed plaster bays with paired casements, not painted
onto a solid front wall. This is not a structural design or a reconstruction
of a specific farmhouse.

- **Envelope:** 8–12 m wide, 6.8–8.5 m tall, and 9–15 m deep.
- **Growth:** wider gables add framed cells and tile courses; deeper plans add
  paired rafters and tile joints. Door and casement sizes stay fixed.
- **Seed:** varies the roof pitch, rafter spacing, and individual tile tones.
- **Options:** `atari=single-lintel` leaves the porch undivided;
  `atari=central-post` divides it into two openings. Either can use
  `oxblood-and-cream` or `dark-oak-and-limewash`.

```sh
blockn make basque-caserio-farmhouse --seed 42 --param atari=single-lintel \
  --variant oxblood-and-cream --bundle builds/architect-stage/basque-caserio-farmhouse
```

### Altiplano stone chullpa (`altiplano-stone-chullpa`)

Inspired by rectangular stone funerary towers of the Andean Altiplano. This
interpretation uses a stepped plinth, a hollow chamber, alternating through
courses at the corners, and a raised east-facing opening (+X) with a single
lintel. The orientation is a rule of this model, not a claim about every
chullpa. This is neither a measured reconstruction nor structural design.

- **Envelope:** 3–4.8 m wide, 3.6–6.4 m tall, and 3–4.8 m deep.
- **Growth:** taller towers add courses; wider plans add stones and cap slabs.
  On broad plans, inward-stepped corbel courses shorten the cap span.
  The portal remains 0.62 m wide by 0.88 m high above a 0.48 m sill.
- **Seed:** varies batter, target joint spacing, and individual stone tones.
- **Options:** `crown=flush-cap` or `crown=projecting-cornice`, independently
  of `warm-rhyolite` or `grey-andesite`. Physics uses granite as a library proxy.

```sh
blockn make altiplano-stone-chullpa --seed 42 --param crown=projecting-cornice \
  --variant warm-rhyolite --bundle builds/architect-stage/altiplano-stone-chullpa
```

### Compact thatched Iban longhouse (`iban-ruai-longhouse`)

A second interpretation of the Bornean Iban longhouse, alongside the larger
shingled `iban-longhouse`. A continuous roof shelters a raised shared gallery
(*ruai*), with one doorway from the gallery into each family room (*bilik*).
Stairs at both ends land in the gallery. This is a procedural interpretation,
not a reconstruction or structural design.

- **Envelope:** 6–9 m wide, 5–7.5 m high, and 8–22 m long.
- **Growth:** length adds family bays; each has an 880 mm × 1.90 m opening.
  Width adds room space without changing the 2.05 m gallery strip (measured
  from the deck edge to the partition centreline).
- **Seed:** varies bay and roof proportions, as well as timber and thatch tones.
- **Options:** `gallery=open-ruai` or `gallery=railed-ruai`, independently of
  `russet-timber-and-thatch` or `silver-timber-and-aged-thatch`.

```sh
blockn make iban-ruai-longhouse --seed 42 --param gallery=railed-ruai \
  --variant silver-timber-and-aged-thatch --bundle builds/architect-stage/iban-ruai-longhouse-railed
```

### Valencian huerta barraca (`valencian-huerta-barraca`)

A procedural interpretation of the thatched farm dwelling of Valencia's
*huerta*: a steep paired-rafter roof, limewashed earth-brick walls, timber
ridge crosses, and an off-centre doorway beside a shuttered gable window.

- **Envelope:** 4.2–5.4 m wide, 6–7.2 m high (to the crosses), and 6–12 m long.
- **Growth:** longer dwellings add tied rafter frames. Walls and gables are
  laid in courses, and both pitches use overlapping thatch courses. The
  entry stays 920 mm wide × 1.95 m high.
- **Options:** `facade=left-entry` or `facade=right-entry` as seen from the
  approach, independent of `indigo-limewash` and `ochre-limewash` finishes.
  The seed varies door offset, eaves, frame spacing, and thatch tones.

```sh
blockn make valencian-huerta-barraca --seed 73 --param facade=right-entry \
  --variant ochre-limewash --bundle builds/architect-stage/valencian-huerta-barraca-ochre
```

### Ticino stone rustico (`ticino-stone-rustico`)

A procedural interpretation of a stone dwelling from Ticino: coursed rubble
walls, a recessed lintelled entry, longitudinal timber purlins, and heavy
lapping stone roofing slabs (*piode*) with staggered joints.

- **Envelope:** 4.2–6.4 m wide, 4.4–6.6 m high, 5–11 m long.
- **Growth:** more length adds stone and slab units; more width adds roof
  courses. The ground-floor doorway remains 840 mm wide × 1.84 m high.
- **Options:** `loft=loft-vent` or `loft=shuttered-loft`, independent of
  `silver-stone-chestnut` and `warm-stone-oxide` finishes. The seed varies
  pitch, masonry module length, and individual stone tones.

```sh
blockn make ticino-stone-rustico --seed 73 --param loft=shuttered-loft \
  --variant warm-stone-oxide --bundle builds/architect-stage/ticino-stone-rustico-oxide
```

### Pantelleria dammuso (`pantelleria-dammuso`)

A procedural interpretation of Pantelleria's volcanic-stone buildings. Thick
lava-stone walls carry an elliptical masonry barrel vault. The pale plaster
cap sheds rain toward low channels along the two springing edges; this model
stops at the channels and does not include cistern plumbing.

- **Envelope:** 4.6–7 m wide, 3.8–5.6 m high, and 5.4–11 m long.
- **Growth:** longer buildings add staggered voussoirs and channel segments.
  The recessed entry stays 920 mm wide × 1.94 m high through a 700 mm wall.
- **Options:** `vault=low-vault` or `vault=high-vault`, independent of
  `black-lava-whitewash` and `russet-lava-ivory`. Seeded variation affects the
  rise, doorway offset, and masonry tones.

```sh
blockn make pantelleria-dammuso --seed 42 --param vault=high-vault \
  --variant russet-lava-ivory --bundle builds/architect-stage/pantelleria-dammuso-high
```

### Madeiran Santana house (`madeiran-santana-house`)

Inspired by Santana's traditional triangular houses: steep thatch almost
reaches the ground on both sides, leaving the painted, vertically boarded
ends for the entrance and shutters. A low basalt plinth lifts the timber
sills off the ground. Paired rafters and collars repeat down the plan,
with a partial loft over the interior.

- **Envelope:** 4.6–6.2 m wide, 4.5–5.8 m tall, and 4.8–9.6 m long.
- **Growth:** longer plans add frames and staggered thatch lengths rather
  than stretching the 820 × 1830 mm doorway. The roof pitch follows width
  and height; the seed varies frame spacing, skirt height, and straw tones.
- **Options:** `gable=single-shutter` (high central shutter) or
  `gable=paired-shutters` (low flanking shutters), with either
  `red-blue-golden-thatch` or `red-green-weathered-thatch`.

```sh
blockn make madeiran-santana-house --seed 42 --param gable=paired-shutters \
  --variant red-green-weathered-thatch --bundle builds/architect-stage/madeiran-santana-house-paired
```

### Breton granite longère (`breton-granite-longere`)

A Breton-inspired linear farmhouse with a coursed granite envelope, lintelled
openings concentrated on the long frontage, and a steep roof of staggered,
lapped slate courses between two masonry end stacks. Depth runs along the
ridge: lengthening the house adds facade bays, rafters and slates without
stretching the entrances. The `plan` control places either a single entrance
or two separate entrances along the frontage; it does not furnish interiors.

- Envelope: 5–7 m wide, 5.2–6.7 m high, 9–21 m along the ridge.
- Plans: `single-dwelling`, `paired-dwellings`.
- Finishes: `silver-granite-blue`, `rose-granite-green`.

```sh
blockn make breton-granite-longere --seed 23 --param plan=paired-dwellings \
  --variant rose-granite-green --out longere.glb
```

### Engadine sgraffito farmhouse (`engadine-sgraffito-farmhouse`)

An Engadine-inspired Alpine farmhouse with thick plastered walls, deep-set
mullioned lights, a boarded entrance, and a lapped slate gable roof. Front
windows have a 1.38 m exterior opening that narrows to 0.74 m over 0.55 m of
wall depth. Geometric inserts evoke incised sgraffito rather than reproducing
an individual historic facade.

- Envelope: 6.4–11 m wide, 6.2–8 m high, 7–14 m deep.
- Wider plans add window bays; deeper plans add rafters and slates. Neither
  change stretches the doorway. The seed varies bay spacing and slate tones.
- `ornament=diamond-band` or `ornament=rosette-band` works with either
  `chalk-and-graphite` or `cream-and-umber`.

```sh
blockn make engadine-sgraffito-farmhouse --seed 37 --param ornament=rosette-band \
  --variant cream-and-umber --out engadine.glb
```

### Toba Batak ruma (`toba-batak-ruma`)

A raised timber dwelling inspired by the traditional houses around Lake Toba.
Stone pads carry repeated post frames, and a stair rises to a fixed-width
entry. Tapered end screens lean outward beneath a saddle roof of lapped
ijuk-inspired thatch strips. The applied diamonds are an abstract ornament,
not a reproduction of traditional carving.

- Envelope: 5–8 m wide, 6.8–9 m tall, and 8–15 m long.
- Longer plans add post frames and roofing bays instead of stretching the
  entrance. The seed varies frame spacing and ridge sag.
- `gable=restrained-rake` or `gable=deep-rake` works with either
  `ebony-red-ijuk` or `weathered-wood-ijuk`.

```sh
blockn make toba-batak-ruma --seed 47 --param gable=deep-rake \
  --variant weathered-wood-ijuk --out toba-batak-ruma.glb
```

### Musandam bayt al-qufl (`musandam-bayt-al-qufl`)

A low stone store inspired by Musandam's Houses of the Lock. A small lintelled
hatch opens onto steps descending into the chamber. Thick walls alternate the
corner bond; short-span timber joists carry plank decking and an earthen cap.
The GLB isolates the building; the surrounding ground is not included. Place
terrain at the `exterior_grade` height recorded in the architecture document.

- Envelope: 3.2–4.6 m wide, 2.3–3.1 m tall, and 4–9 m long.
- Length adds joists and wall stones without enlarging the hatch.
- `cellar=shallow-cellar` or `cellar=deep-cellar` pairs with either
  `pale-limestone` or `iron-stained-limestone`. The seed changes masonry joints
  and stone tones.

```sh
blockn make musandam-bayt-al-qufl --seed 53 --param cellar=deep-cellar \
  --variant iron-stained-limestone --out qufl.glb
```

### Sardinian single-tower nuraghe (`sardinian-single-tower-nuraghe`)

Inspired by Bronze Age Sardinia's simple circular nuraghi. A low lintelled
passage cuts through the battered stone drum into a circular tholos. Above the
springing line, each masonry course steps inward until concentric cap masonry
closes the chamber. Both `low-tholos` and `high-tholos` profiles work with
`grey-basalt` and `honey-limestone`. This model omits upper chambers and stairs.

Set equal width and depth from 8–12 m and height from 6–10 m. Larger diameters
add radial stones; the inner doorway stays 0.98 m wide. Seeds vary block lengths
and stone tones. The GLB does not include surrounding terrain.

```sh
blockn make sardinian-single-tower-nuraghe --seed 61 --param chamber=high-tholos \
  --variant honey-limestone --out nuraghe.glb
```

### Red River frame house (`red-river-frame-house`)

Inspired by the Red River settlement's *pièce-sur-pièce* construction: short
horizontal timbers with reduced ends slide into grooves in the upright posts.
The long-wall bays sit on stone pads and carry tied rafters beneath staggered
wood shingles. The main door moves between the middle bay and an end bay;
window and door widths stay fixed as the plan grows.

- Envelope: 5–8 m wide, 4.6–6.4 m tall, and 7–17 m long.
- Length adds frames; the seed varies bay spacing, roof pitch, and timber tones.
- Choose `entry=center-entry` or `entry=end-entry` independently of
  `honey-timber` and `silver-timber`. The model omits interior partitions.

```sh
blockn make red-river-frame-house --seed 57 --param entry=center-entry \
  --variant honey-timber --out red-river.glb
```

### Djerban houch wing (`djerban-houch-wing`)

A wing inspired by the whitewashed masonry of Djerba's *houch* courtyard houses.
Each enclosed room has its own cupola: corner courses reduce the rectangular
springing footprint toward a rounded vault, followed by a crown that closes the
roof. Thick shared walls have aligned, fixed-width lintelled passages. The
model is one wing, not the full courtyard compound; it omits the courtyard,
service buildings, and furnishings.

- Envelope: 3.8–5.2 m wide, 3.8–5.1 m tall, and 7.6–16 m long.
- Longer wings add rooms rather than stretching a single vault. Seeds vary
  the target cell proportions, cupola rise, and masonry tones.
- Choose `cupola=shallow-cupola` or `cupola=tall-cupola` independently of
  `chalk-and-indigo` and `ivory-and-olive`.

```sh
blockn make djerban-houch-wing --seed 43 --param cupola=tall-cupola \
  --variant ivory-and-olive --out djerba.glb
```

### Upper Lusatian Umgebinde house (`lusatian-umgebinde-house`)

Inspired by the Upper Lusatian *Umgebindehaus*: an inset ground-floor log
room stops short of the carrying plates. A separate line of braced posts on
stone feet supports the half-timbered upper storey and gabled roof. The model
represents the log-room range, not a full farmhouse with service rooms.

- Envelope: 5.6–8 m wide, 6.3–8.8 m tall, and 7.5–15 m long.
- Length adds braced bays while the gable entrance stays 0.98 m wide.
  Seeds vary target bay spacing and log tones.
- `bracing=mirrored-braces` or `bracing=parallel-braces` pairs independently
  with `oak-and-red-tile` or `blackwood-and-slate`.

```sh
blockn make lusatian-umgebinde-house --seed 41 --param bracing=parallel-braces \
  --variant blackwood-and-slate --out lusatian.glb
```

### Canarian timber balcony house (`canarian-balcony-house`)

Inspired by the roofed timber balconies of traditional Canarian street houses.
A continuous gallery projects from the lime-plastered upper storey, with timber
joists built into the façade and canopy posts at each bay boundary. Basalt
surrounds frame the street openings; a separate tiled lean-to shelters the
balcony below the main gable roof. The model omits the rear courtyard,
partitions and internal stairs.

- Envelope: 6–13 m wide, 6.4–8.5 m tall, and 5.5–9 m deep.
- Width adds gallery bays and upper doors rather than widening the 0.92 m
  door openings. Seeds vary target bay spacing and gallery projection.
- `parapet=turned-balusters` or `parapet=boarded-apron` pairs independently
  with `tea-pine-and-lime` or `green-paint-and-ochre`.

```sh
blockn make canarian-balcony-house --seed 51 --param parapet=boarded-apron \
  --variant green-paint-and-ochre --out canarian.glb
```

### Zaanse timber house (`zaanse-timber-house`)

A street-facing timber house inspired by the painted houses of the Dutch Zaan
region. A low brick base carries paired timber posts and cross-ties. Horizontal
weatherboards wrap the wall frame, with vertical boards cut to the street gable
and white trim around the sash windows and roof verge. The model depicts the
exterior shell rather than an interior plan.

- Envelope: 5.4–8 m wide, 5.8–7.6 m tall, and 7–13 m deep.
- Depth adds timber frames. Seeds vary target frame spacing; the street door
  remains 0.94 m wide and the two sash windows remain 0.89 m wide.
- `verge=plain-verge` or `verge=scalloped-verge` pairs independently with
  `zaans-green-and-red-tile` or `tar-black-and-blue-tile`.

```sh
blockn make zaanse-timber-house --seed 51 --param verge=scalloped-verge \
  --variant zaans-green-and-red-tile --out zaanse.glb
```

### Southern Nias timber house (`south-nias-omo-hada`)

A South Nias–inspired raised house with a tall street-facing gable, a screened
front opening, and opposed diagonal timbers beneath the floor. Stone pads
carry the timber posts. Purlins carry staggered thatch panels over the swept
roof profile. The model shows the shell and frame, not a furnished interior.

- Envelope: 5–8 m wide, 7–10 m tall, and 7–13 m deep.
- Longer plans add braced frames; seeds change target frame spacing. The
  side entrance retains its 0.90 m opening.
- `entry=left-entry` or `entry=right-entry` works with either
  `umber-timber-and-gold-thatch` or `silver-timber-and-aged-thatch`.

```sh
blockn make south-nias-omo-hada --seed 51 --param entry=right-entry \
  --variant silver-timber-and-aged-thatch --out nias.glb
```

## Pied-de-mulet pigeonnier (`pied-de-mulet-pigeonnier`)

Inspired by the *pied-de-mulet* dovecotes of southwestern France, this tower has two shed roofs that rise in the same direction. The step between them exposes a sheltered flight wall. Each small flight hole has a stone lintel and a ledge below it. The model also builds coursed perimeter walls, a projecting belt course, and a human-scale service door.

Width adds flight holes, while depth adds roof tile courses; neither stretches the service door. At low heights and long depths the generator reduces the pitch to keep the lower eave above the masonry belt. The seed varies pitch and the position of the roof step. The `flight` setting selects `single-flight-row` or `double-flight-row`, independent of the two finishes. This is an exterior shell, not a reconstruction of the nesting interior.

```sh
blockn make pied-de-mulet-pigeonnier --seed 52 --param flight=double-flight-row \
  --variant rose-sandstone-and-russet-tile --bundle builds/architect-stage/pied-de-mulet-pigeonnier-rose
```

### Asturian beam-press lagar (`asturian-beam-press-lagar`)

An open-front cider shed inspired by the Asturian *llagar de viga*. Masonry
ends and a braced timber front support a tiled gable roof. Inside, the long
lever runs from a paired timber pivot over a slatted pressing basket to a screw
with a suspended stone weight. This is a static architectural interpretation,
not a working press or a survey of a particular historic building.

- Envelope: 8–16 m along the ridge, 4.6–7 m tall, and 5.5–8.5 m deep.
- Wider buildings add timber bays without stretching the press. The seed
  varies target bay spacing and roof pitch, with pitch capped to preserve eave height.
- `press=screw-left` or `press=screw-right` mirrors the press independently
  of the `honey-stone-and-red-clay` and `grey-stone-and-aged-clay` finishes.

```sh
blockn make asturian-beam-press-lagar --seed 53 --param press=screw-right \
  --variant grey-stone-and-aged-clay --bundle builds/architect-stage/asturian-beam-press-lagar-grey
```

### Persian domed yakhchal (`persian-domed-yakhchal`)

Inspired by Iranian ice repositories, this model builds an earthen dome from
staggered radial masonry courses, with projecting bands, a stone loading
lintel, and a stair down to the chamber. A separate buttressed shade wall
represents the wall used to shade the ice-making area. The freezing basin
and surrounding terrain are not included; place grade at **1.08 m** above the
model base. This is an architectural interpretation, not a thermal model.

- Envelope: 10–20 m wide, 7–12 m tall, 10–16 m deep. Width adds shade-wall
  bays; plan and height govern the dome radius and number of courses. The
  seed varies the drum radius without stretching the loading aperture.
- `dome-profile=rounded-dome` or `dome-profile=pointed-dome` works with
  either `straw-adobe-and-buff-stone` or `rose-adobe-and-dark-stone`.

```sh
blockn make persian-domed-yakhchal --seed 54 --param dome-profile=pointed-dome \
  --variant rose-adobe-and-dark-stone --bundle builds/architect-stage/persian-domed-yakhchal-rose
```

### Newfoundland outport fishing stage (`newfoundland-fishing-stage`)

Inspired by the timber work stages of Newfoundland's outports, this model
puts a board-and-batten shed behind a waterside landing. Braced timber bents
carry the plank deck, and cedar shingles cover the gable roof. The shed opens
onto the apron through a 1.38 m loading doorway. The model omits the
shoreline, boats and equipment; the deck surface is 1.72 m above the base.

- Envelope: 4.6–7 m wide, 5.4–7.2 m tall, 8–15 m deep. Extra depth adds
  shed bays without stretching the doorway or the 2.45 m apron. The seed
  varies bent spacing and roof pitch within the available height.
- `landing=straight-wharf` keeps the apron continuous. `landing=notched-landing`
  cuts a 1.56 m berth between two pile-supported fingers. Either works with
  `ochre-red-and-pine` or `silver-board-and-charcoal`.

```sh
blockn make newfoundland-fishing-stage --seed 55 --param landing=notched-landing \
  --variant silver-board-and-charcoal --bundle builds/architect-stage/newfoundland-fishing-stage-notched
```

### Orkney chambered cairn (`orkney-chambered-cairn`)

A Maeshowe-type study, shown without the earth mound so the masonry is visible.
A low flagstone passage leads to a rectangular chamber with recessed side cells.
Successive roof courses step inward to a single closing slab. This is a visual
model of the building type, not a reconstruction of Maeshowe.

- Envelope: 6–9 m wide, 4.4–6.2 m tall, 9–15 m deep. Extra depth adds
  passage spans without widening the 0.85 m entry. Height sets the number of
  corbel courses; the seed varies chamber depth and flagstone spacing.
- `cells=paired-cells` provides opposing side cells. `cells=three-cells`
  adds a rear recess. Either layout works with `grey-flagstone` or `russet-flagstone`.

```sh
blockn make orkney-chambered-cairn --seed 56 --param cells=three-cells \
  --variant russet-flagstone --format glb --bundle builds/architect-stage/orkney-chambered-cairn-russet
```

### Victorian curvilinear palm house (`victorian-curvilinear-palm-house`)

Inspired by nineteenth-century iron-and-glass conservatories such as the Palm
House at Kew, rather than a measured reproduction. Cast-iron posts spring from
low brick plinths. Repeated wrought-iron ribs follow a half-ellipse; intermediate
glazing bars split each roof bay into two short runs of separate glass lights.
The glazed ends expose the same curved section above a fixed 1.5 × 2.25 m entry.

- **Envelope:** 6–14 m wide, 5–10 m high, 7–28 m deep. Length adds full iron bays;
  width adds roof subdivisions. Neither operation scales the entry.
- **Barrel:** `high-barrel` or `low-barrel` sets the rise independently of finish.
  The seed varies the rise and bay spacing within bounds; low envelopes retain
  enough wall height for the doorway before allocating the remaining rise.
- **Finishes:** `garden-green-and-red-brick` or `ivory-and-buff-brick`.
- **Checks:** The entrance must remain open, and every rib segment and roof
  light must occupy one unique grid address. This is a visual model, not a
  structural or glazing specification.

### Yagura silk farmhouse (`yagura-silk-farmhouse`)

Inspired by Japanese sericulture farmhouses with a raised ridge monitor, such
as the farmhouses of the former Takayama-sha silk school. This is a generative
interpretation, not a measured reconstruction. The raised cap shelters two
banks of outward-falling louvers. Stone pads, timber cross-frames, roof
battens, staggered clay tiles, and screened side lights are separate members.

- **Envelope:** 6–12 m wide, 5–9 m high, 7–20 m deep. Depth adds frame and
  ventilation bays; width adds tile courses. The entry stays 1.36 × 2.10 m.
- **Monitor:** `--param monitor=low-monitor` gives three louver rows per side
  per bay; `tall-monitor` gives five. Seeds vary bay spacing and main roof pitch.
- **Finishes:** `cedar-and-charcoal` and `black-timber-and-silver` work with
  either monitor. The shell omits interior rearing racks and furnishings.

```sh
blockn make yagura-silk-farmhouse --seed 44 --param monitor=tall-monitor \
  --variant cedar-and-charcoal --format glb --bundle builds/architect-stage/yagura-silk-farmhouse
```

### Balinese candi bentar — `balinese-candi-bentar`

A stylized Balinese split gateway: separate mirrored masonry wings frame an axial
passage open to the sky. Terraces recede away from the outer and front/back
faces while the two inner faces hold a fixed 1.8 m clear passage. The generator
models the plinth, pedestal, cornice and crown as bonded units; it does not
reconstruct a named monument or its carved reliefs. Place on level ground; no
court, perimeter walls, approach steps or paving are included.

Width 5–10 m, height 4–9 m, depth 1.6–3.6 m. You can combine either `silhouette`
(`five-terrace` or `seven-terrace`) with either finish
(`red-brick-and-volcanic-stone` or `grey-volcanic-stone`). Increasing width adds
masonry units without opening the passage further; seeds vary the height at
which the terraces begin and the mirrored masonry tones.

```sh
blockn make balinese-candi-bentar --seed 44 --param silhouette=seven-terrace \
  --variant grey-volcanic-stone --bundle builds/architect-stage/balinese-candi-bentar-grey
```

### Shaker gambrel meetinghouse (`shaker-gambrel-meetinghouse`)

Inspired by the unsteepled Shaker meetinghouse at Mount Lebanon, New York,
with paired entrances on its long elevation. The generator uses granite
plinth blocks and steps, individual timber siding courses, regular glazed
sash openings, and staggered cedar shingles over a two-pitch frame. The
interior is unfurnished; this is a study of the building type, not a survey.

- **Envelope:** 9–20 m wide, 6.7–11 m high, 6–12 m deep. Width adds sash
  bays rather than enlarging the paired 1.12 × 2.20 m entrances. Entry steps
  project 0.35 m beyond the nominal depth.
- **Roof:** `roof=low-shoulder` and `roof=high-shoulder` change the height of
  the pitch break; the seed varies its setback and the siding tones.
- **Finishes:** `white-and-grey` and `cream-and-ochre` can each use either roof.

```sh
blockn make shaker-gambrel-meetinghouse --seed 44 --param roof=high-shoulder \
  --variant white-and-grey --format glb --bundle builds/architect-stage/shaker-gambrel-meetinghouse
```

### Reykjavík corrugated house (`reykjavik-corrugated-house`)

Inspired by Reykjavík’s painted corrugated-iron timber houses. The architect
sets two rows of sash windows over a basalt plinth and frames a central front
entry. The wall sheets have modeled 120 mm corrugations clipped at the sashes
and gable rakes. The roof uses lapped sheet courses and separate folded ridge
covers, supported by timber rafters. The model is an unfurnished shell.

- **Envelope:** 6.5–16 m wide, 6.8–10 m high, and 5.5–10 m deep. The entry
  steps add 0.37 m to the overall depth. Width adds paired window bays without
  resizing the central 1.05 × 2.16 m opening.
- **Roof and finish:** `roof=low-gable` or `roof=steep-gable`, independently of
  `oxide-red-and-cream` or `sea-green-and-charcoal`. The seed varies the pitch
  and the individual wall sheet tones.

```sh
blockn make reykjavik-corrugated-house --seed 44 --param roof=steep-gable \
  --variant oxide-red-and-cream --format glb --bundle builds/architect-stage/reykjavik-corrugated-house
```

### Eiderstedt Haubarg (`eiderstedt-haubarg`)

Inspired by the historical farmhouses of the Eiderstedt peninsula, where a
four-post oak hay bay rises behind a low brick perimeter. The generator builds
stone post pads, braced ties and purlins, and four steep roof planes from
individual rafters and reed courses. The model is an unfurnished shell, not a
survey of a particular farm; it omits stalls, dwelling partitions and stored hay.

- **Envelope:** 10–16 m wide, 9–14 m high, and 13–20 m deep. Larger footprints
  add brickwork, window bays and roof members while retaining four core posts
  and a 2.8 × 2.75 m wagon opening.
- **Plan and finish:** `entry=south-wagon-entry` or `entry=north-wagon-entry`
  works with `red-brick-and-golden-reed` or `brown-brick-and-silver-reed`.
  Seeds vary the wall-plate height, ridge length and brick tones.

```sh
blockn make eiderstedt-haubarg --seed 44 --param entry=south-wagon-entry \
  --variant red-brick-and-golden-reed --format glb --bundle builds/architect-stage/eiderstedt-haubarg
```

### Telemark Gallery Loft (`telemark-gallery-loft`)

Inspired by Norwegian two-storey log lofts: a raised lower room, an overhanging
upper log room, and an external timber stair to the sheltered gallery. The shell
uses alternating projecting log ends, individual stone piers, joists and treads,
and a gable roof built from rafters and courses of slate or split shingles.

- **Envelope:** 8–13 m wide, 6–9 m high, and 5–8 m deep. Wider lofts add joist
  bays and roof members; the doors stay 1.02 m wide.
- **Plan and finish:** `stair=left-stair` or `stair=right-stair` works with
  `tarred-pine-and-slate` or `silver-pine-and-split-shingle`. Seeds vary the
  upper floor level and log tones. This is a historic-inspired shell, not an
  engineered construction plan.

```sh
blockn make telemark-gallery-loft --seed 44 --param stair=left-stair \
  --variant tarred-pine-and-slate --format glb --bundle builds/architect-stage/telemark-gallery-loft
```

### Costa Nova Striped Palheiro (`costa-nova-striped-palheiro`)

Inspired by the painted timber houses of Costa Nova, Portugal. A raised floor
sits on timber piles and cross-bearers; glazed side bays repeat under a tiled
ridge roof. Painted boards are cut around openings and trimmed to the gable rake.

- **Envelope:** 5–9 m wide, 4.8–7 m high, and 6–14 m deep. Deeper houses add
  pile and window bays without enlarging the 1.04 m front entry. Seeds vary the
  bay spacing target and roof pitch.
- **Cladding and finish:** `stripes=vertical-stripes` or `stripes=horizontal-stripes`
  works with `carmine-and-lime` or `atlantic-blue-and-lime`.

```sh
blockn make costa-nova-striped-palheiro --seed 41 --param stripes=vertical-stripes \
  --variant carmine-and-lime --format glb --bundle builds/architect-stage/costa-nova-striped-palheiro
```

### Filipino Bahay na Bato (`filipino-bahay-na-bato`)

Inspired by Philippine bahay na bato houses: a coursed masonry ground storey
supports a projecting timber upper floor with capiz-shell window grids and
low ventanillas beneath the windows. A four-plane clay-tile hip roof caps the
shell. This is an exterior architectural model, not a surveyed reconstruction.

- **Envelope:** 7–13 m wide, 7–10 m high, and 8–16 m deep. Larger facades add
  window bays while the masonry entrance stays 1.48 × 2.20 m. Seeds vary the
  target width of upper bays and the roof rise.
- **Vents and finish:** `vents=ventanillas-open` or `vents=ventanillas-closed`
  works with either `lime-and-red-clay` or `ochre-and-dark-clay`.

```sh
blockn make filipino-bahay-na-bato --seed 41 --param vents=ventanillas-open \
  --variant lime-and-red-clay --format glb --bundle builds/architect-stage/filipino-bahay-na-bato
```

### New England Connected Farmstead (`new-england-connected-farmstead`)

Inspired by the New England “big house, little house, back house, barn” plan.
Four attached ranges step down from the main dwelling to the service wing,
then rise to the taller barn. Sash bays, clapboards, granite plinths, vertical
barn siding and separately framed gable roofs distinguish the wings. Three
1.02 × 2.13 m openings connect them without an outdoor crossing. This is an
architectural shell, not a furnished interior or a measured reconstruction.

- **Envelope:** 8–15 m wide, 7.5–12 m high, and 21–43 m deep. Longer buildings
  add sash bays and rafters. Seeds vary roof pitch and the target bay spacing.
- **Plans and finishes:** `range_plan=centered-range` or `flush-dooryard`,
  independently of `white-and-oxblood` or `cream-and-weathered-pine`.

```sh
blockn make new-england-connected-farmstead --seed 41 --param range_plan=centered-range \
  --variant white-and-oxblood --format glb --bundle builds/architect-stage/new-england-connected-farmstead
```

### Quonset corrugated hut · `quonset-corrugated-hut`

A Quonset-inspired utility building: rolled corrugated panels form a continuous
arch springing from low concrete curbs, with no posts in the interior. The end
walls fit the inner curve of the roof. `access` selects `single-access` or
`drive-through`; both work with `galvanized-silver` or `oxide-red`.

Width spans 6–14 m, height 3.6–7 m, and depth 6–27 m. Longer huts add corrugation
bays; wider huts add arch subdivisions. The seed varies the nominal bay pitch,
while each open end keeps a 2.4 × 2.35 m clear portal. This is a visual model,
not an engineered shell or a specification for sheet gauges and connections.

### Boyko tripartite church · `boyko-tripartite-church`

Inspired by the wooden churches of the Carpathian Boyko tradition. A west
vestibule, taller central nave, and east sanctuary sit in one axial line.
Each carries its own shingled tent roof; a recessed log collar separates
successive four-sided slopes. The three 1.18 × 2.15 m portals are generated
as openings in the log courses, not painted onto a wall. This is an
architectural interpretation, not a reconstruction of a particular church.

- **Envelope:** 6–11 m wide, 8–15 m high, 12–23 m deep. Deeper churches add
  window bays and roofing members. The seed varies the nave length and bay pitch.
- **Tents:** `tents=three-nave-tiers` or `four-nave-tiers`; the end chambers
  retain two tiers. Either works with `silver-fir-and-slate-grey` or
  `tarred-fir-and-umber`. Both finishes use wood shingles.

```sh
blockn make boyko-tripartite-church --seed 41 --param tents=three-nave-tiers \
  --variant silver-fir-and-slate-grey --format glb \
  --bundle builds/architect-stage/boyko-tripartite-church
```

### Ancares rye-thatch palloza · `ancares-rye-thatch-palloza`

Inspired by the round-ended farmhouses of the Ancares mountains. Coursed
stone walls follow two parallel runs and two semicircular ends. The long
thatch slopes meet at a ridge and wrap around the ends in faceted hips.
The timber lintel bears on both sides of a 1.10 × 1.78 m clear side entry.
This is an architectural interpretation of the shell, not a reconstruction
of the domestic and livestock interior.

- **Envelope:** 6–10 m wide, 4.6–7.5 m high, 13–22 m deep; height must
  be at least 0.75 times width to keep the thatch pitched. Larger buildings
  add masonry and roofing pieces rather than scaling the entry or stones.
- **Eaves:** `low-eaves` or `raised-eaves`; the seed adjusts wall height
  and stone pitch. Either profile works with `golden-rye-and-grey-stone`
  or `weathered-rye-and-umber-stone`.

```sh
blockn make ancares-rye-thatch-palloza --seed 41 --param eaves=low-eaves \
  --variant golden-rye-and-grey-stone --format glb \
  --bundle builds/architect-stage/ancares-rye-thatch-palloza
```

## Bressan Saracen-chimney farmhouse

`bressan-saracen-chimney-farmhouse` models a Bresse farmhouse with oak framing,
brick infill, and a tiled roof interrupted by a masonry chimney. A hollow flue
runs from an open hearth to a four-pier smoke lantern. The lantern can have a
pyramidal or stepped crown (`crown=pyramidal|stepped`), independently of the
`red-brick-and-oak` or `buff-brick-and-dark-oak` finish.

The default envelope is 8 × 7.3 × 14 m (width × height × depth). The supported
ranges are 7–11 m wide, 6.2–9 m high, and 10–22 m deep. Longer plans add timber
bays while retaining a 1.16 × 2.10 m side entry; roof spans add rafters and tile
pieces rather than stretching them. The seed varies the eave height and the
hearth position along the ridge.

```sh
blockn make bressan-saracen-chimney-farmhouse --seed 41 --param crown=pyramidal --variant red-brick-and-oak --format glb --bundle builds/architect-stage/bressan-saracen-chimney-farmhouse
```

### New Mexican adobe mission · `new-mexican-adobe-mission`

A regional interpretation, not a reconstruction of a specific church. A long,
flat-roofed adobe nave sits behind a raised bell wall. Round brick arches frame
hollow bronze bells. Battered side buttresses flank recessed nave lights; timber
vigas carry boarding and an earthen roof layer and project past the side walls.

- **Envelope:** 6–10 m wide, 6.8–9.5 m high, and 11–22 m deep. Length adds
  buttressed bays and vigas without enlarging the 1.36 × 2.22 m entry.
- **Crest:** `single-bell` or `twin-bell`, independent of
  `ochre-adobe-and-pine` or `limewash-and-dark-pine`. The seed varies the roof
  datum and the span of the bell arches.

```sh
blockn make new-mexican-adobe-mission --seed 41 --param crest=twin-bell \
  --variant limewash-and-dark-pine --format glb \
  --bundle builds/architect-stage/new-mexican-adobe-mission-lime
```

### Roman elliptical amphitheatre · `roman-elliptical-amphitheatre`

Inspired by provincial Roman arenas. A continuous belt of round arches wraps
an elliptical arena and stepped cavea. The two wider arches at the ends of the
long axis lead through gaps in the seats. Eight radial stairs connect the arena
floor to the upper rows; limestone benches rest on separate concrete lifts.
The model represents a ground-supported cavea, not a reconstruction of a
particular monument or its circulation vaults.

- **Envelope:** 24–38 m wide, 6.6–9 m high, 32–50 m deep; depth is 1.15–1.45
  times width. Larger spans add arcade bays and seat rows. The seed varies the
  arena-to-seating proportion.
- **Upper register:** `solid-attic` or `upper-arcade`, independent of
  `travertine-and-limestone` or `red-brick-and-limestone`.

```sh
blockn make roman-elliptical-amphitheatre --seed 41 --param register=upper-arcade \
  --variant red-brick-and-limestone --format glb \
  --bundle builds/architect-stage/roman-elliptical-amphitheatre-brick
```

### Hebridean radial wheelhouse · `hebridean-radial-wheelhouse`

Inspired by Iron Age wheelhouses of the Outer Hebrides: a low stone enclosure,
a lintelled entry, and radial masonry piers dividing the interior into bays
around an open centre. The `aisled` plan stops the piers short of the wall;
`wall-linked` joins them to it. Oak rafters and lapped thatch rise to a small
smoke opening. The above-ground roof is an interpretation, not a reconstruction
of a known roof from an excavated site.

- **Envelope:** 8–13 m wide and deep, 4–6.3 m high. Larger plans add spokes and
  bundles while retaining a 0.94 × 1.72 m entry. The seed varies the eave datum.
- **Finishes:** `grey-stone-and-golden-thatch` and
  `russet-stone-and-weathered-thatch` work with either pier plan.

```sh
blockn make hebridean-radial-wheelhouse --seed 41 --param plan=wall-linked \
  --variant russet-stone-and-weathered-thatch --format glb \
  --bundle builds/architect-stage/hebridean-radial-wheelhouse-russet
```

### Victorian octagonal bandstand · `victorian-octagonal-bandstand`

Inspired by Victorian public-park bandstands: eight braced iron columns carry
an open-sided, flared copper canopy above a raised timber platform. Stone
piers carry the floor frame. The stair openings break the iron balustrade on
one face or on two opposite faces, leaving the playing floor open.

- **Envelope:** 6–12 m wide and deep, 5–9 m high, with depth 0.85–1.18 times
  width. Larger platforms add boards, balusters, and copper pans while the
  1.36 m stair width stays fixed. The seed varies the column datum and copper
  pan colours.
- **Access and finish:** `single-stair` or `opposed-stairs`, independent of
  `park-green-and-verdigris` or `cream-and-brown-copper`.

```sh
blockn make victorian-octagonal-bandstand --seed 41 --param access=opposed-stairs \
  --variant cream-and-brown-copper --format glb \
  --bundle builds/architect-stage/victorian-octagonal-bandstand-copper
```

### Māori raised pātaka · `maori-raised-pataka`

This interpretation of a Māori raised storehouse puts a small boarded door
behind a deep porch, with a notched approach, paired timber supports, and
bargeboards beneath a steep thatched gable. The geometric relief on the
bargeboards is original to the generator, not a reproduction of customary carving.

- **Envelope:** 3–6 m wide, 4–7 m high, and 4–8 m deep. Greater depth adds
  post pairs, rafters, and bundles without enlarging the 0.82 × 1.22 m door.
- **Porch and finish:** `open-porch` or `side-screened-porch` works with either
  `kokowai-and-golden-reed` or `weathered-timber-and-grey-reed`. The seed
  varies the platform datum, roof pitch, and bundle colours.

```sh
blockn make maori-raised-pataka --seed 41 --param porch=side-screened-porch \
  --variant weathered-timber-and-grey-reed --format glb \
  --bundle builds/architect-stage/maori-raised-pataka-weathered
```

### Suffolk crinkle-crankle wall · `suffolk-crinkle-crankle-wall`

Inspired by Suffolk's serpentine garden walls, this architect lays a single
stretcher-width skin in alternating courses. Two wavy runs terminate at square
brick piers on either side of a clear 1.50 m gateway. The waves give the thin
wall lateral depth without a continuous second skin; the model is not a
structural design.

- **Envelope:** 12–40 m across, 1.8–3 m high, with a 1–2 m front-to-back wave
  envelope. Longer walls add waves and stretchers, not wider openings. The seed
  varies each run's wave proportions and the brick tones.
- **Coping and finish:** `stone-saddleback` or `brick-on-edge`, independently of
  `suffolk-red` or `weathered-buff`.

```sh
blockn make suffolk-crinkle-crankle-wall --width 16 --seed 41 \
  --param coping=brick-on-edge --variant weathered-buff --format glb \
  --bundle builds/architect-stage/suffolk-crinkle-crankle-wall-buff
```

### Inuit spiral snow house · `inuit-spiral-snow-house`

Inspired by Inuit snow-house construction, this architect cuts individual
wedge-shaped blocks from a rising spiral, beginning with a tapered starter on
level ground. The shell curves inwards around a hollow chamber and closes with
one crown key. A short, low passage has paired snow-block jambs and an arch
built from separate voussoirs. This is an architectural model, not a guide to
constructing a snow shelter.

- **Envelope:** 3.8–8 m wide, 2–4.5 m high and 5–10 m deep, subject to dome
  proportions. Larger envelopes add blocks and turns rather than stretching
  the 0.76 m crawl entrance. Seeds vary the shoulder and target block sizes.
- **Spiral and finish:** `clockwise` or `counterclockwise` viewed from above,
  with either `wind-packed-white` or `blue-shadow-snow`.

```sh
blockn make inuit-spiral-snow-house --seed 41 --param spiral=counterclockwise \
  --variant blue-shadow-snow --format glb \
  --bundle builds/architect-stage/inuit-spiral-snow-house-blue
```

### Natural-draft cooling tower · `hyperbolic-natural-draft-cooling-tower`

Inspired by industrial reinforced-concrete cooling towers, this architect
casts a double-curved annular shell: it narrows to a throat before flaring out
again to an open rim. A stiffening ring carries the shell on raked columns,
leaving the intake open between the supports. This is an architectural model,
not a structural or thermal design.

- **Envelope:** 24–64 m across and 32–90 m tall, with height 1.1–1.65 times
  the width and a nearly circular plan. Larger towers add support bays and
  pours; vertical shell lifts are at most 2.4 m high. Seeds vary the throat
  elevation, waist radius, and concrete tones.
- **Supports and finish:** `paired-v-rakers` or `single-rakers`, independently
  of `pale-cast-concrete` or `weathered-grey-concrete`.

```sh
blockn make hyperbolic-natural-draft-cooling-tower --seed 41 \
  --param support=paired-v-rakers --variant pale-cast-concrete --format glb \
  --bundle builds/architect-stage/hyperbolic-natural-draft-cooling-tower
```

### Georgian crescent terrace · `georgian-crescent-terrace`

Inspired by Bath's Georgian crescents, this architect puts individual row
houses behind a shared concave limestone elevation. Each house has three bays
and its own entrance and chimney; radial masonry party walls divide the lots.
The convex rear uses brick instead of imposing the formal stone elevation on
both sides. Separate slate courses and rafters follow the curved roof ridge.

- **Envelope:** 32–72 m wide, 10–16 m high, and 13–24 m deep, with depth
  29–45% of width. The depth sets the sweep while the radial building section
  stays 7.2 m deep. Larger envelopes add houses or storeys rather than
  stretching the three-bay pattern. Entry openings are 1.10 m along the inner
  edge of the reveal and 2.05 m high above the plinth.
- **Order and finish:** `giant-pilasters` or `banded-ashlar`, independently of
  `honey-limestone` or `pale-limestone`. The seed varies the roof rise.

```sh
blockn make georgian-crescent-terrace --seed 41 --param order=giant-pilasters \
  --variant honey-limestone --format glb \
  --bundle builds/architect-stage/georgian-crescent-terrace
```

### Staffordshire bottle oven · `staffordshire-bottle-oven`

Inspired by the pottery bottle ovens of Stoke-on-Trent, this architect builds
an outer brick **hovel** around a hollow interior. Running-bond courses turn
from the broad shoulder into a straight neck and terminate in an open rim.
The inner firing kiln and its flues are not modelled.

- **Envelope:** 5–10 m across and 8–17 m tall, with height 1.35–1.95 times
  width and a nearly circular plan. Larger ovens add bricks and courses;
  the stone-headed access opening keeps a 1.14 × 1.98 m clear inner reveal.
- **Profile and finish:** `round-shoulder` or `drawn-shoulder`, independently
  of `red-stock-brick` or `smoke-darkened-brick`. Seeds adjust the shoulder
  and throat radii without changing the entry.

```sh
blockn make staffordshire-bottle-oven --seed 41 --param profile=round-shoulder \
  --variant red-stock-brick --format glb \
  --bundle builds/architect-stage/staffordshire-bottle-oven
```

### Australian monitor woolshed · `australian-monitor-woolshed`

An interpretation of a rural Australian shearing shed: timber bents rise
from four rows of stumps, weatherboards enclose the raised deck, and two
lean-to roofs flank a continuous, two-sided ridge monitor. The end loading
entry stays 2.40 m wide and 2.45 m high. The interior is an unfurnished shed
shell, not a model of shearing machinery or stock pens.

- **Envelope:** 8–14 m wide, 5.5–8 m high, and 10–30 m long. Longer plans
  add bents and monitor bays; wider roofs add sheet runs. Seeds vary bent
  spacing and eave height.
- **Styles:** `glazed` or `louvred` monitors, independently of
  `silver-and-jarrah` or `oxide-and-grey` finishes. The catalog's iron and
  softwood materials are visual proxies for the sheet metal and timbers.

```sh
blockn make australian-monitor-woolshed --seed 41 --param monitor=glazed \
  --variant silver-and-jarrah --format glb \
  --bundle builds/architect-stage/australian-monitor-woolshed
```

### Bermudian stepped-roof cottage · `bermudian-stepped-roof-cottage`

A pastel masonry cottage with shuttered windows and a limewashed limestone
roof. The roof models the overlapping courses characteristic of Bermuda's
rainwater-catching roofs; it does not simulate gutters, runoff or a cistern.
Choose `hipped` ends, where each course recedes on four sides, or `gabled`
ends, where the stepped slopes meet masonry end walls.

- **Envelope:** 6–10 m wide, 4.8–7 m high, and 9–18 m deep. Wider roofs
  add courses, longer cottages add window bays, and the front doorway stays
  1.04 × 2.12 m. The seed varies plate height and preferred bay spacing.
- **Finishes:** `coral-and-teal` or `butter-and-green`, with either roof form.

```sh
blockn make bermudian-stepped-roof-cottage --seed 41 --param roof-ends=hipped \
  --variant coral-and-teal --format glb \
  --bundle builds/architect-stage/bermudian-stepped-roof-cottage
```

### Chiloé timber church · `chiloe-timber-church`

Inspired by the wooden churches of Chile's Chiloé archipelago: an axial
nave with a recessed entrance, a columned portico, a shingled gable roof,
and a square tower stage rising to an octagonal louvred belfry.

- **Envelope:** 8–13 m wide, 14–21 m high and 17–32 m deep. Longer naves
  add glazed bays and wider roofs add shingle courses. The doorway stays
  1.45 × 2.30 m; the seed varies the wall plate height and bay spacing.
- **Styles:** `faceted-spire` tapers in one run, while `bell-skirt-spire`
  breaks the taper at the base. Either works with `silver-and-indigo` or
  `ochre-and-oxblood`.

```sh
blockn make chiloe-timber-church --seed 41 --param spire-profile=faceted-spire \
  --variant silver-and-indigo --bundle builds/architect-stage/chiloe-timber-church
```

### Prairie wooden grain elevator · `prairie-wooden-grain-elevator`

Inspired by timber elevators built beside North American prairie rail lines.
The tall, boarded crib rises through sloped shoulders to a windowed machinery
cupola. A lower receiving shed runs across the front, perpendicular to the crib.
The roofs are assembled from rafters and individual metal sheets.

- **Envelope:** 8–13 m wide, 14–23 m high, and 11–19 m deep. Larger envelopes
  add boards, rafters and roof sheets. The seed varies the crib rise and shed span.
- **Receiving layouts:** `through-drive` opens both shed ends; `single-entry`
  closes the east end. Open portals stay 3.10 × 3.50 m.
- **Finishes:** `oxblood-and-galvanized` or `silvered-cedar-and-charcoal`,
  independent of the receiving layout.

```sh
blockn make prairie-wooden-grain-elevator --seed 41 --param receiving-drive=through-drive \
  --variant oxblood-and-galvanized --bundle builds/architect-stage/prairie-wooden-grain-elevator
```

### Rajasthani domed chhatri · `rajasthani-domed-chhatri`

Inspired by Rajasthan's open-sided stone cenotaph pavilions. Octagonal piers
support a projecting stone eave (chajja); stepped corbels transition from the
rectangular frame to a circular drum. Staggered courses of wedge stones form a
hollow dome beneath a carved finial.

- **Envelope:** 5–10 m wide, 6–11 m high, 5–10 m deep (depth/width 0.85–1.18).
  Larger pavilions add paving blocks and dome stones while preserving the
  1.48 m axial stair. The seed varies the eave datum and stone tones.
- **Dome profiles:** `lotus-bulb` swells above the drum; `rounded-cap` tapers
  continuously. Either can be built in `rose-sandstone` or `ivory-marble`.

```sh
blockn make rajasthani-domed-chhatri --seed 41 --param dome-profile=lotus-bulb \
  --variant rose-sandstone --bundle builds/architect-stage/rajasthani-domed-chhatri
```

### Ottoman domed hammam · `ottoman-domed-hammam`

An interpretation of a neighborhood Ottoman bath: two lower barrel-vaulted
rooms flank a square domed chamber. Staggered brick wedges make the hollow
vaults; staggered doorways screen direct sightlines between rooms. The dome
lets daylight in through actual gaps between its masonry pieces. This models
the architecture, not a working bathing or heating system.

- **Envelope:** 5–10 m wide, 5.5–10 m high and 12–25 m deep, with a
  depth-to-width ratio of 1.8–2.8. Larger spans add wedges and longer wings
  add brick bays; the entrances stay 1.20 m wide. Seeds vary the springing
  height, room balance, and dome brick tones.
- **Styles:** `four-skylights` or `eight-skylights`, independently of the
  `ashlar-and-red-brick` or `striped-stone-and-umber-brick` finish.

```sh
blockn make ottoman-domed-hammam --seed 41 --param dome-lights=eight-skylights \
  --variant striped-stone-and-umber-brick --bundle builds/architect-stage/ottoman-domed-hammam-striped
```

### Isfahan adobe pigeon tower · `isfahan-adobe-pigeon-tower`

An interpretation of the cylindrical dovecotes around Isfahan, built to
collect pigeon manure for fields. A battered, coursed adobe shell encloses an
open central shaft. Radial shelves and short dividing webs create inward-facing
nest cells, interrupted at the ground-level access. An open crown admits birds
between short masonry piers above the nesting tiers.

- **Envelope:** 5–8 m wide and deep, 6–11 m high (depth/width 0.94–1.06).
  Larger builds add brick courses, nest cells, and crown bays. The entrance
  remains 0.96 × 1.94 m above its stone threshold; the seed varies the upper
  wall batter.
- **Styles:** `single-flight-ring` or `double-flight-ring`, independently of
  `ochre-adobe` or `pale-clay`.

```sh
blockn make isfahan-adobe-pigeon-tower --seed 41 --param crown=double-flight-ring \
  --variant pale-clay --bundle builds/architect-stage/isfahan-adobe-pigeon-tower-pale
```

### Alpine avalanche road gallery · `alpine-avalanche-road-gallery`

An interpretation of Alpine snow sheds: a continuous uphill retaining wall
carries one edge of the concrete deck, while repeated downhill piers admit
light between low guard walls. The deck slopes toward the valley. Both ends
and the full carriageway stay open; the model depicts the gallery itself,
not the surrounding terrain or an engineered avalanche rating.

- **Envelope:** 8–13 m wide, 5.8–8 m high, 12–64 m long. Length adds structural
  bays; seed varies the bay pitch and deck fall. Vertical clearance remains
  at least 4.5 m above the footing datum.
- **Styles:** `upright-piers` or `raked-piers`, independently of
  `board-formed-grey` or `warm-aggregate`.

```sh
blockn make alpine-avalanche-road-gallery --seed 41 --param supports=raked-piers \
  --variant warm-aggregate --bundle builds/architect-stage/alpine-avalanche-road-gallery-warm
```

### Cycladic sail windmill · `cycladic-canvas-sail-windmill`

A Cycladic island mill interpretation: a lime-finished, coursed limestone drum
with a side door and a small rear vent, under a conical cap of staggered thatch
bundles on radial rafters. In front of the cap, a timber windshaft carries a
parked rotor with individual triangular cloth sails.

- **Envelope:** 8–12 m across the rotor, 9–14 m high, 5–7 m deep; height is at
  least 1.06 times rotor width to keep the downward spar off the ground. Deeper
  drums add stonework, rafters and thatch bundles; the opening stays
  1.04 × 2.04 m at the inside reveal. Seed varies the cap pitch and sail cut.
- **Styles:** `eight-sails` or `twelve-sails`, independently of
  `white-lime-and-indigo` or `warm-lime-and-ochre`.

```sh
blockn make cycladic-canvas-sail-windmill --seed 41 --param rotor=twelve-sails \
  --variant warm-lime-and-ochre --bundle builds/architect-stage/cycladic-canvas-sail-windmill-ochre
```

### Milanese glazed galleria · `milanese-glazed-galleria`

A straight passage inspired by nineteenth-century Milanese shopping arcades.
Coursed stone spandrels above the side openings carry the springing of an
elliptical iron barrel vault. Translucent glass panes sit over repeated ribs,
longitudinal purlins and intermediate glazing bars. The central walk is open
at both ends; this model covers the arcade, not the surrounding shop buildings.

- **Envelope:** 10–22 m wide, 10–19 m high and 16–68 m long. Longer passages add
  bays and wider vaults add panes. Side openings keep 3.36 m of clear height
  above the paving. The seed varies rib spacing and vault rise.
- **Styles:** `open-ribs` or `tied-ribs`, independently of `cream-and-verdigris`
  or `rose-and-charcoal`. The tied frame adds paired iron rods with a central
  coupler at each rib. These are architectural models, not engineered spans.

```sh
blockn make milanese-glazed-galleria --seed 41 --param frame=tied-ribs \
  --variant rose-and-charcoal --bundle builds/architect-stage/milanese-glazed-galleria-rose
```

### Mid-century A-frame cabin · `midcentury-aframe-cabin`

A timber vacation cabin with repeated rafter pairs seated at floor level,
longitudinal battens, and a copper roof assembled from individual pans with
raised seams. The front gable is a network of mullions, transoms and clipped
panes rather than a single triangular window. The rear is boarded.

- **Envelope:** 6–11 m wide, 5.5–10 m high, and 6–20 m deep, with height
  0.77–1.15 times width. Larger cabins add framing pairs and roof pans;
  the framed entry remains approximately 0.96 × 2.07 m. The seed varies the
  target frame spacing and the glazing course height.
- **Styles:** `panoramic` glazing or a `central-lantern` between boarded wings,
  independent of `cedar-and-verdigris` or `silverwood-and-brown-copper`.

```sh
blockn make midcentury-aframe-cabin --seed 41 --param gable=central-lantern \
  --variant silverwood-and-brown-copper --bundle builds/architect-stage/midcentury-aframe-cabin-copper
```

### Fagus-inspired glazed factory · `fagus-glazed-factory`

An early modern industrial building inspired by the Fagus Works in Alfeld,
Germany. Inset concrete columns and floor framing leave the exterior corners
free for glass on both elevations. Brick piers separate the glazed bays, and
slim iron mullions and transoms divide each bay into individual panes.

- **Envelope:** 9–24 m wide, 7.5–19 m high, 12–42 m deep. The seed varies
  the target framing pitch. Greater spans add bays; greater heights add
  storeys. The double-leaf entry stays 1.64 × 2.36 m.
- **Styles:** `tall-lights` (two rows per bay) or `stacked-lights` (three),
  independently of `buff-brick-and-black-iron` or `red-brick-and-oxide-iron`.

```sh
blockn make fagus-glazed-factory --seed 41 --param lights=stacked-lights \
  --variant red-brick-and-oxide-iron --bundle builds/architect-stage/fagus-glazed-factory-red
```

### Bahnar-inspired rông communal hall · `bahnar-rong-communal-hall`

Inspired by the village meeting houses of Vietnam’s Central Highlands. A raised
plank hall on timber posts sits beneath a roof much taller than its occupied
walls. Paired rafters support longitudinal purlins and separately modeled
thatch courses, with a stair rising to the open front portal.

- **Envelope:** 6–12 m wide, 9–19 m high, 10–25 m deep; height is 1.35–1.85
  times width. Length adds frame bays and width adds roof courses. The portal
  stays 1.28 × 2.20 m. The seed varies framing pitch and thatch gauge.
- **Styles:** `straight-ridge` or `lifted-ridge-ends`, independently of
  `gold-thatch-and-dark-timber` or `silver-thatch-and-red-timber`.

```sh
blockn make bahnar-rong-communal-hall --seed 41 --param ridge-profile=lifted-ridge-ends \
  --variant gold-thatch-and-dark-timber --bundle builds/architect-stage/bahnar-rong-communal-hall
```

### Bornholm round church · `bornholm-round-church`

Inspired by the medieval round churches on Bornholm, Denmark. A thick circular
masonry nave, narrow side lights and a west entrance sit below a conical timber
roof. A separate east chancel joins the nave through an open passage and has
its own lower gabled roof. Both roofs are assembled from individual members.

- **Envelope:** 7–12 m wide, 9–16 m high, 10–19 m deep; height is 1.15–1.45
  times width and depth 1.35–1.60 times width. Larger envelopes add masonry,
  rafters and shakes while maintaining a 1.10 × 2.16 m clear west entrance.
  The seed varies shake gauge.
- **Styles:** `low-cone` or `steep-cone`, independently of
  `limewash-and-silver-shakes` or `granite-and-tarred-shakes`.

```sh
blockn make bornholm-round-church --seed 41 --param cone-profile=steep-cone \
  --variant granite-and-tarred-shakes --bundle builds/architect-stage/bornholm-round-church-granite
```

### Giyōfū clock school · `giyofu-clock-school`

Inspired by Meiji-era Japanese schools whose local carpenters interpreted
Western architecture in timber. A two-storey clapboard body has paired
sashes, a columned entrance balcony, a hipped slate roof and a central copper
clock turret. The dial has twelve applied hour marks and two separate hands.

- **Envelope:** 10–24 m wide, 10–15 m high, 8–15 m deep. The façade always
  has an odd number of bays; larger envelopes add bays, cladding courses and
  roof members while retaining a 1.48 × 2.28 m ground-floor entrance.
- **Styles:** `pyramid` or `flared-cap`, independently of `ivory-and-celadon`
  or `ochre-and-oxblood`. The seed varies bay pitch and clock time.

```sh
blockn make giyofu-clock-school --seed 41 --param tower-cap=flared-cap \
  --variant ochre-and-oxblood --bundle builds/architect-stage/giyofu-clock-school-ochre
```

### Yucatec Maya oval house · `yucatec-maya-oval-house`

Inspired by Yucatec Maya pole-and-palm dwellings. Two semicircular ends join
straight side walls, with a framed doorway on one long side. Limestone
footings, an earthen floor, rendered pole bays, and small palm bundles follow
the rounded plan; paired rafter lengths converge at a timber ridge.

- **Envelope:** 4.8–6.8 m wide, 4.6–6.5 m high, 8–14 m deep, with a depth
  1.5–2.4 times the width. Larger builds add bays and roof courses around a
  fixed 1.08 × 1.98 m doorway.
- **Styles:** `straight-hip` and `swept-hip` independently of
  `lime-and-gold-palm` or `ochre-and-silver-palm`. The seed varies pole spacing.

```sh
blockn make yucatec-maya-oval-house --seed 41 --param roof-profile=swept-hip \
  --variant ochre-and-silver-palm --bundle builds/architect-stage/yucatec-maya-oval-house-ochre
```

### Kaiping diaolou · `kaiping-diaolou`

Inspired by the concrete village watchtowers of Kaiping, Guangdong, which
combine narrow protective openings with elaborate crowns. This interpretation
uses a hollow shaft with floor decks, a stepped projecting cornice, a four-sided
lookout gallery, and a hipped roof tiled over individual rafters.

- **Envelope:** 5–10 m wide, 12–24 m high, 5–11 m deep. Height must be
  1.55–4.8 times width and 1.45–4.8 times depth. Taller towers add storeys;
  wider faces add window and lookout bays. The entry stays 1.12 × 2.12 m.
- **Styles:** `open-loggia` or `shuttered-loggia` independently of
  `ivory-and-jade` or `grey-and-oxblood`. The seed varies slit-window spacing.

```sh
blockn make kaiping-diaolou --seed 41 --param lookout=shuttered-loggia \
  --variant grey-and-oxblood --bundle builds/architect-stage/kaiping-diaolou-grey
```

### Haida cedar plank house · `haida-cedar-plank-house`

Inspired by Haida post-and-beam cedar houses of the Northwest Coast. This
interpretation uses a broad, low gable, vertical split-plank walls, and a
single unpartitioned interior. Paired posts carry each transverse tie; three
struts above each tie support longitudinal purlins under the rafters. The
model does not reproduce crest imagery or a particular historic house.

- **Envelope:** 8–16 m wide, 4.6–8 m high, 9–22 m deep; height is 0.36–0.62
  times width and depth is 0.85–1.65 times width. Longer houses add frames;
  the seed varies plank gauge. The entrance stays 1.14 × 1.98 m.
- **Styles:** `shallow-eave` and `deep-eave` set the front wall back 0.72 m
  and 1.78 m respectively, independently of `red-cedar-and-basalt` or
  `silver-cedar-and-granite`.

```sh
blockn make haida-cedar-plank-house --seed 41 --param front-eave=deep-eave \
  --variant silver-cedar-and-granite --bundle builds/architect-stage/haida-cedar-plank-house-silver
```

### Mesopotamian reed guest hall · `mesopotamian-reed-mudhif`

Inspired by the mudhif guest halls of the Iraqi marshes. Repeated bundled
reed arches carry longitudinal poles and staggered woven mats. The reed
screens follow the arch profile, leaving a 1.24 × 2.12 m front opening and
one uninterrupted interior. The model is an architectural interpretation,
not a structural design for lashed reed.

- **Envelope:** 5–10 m wide, 4.2–8 m high, 10–28 m deep; height is 0.65–1.0
  times width, and depth is 1.65–3.2 times width. Longer halls add arches;
  wider or taller halls add mat courses. The seed varies bundle thickness
  and mat color.
- **Styles:** `round-arch` or `peaked-arch`, independently of `golden-reed`
  or `weathered-reed`.

```sh
blockn make mesopotamian-reed-mudhif --seed 41 --param arch-profile=peaked-arch \
  --variant weathered-reed --bundle builds/architect-stage/mesopotamian-reed-mudhif-weathered
```

### Steam-era railroad water tower · `railroad-timber-water-tower`

A circular timber-stave tank on a four-post railroad trestle, with iron hoops,
a conical sheet roof over radial rafters, and a delivery spout. A taller tower
adds braced tiers; a wider tank adds staves without widening the boards beyond
about 24 cm. The seed varies the roof pitch and the color of individual staves.
This is a visual model, not an engineering plan or functioning water system.

- **Envelope:** 5.5–9 m wide and deep, 8–16 m high; depth is 0.85–1.18 times width.
- **Styles:** `cross-braced` or `alternating-diagonal`, with either
  `redwood-and-black-iron` or `grey-pine-and-oxide-iron`.

```sh
blockn make railroad-timber-water-tower --seed 41 --param trestle-bracing=alternating-diagonal \
  --variant grey-pine-and-oxide-iron --bundle builds/architect-stage/railroad-timber-water-tower-grey
```

### Cheshire salt pan house · `cheshire-salt-pan-house`

Inspired by Cheshire's open-pan saltworks. A raised ridge monitor vents the
working hall along both long faces. Timber ties carry repeated rafter frames;
brick benches support open iron trays assembled from sheet-sized pieces.
This is a visual interpretation, not an operating saltworks or furnace plan.

- **Envelope:** 8–15 m wide, 6–10 m high, 14–36 m deep. Height is 0.52–0.86
  times width, and depth is 1.5–3.4 times width. Longer halls add frames at
  no more than 3.5 m centres. The front opening stays 1.52 × 2.24 m.
- **Styles:** `open-monitor` or `louvered-monitor`, independently of
  `red-brick-and-slate` or `buff-brick-and-black-timber`. The seed varies
  the height where the lower roof meets the monitor.

```sh
blockn make cheshire-salt-pan-house --seed 41 --param steam-monitor=louvered-monitor \
  --variant buff-brick-and-black-timber --bundle builds/architect-stage/cheshire-salt-pan-house-buff
```

### Northumbrian horse gin house · `northumbrian-horse-gin-house`

Inspired by Northumbrian gin gangs, the farm buildings that sheltered a horse
walking a circular path to drive threshing machinery. A timber sweep and
central spindle sit inside a polygonal sandstone wall; one principal hip per
corner carries purlins and overlapping courses of slate. The model represents
the gin house itself, not the adjoining barn or working transmission.

- **Envelope:** 8–13 m across, 5–8 m high; depth is 0.9–1.1 times width, and
  height is 0.46–0.8 times width. Larger roofs add slate pieces and courses;
  the stone doorway retains a 1.30 × 2.04 m clear opening above the floor.
  The seed varies the eave height.
- **Styles:** `eight-sided` or `twelve-sided`, each with `buff-sandstone-and-blue-slate`
  or `red-sandstone-and-grey-slate`.

```sh
blockn make northumbrian-horse-gin-house --seed 41 --param wall-plan=twelve-sided \
  --variant red-sandstone-and-grey-slate --bundle builds/architect-stage/northumbrian-horse-gin-house-red
```

### Great Basin beehive charcoal kiln · `great-basin-beehive-charcoal-kiln`

Inspired by the stone charcoal kilns of the Great Basin, including Nevada's
Ward Charcoal Ovens. The kiln has a paved hearth, a hollow chamber, low draft
ports, and a round-headed loading mouth framed in darkened stone. Individually
cut stones in staggered courses lean inward over the chamber and close under
a small masonry cap. The model is an architectural shell, not an operating kiln.

- **Envelope:** 6–10 m wide and deep, 4.5–7.5 m high; depth is 0.95–1.05 times
  width and height is 0.62–0.92 times width. The loading mouth is 1.40 m wide
  and 2.23 m high at its apex. Bigger envelopes add stones and courses.
- **Styles:** `three-intakes` or `five-intakes`, independent of
  `buff-sandstone-and-soot` or `grey-limestone-and-ash`. The seed varies
  the shoulder height where the dome starts to draw inward.

```sh
blockn make great-basin-beehive-charcoal-kiln --seed 41 --param draft=five-intakes \
  --variant grey-limestone-and-ash --bundle builds/architect-stage/great-basin-beehive-charcoal-kiln-grey
```

### Faroese hjallur · `faroese-hjallur-drying-shed`

Inspired by the Faroese timber sheds used to air-dry food. A low gable
shelters the hanging racks, while gaps between vertical battens admit wind.
Individual timber frames stand on stone pads above grade. Longer sheds add
frames at no more than 1.65 m centres; wider sheds add battens and roof boards.
The entry stays 0.94 × 2.02 m above the deck.

- **Envelope:** 2.8–5 m wide, 3.3–4.4 m high, 4–10 m deep.
- **Styles:** `open-battens` (55 mm gaps) or `close-battens` (25 mm gaps),
  independent of `tarred-pine-and-grey-stone` or `silver-pine-and-brown-stone`.
  The seed varies roof pitch and nominal batten spacing.

```sh
blockn make faroese-hjallur-drying-shed --seed 41 --param screen=close-battens \
  --variant silver-pine-and-brown-stone --bundle builds/architect-stage/faroese-hjallur-drying-shed-silver
```

### Brick locomotive roundhouse · `brick-locomotive-roundhouse`

A steam-era engine shed with a fan of stalls aimed at a common turntable
centre outside the building. The model covers the shed and its indoor tracks,
not the turntable. Each bay has a 3.60 × 4.50 m vehicle opening, standard-gauge
rails, and a rear window. Rail pairs stay parallel within each stall, but their
centre lines converge toward the yard. The interior is open between stalls.
As the inner arc grows, the shed adds pairs of stalls; fixed-scale masonry
courses and staggered slate units follow the faceted plan.

- **Envelope:** 25–49 m wide, 6.4–9 m high, 8–12 m deep.
- **Styles:** `high-yard-front` or `high-rear-wall`, independent of
  `red-brick-and-blue-slate` or `buff-brick-and-grey-slate`.
  The seed varies the arc curvature and roof rise.

```sh
blockn make brick-locomotive-roundhouse --seed 41 --param pitch=high-rear-wall \
  --variant buff-brick-and-grey-slate --bundle builds/architect-stage/brick-locomotive-roundhouse-buff
```

### Norman cider press house · `norman-cider-press-house`

Inspired by Normandy's farm cider works: a horse-driven stone mill runs in a
circular trough, and a separate long-beam screw press compresses stacked racks.
Both sit under braced oak frames on stone pads. Greater depth adds frames;
the mill and press stay the same size. The roof grows by adding staggered,
lapped courses rather than enlarging the covering units.

- **Envelope:** 7–11 m wide, 5–8 m high, 12–24 m deep.
- **Styles:** `open-sided` or `weatherboarded`, independently of
  `honey-oak-and-red-tile` or `silver-oak-and-grey-slate`. Boarding is confined
  to one side and leaves the loading bay open. The seed varies the roof pitch.

```sh
blockn make norman-cider-press-house --seed 41 --param sides=weatherboarded \
  --variant silver-oak-and-grey-slate --bundle builds/architect-stage/norman-cider-press-house-slate
```

### Armenian four-pier gavit · `armenian-four-pier-gavit`

Inspired by the four-column vestibules of medieval Armenian monasteries.
A round-headed portal opens into a stone hall with four freestanding piers.
Stone arches frame the central crossing underneath a hipped roof with mitred
courses. The central oculus is open to the sky; its diameter varies with the
seed. Greater spans add roof stones while the portal keeps its 1.56 m clear
width. This is a procedural interpretation, not a reconstruction of a
particular monument.

- **Envelope:** 8–13 m wide and deep, 6–8 m tall, with a width/depth ratio
  between 0.8 and 1.25.
- **Styles:** `flush-oculus` or `raised-oculus`, independently of `rose-tuff`
  or `honey-tuff-and-basalt`.

```sh
blockn make armenian-four-pier-gavit --seed 41 --param crown=raised-oculus \
  --variant honey-tuff-and-basalt --bundle builds/architect-stage/armenian-four-pier-gavit-raised
```

### Victorian column-guided gasholder · `victorian-column-gasholder`

A heritage industrial model of an iron-framed gasholder. An open guide frame
of cast-iron columns, girders and crossed tension rods surrounds a circular
sheet-metal bell with a shallow segmented cap. Each column has a guide rail
and a matching shoe on the bell. Wider sites add guide bays and plates;
taller frames add tiers. On rectangular sites the guide frame follows the
site proportions while the bell remains circular. This is a visual model,
not a working gas installation.

- **Envelope:** 12–28 m wide and deep, 8–16 m high, with a depth/width ratio
  between 0.85 and 1.18.
- **Styles:** `low-bell` or `raised-bell`, independent of
  `verdigris-and-buff-brick` or `oxide-and-red-brick`. The seed varies the
  rise of the bell cap.

```sh
blockn make victorian-column-gasholder --seed 41 --param lift=raised-bell \
  --variant oxide-and-red-brick --bundle builds/architect-stage/victorian-column-gasholder-raised
```

### Korean granite pagoda · `korean-granite-pagoda`

Inspired by Korean stone pagodas of the Unified Silla tradition. Two stone
platforms support a solid stack of diminishing bodies and projecting roofs.
Stepped courses beneath each eave evoke the corbelled undersides of carved roof
stones; a small stone finial caps the stack. Wider versions add ashlar units
rather than stretching a single stone. The seed varies the tier taper.

- **Envelope:** 2.6–6 m wide and deep, 4–11 m tall; depth/width 0.9–1.11 and
  height/width 1.35–2.15.
- **Styles:** `three-roofs` and `five-roofs`, each available in `pale-granite`
  or `weathered-granite`.

```sh
blockn make korean-granite-pagoda --seed 41 --param stack=five-roofs \
  --variant weathered-granite --bundle builds/architect-stage/korean-granite-pagoda-weathered
```

### Po Delta reed casone · `po-delta-reed-casone`

A non-voxel interpretation of the low, reed-walled huts of the Po Delta.
Three low brick courses carry a timber frame, with vertical reed bundles
between the posts and staggered courses on the four steep roof faces.
The end entrance remains 1.10 × 2.00 m as the building grows. Larger plans
add posts, rafters, bricks, and roof bundles; the seed varies the hip run.

- **Envelope:** 4–6 m wide, 5–7 m tall, 7–14 m deep; depth/width 1.4–2.6 and
  height/width 1–1.55.
- **Roof styles:** `long-ridge` and `short-ridge`. Either works with
  `gold-reed-and-red-brick` or `silver-reed-and-buff-brick`.

```sh
blockn make po-delta-reed-casone --seed 41 --param hip=short-ridge \
  --variant silver-reed-and-buff-brick --bundle builds/architect-stage/po-delta-reed-casone-silver
```

### Midwestern double corn crib · `midwestern-double-corn-crib`

Two slatted, raised bins shelter ears of corn while admitting drying air.
Limestone pads carry the bin floors; timber bents and purlins support a
shared gable made from individual metal sheets. The central wagon alley is
open at both ends with a fixed clear envelope of 3.20 m wide × 3.25 m high.
Longer cribs add bents and floor bays, wider cribs add boards and roofing
sheets, and the seed varies the roof pitch within the clearance limit.

- **Envelope:** 6.8–10 m wide, 5.6–7.2 m tall, 6–16 m deep.
- **Screen styles:** `horizontal-slats` or `vertical-slats`, both with 34 mm
  slots between boards and independent of `barn-red-and-charcoal` or
  `weathered-oak-and-silver` finishes.

```sh
blockn make midwestern-double-corn-crib --seed 41 --param screen=vertical-slats \
  --variant weathered-oak-and-silver --bundle builds/architect-stage/midwestern-double-corn-crib-silver
```

### Khorasan asbad · `khorasan-vertical-axis-windmill`

Inspired by the asbads of northeastern Iran, this architect puts the reed
paddles **above** the milling room on a vertical shaft. Tall mud-brick guide
walls and an offset wind opening expose one side of the rotor. Stepped side
walls leave the rear of the upper gallery open. Below, a timber deck shelters
paired millstones and each room has its own 1.12 × 2.08 m rear entrance.

- **Envelope:** 4.4–17 m wide, 6–9 m tall, 4.8–8 m deep. Width adds complete
  milling bays with shared partitions; height adds adobe courses.
- **Rotor styles:** `six-paddles` and `eight-paddles`, independent of
  `ochre-adobe-and-reed` or `pale-adobe-and-weathered-reed`. The seed varies
  the resting angle of the rotor. The model is static.

```sh
blockn make khorasan-vertical-axis-windmill --seed 41 --param rotor=eight-paddles \
  --variant pale-adobe-and-weathered-reed --bundle builds/architect-stage/khorasan-vertical-axis-windmill-pale
```

### London cabmen's shelter · `london-cabmens-shelter`

Inspired by the small green shelters built for London cab drivers, this
street room has a painted timber dado, bands of divided glazing and benches
along both walls. Longer shelters add complete window and seating bays;
wider roofs add slates. The end entrance stays 0.92 m wide × 2.03 m high
above the floor. The seed varies the roof pitch.

- **Envelope:** 2.5–3.3 m wide, 3.25–4.1 m high, 4.4–8.4 m deep.
- **Roof styles:** `hipped` or `gabled`, independent of the
  `shelter-green-and-slate` and `bottle-green-and-grey-slate` finishes.

```sh
blockn make london-cabmens-shelter --seed 41 --param roof=gabled \
  --variant bottle-green-and-grey-slate --bundle builds/architect-stage/london-cabmens-shelter-gabled
```

### Sakha winter balagan · `sakha-winter-balagan`

Inspired by the winter dwellings of the Sakha people. Inward-leaning upright
logs meet beneath a low earthen hip roof, assembled from timber ties, rafters,
deck boards and staggered turf pieces. Longer houses add logs and roof members;
the clear entry remains 1.02 m wide × 1.90 m high. The seed varies the wall
batter and roof rise. This is a visual grammar, not a structural specification.

- **Envelope:** 4–7 m wide, 3–4 m high, 5–11 m deep; depth is 1–2.4 times width.
- **Window styles:** `single` or `paired`, independent of the
  `larch-and-green-turf` and `silver-larch-and-dry-turf` finishes.

```sh
blockn make sakha-winter-balagan --seed 41 --param windows=paired \
  --variant silver-larch-and-dry-turf --bundle builds/architect-stage/sakha-winter-balagan-silver
```

### Dutch market weigh house · `dutch-market-weigh-house`

Inspired by Dutch market weigh houses (*wagen*), where merchants brought
produce to be weighed. A stepped brick gable with limestone caps marks the
market entrance. Individual roof tiles cover pitched rafters, and mullioned
windows light a single open hall. The 2.24 × 2.72 m opening stays fixed;
longer halls add window bays and rafter pairs, while taller ones add brick
courses. The seed varies the wall plate height.

- **Envelope:** 5.6–10 m wide, 7–10 m high, 8–17 m deep.
- **Canopy styles:** `posted` or `bracketed`, independent of the
  `red-brick-and-blue-tile` and `ochre-brick-and-red-tile` finishes.

```sh
blockn make dutch-market-weigh-house --seed 41 --param canopy=bracketed \
  --variant ochre-brick-and-red-tile --bundle builds/architect-stage/dutch-market-weigh-house-ochre
```

### Venetian Villa Barchessa

`venetian-villa-barchessa` models the long arcaded service wings of Veneto villas.
Brick piers carry semicircular voussoir arches, with raked end walls and oak
roof frames beneath overlapping clay tiles. Wider plans add bays while keeping
the clear span of each arch at 2.36 m. The supported envelope is 10–28 m wide,
6–9 m high and 5–10 m deep. The seed varies bay spacing and roof pitch.
`arcade=single-front` encloses the rear; `arcade=double-sided` opens a matching
arcade along it. Either works with either finish.

```sh
blockn make venetian-villa-barchessa --seed 41 --param arcade=single-front \
  --variant russet-brick-and-clay --bundle builds/architect-stage/venetian-villa-barchessa
blockn make venetian-villa-barchessa --seed 41 --param arcade=double-sided \
  --variant cream-limewash-and-clay --bundle builds/architect-stage/venetian-villa-barchessa-double
```

### Ivatan Stone House

`ivatan-stone-house` is inspired by the Ivatan stone houses of Batanes. Thick
volcanic-rubble walls shelter small, deeply recessed openings under a low-skirted
cogon hip. The roof is assembled from rafters, purlins and lapped thatch courses.
The doorway stays 0.98 × 1.87 m; widening and lengthening the house add stones
and roof members. The seed adjusts the end-hip run. The envelope is 4.8–7.2 m
wide, 4.3–6 m high and 7.2–12 m deep, with depth 1.35–2.3 times width.
Choose one rear window (`rear-end`) or two side windows (`paired-side`),
independently of the finish.

```sh
blockn make ivatan-stone-house --seed 41 --param windows=rear-end \
  --variant dark-rubble-and-gold-cogon --bundle builds/architect-stage/ivatan-stone-house
blockn make ivatan-stone-house --seed 41 --param windows=paired-side \
  --variant limewashed-and-weathered-cogon --bundle builds/architect-stage/ivatan-stone-house-limewashed
```

### Appalachian Stone Springhouse

`appalachian-stone-springhouse` models a fieldstone cooling house with low
flow-through ports, stone-lined troughs, and a dry central approach. Bonded
walls and raked gable courses sit under a roof of rafters, battens, and lapped
slates or shakes. The seed varies the roof pitch; larger footprints add stones,
frames, and roof pieces instead of stretching them. The entry stays 0.96 × 1.90 m
and each cooling lane stays 0.46 m wide. The model shows the channel geometry,
not flowing water. Envelope: 3.8–6 m wide, 3.5–4.8 m high, and 4.4–10 m deep.

Choose `channels=single-side` or `channels=twin-flanking` with either finish:

```sh
blockn make appalachian-stone-springhouse --seed 41 --param channels=single-side \
  --variant grey-limestone-and-slate --bundle builds/architect-stage/appalachian-stone-springhouse
blockn make appalachian-stone-springhouse --seed 41 --param channels=twin-flanking \
  --variant buff-sandstone-and-shakes --bundle builds/architect-stage/appalachian-stone-springhouse-buff
```

### Finnish Gallery Storehouse

`finnish-luhtiaitta` is inspired by Finland's two-storey gallery storehouses.
Separate log compartments have their own plank doors below and above; a single
covered gallery connects the upstairs doors. The stair runs along the facade
and meets a landing at one end. Widening the storehouse adds partitions and
complete entry bays, while openings stay 0.92 × 1.87 m. The seed varies the
height of the gallery. Envelope: 8–18 m wide, 6–8 m high, and 6–9 m deep.

Choose `stair=left-ascent` or `stair=right-ascent` with either finish:

```sh
blockn make finnish-luhtiaitta --seed 41 --param stair=left-ascent \
  --variant tarred-pine-and-split-shingle --bundle builds/architect-stage/finnish-luhtiaitta
blockn make finnish-luhtiaitta --seed 41 --param stair=right-ascent \
  --variant red-ochre-and-grey-board --bundle builds/architect-stage/finnish-luhtiaitta-red
```

### Paulista Bandeirista House

`paulista-bandeirista-house` interprets the historic rural houses of São Paulo:
solid rammed-earth wings flank a recessed central *alpendre* (porch), and a
four-sided clay-tiled hip shelters the whole plan. Walls are built in compacted
lifts, windows have timber shutters, and rafters and roof tiles are cut to each
slope. Larger plans add window bays, wall lifts or sections, and roof pieces.
The seed varies the roof rise. The recessed entry stays 1.20 × 2.08 m.
Envelope: 10–18 m wide, 5–7 m high, and 6–9 m deep.

Choose `porch=open-alpendre` or `porch=railed-alpendre` with either finish:

```sh
blockn make paulista-bandeirista-house --seed 41 --param porch=open-alpendre \
  --variant limewashed-earth-and-red-tile --bundle builds/architect-stage/paulista-bandeirista-house
blockn make paulista-bandeirista-house --seed 41 --param porch=railed-alpendre \
  --variant ochre-earth-and-weathered-tile --bundle builds/architect-stage/paulista-bandeirista-house-ochre
```

### Bosphorus Timber Yalı

`bosphorus-timber-yali` interprets the Ottoman timber waterfront residence:
rows of divided sash windows face the water above a low stone base. Upper
window rooms project 0.63 m on cantilever joists and cut timber brackets,
with glazing on their returns. A tiled hip covers the whole house. Width adds
window bays around the central 1.16 × 2.12 m entrance instead of stretching
the opening. The seed varies bay spacing and roof rise. Envelope: 10–20 m wide,
7–9 m high, and 6–9 m deep. Water and interior furnishings are not modeled.

Choose `oriels=central-oriel` or `oriels=paired-oriels` with either finish:

```sh
blockn make bosphorus-timber-yali --seed 41 --param oriels=central-oriel \
  --variant oxblood-and-clay --bundle builds/architect-stage/bosphorus-timber-yali
blockn make bosphorus-timber-yali --seed 41 --param oriels=paired-oriels \
  --variant ivory-and-grey-tile --bundle builds/architect-stage/bosphorus-timber-yali-ivory
```

### Japanese Noborigama Kiln

`japanese-noborigama-kiln` interprets the Japanese multi-chamber climbing kiln.
A low firebox leads uphill through barrel-vaulted firing chambers to a hollow
chimney. Individual firebrick wedges form the vaults; stepped benches carry the
chambers, and low openings through the partition walls keep the flame path open.
Increasing depth adds whole chambers rather than stretching the vault courses
or the 0.80 × 1.00 m side loading mouths. The seed varies chamber spacing and
step rise. Envelope: 3–5 m wide, 4.6–6 m high, and 8–18 m deep. The grade is built
into the kiln bench; terrain, firing hardware, and thermal simulation are not included.

Choose `climb=shallow-climb` or `climb=steep-climb` with either finish:

```sh
blockn make japanese-noborigama-kiln --seed 41 --param climb=steep-climb \
  --variant warm-firebrick --bundle builds/architect-stage/japanese-noborigama-kiln
blockn make japanese-noborigama-kiln --seed 41 --param climb=shallow-climb \
  --variant smoke-darkened-firebrick --bundle builds/architect-stage/japanese-noborigama-kiln-smoked
```

### Welsh Slate Quarry Row

`welsh-slate-quarry-row` interprets North Welsh slate-quarry workers' cottages:
small stone dwellings with their own street doors and divided sash windows,
joined by transverse party walls beneath one continuous slate roof. Wider
rows add cottages; they do not enlarge the **0.84 × 1.95 m** entry openings.
The seed varies the bay-count threshold and roof pitch. At low heights, pitch
is limited to keep the street elevation clear above its lintels. The model
covers the shell, not hearths, interior fit-out, or a sloping site.

Choose `chimneys=shared-stack` (one ridge stack per cottage pair, with an end
cottage stack on odd rows) or `chimneys=individual-stack` (one rear-slope stack
per cottage). Either arrangement can use either finish. Envelope: 7–28 m wide,
5.4–6.5 m high, and 5–7 m deep.

```sh
blockn make welsh-slate-quarry-row --seed 41 --param chimneys=shared-stack \
  --variant grey-rubble-and-blue-slate --bundle builds/architect-stage/welsh-slate-quarry-row
blockn make welsh-slate-quarry-row --seed 41 --param chimneys=individual-stack \
  --variant buff-stone-and-purple-slate --bundle builds/architect-stage/welsh-slate-quarry-row-purple
```

### Baltimore Marble Stoop Row

`baltimore-marble-stoop-row` interprets Baltimore's narrow brick rowhouses:
white marble steps, tall divided sash, shared party walls, and a continuous
street cornice masking a low roof that falls toward the rear. Each new lot adds
its own stoop and a **0.94 × 2.16 m** entrance. Taller rows add a third story;
the seed varies the lot-count threshold, roof fall, and brick tones. This is
an architectural shell, not a furnished or structurally certified building.
Envelope: 7.2–24 m wide, 6.7–10.3 m high, and 7–12 m deep.

Use `cornice=bracketed-timber` or `cornice=corbelled-brick` with either finish:

```sh
blockn make baltimore-marble-stoop-row --seed 41 --param cornice=bracketed-timber \
  --variant red-brick-and-ivory --bundle builds/architect-stage/baltimore-marble-stoop-row
blockn make baltimore-marble-stoop-row --seed 41 --param cornice=corbelled-brick \
  --variant plum-brick-and-cream --bundle builds/architect-stage/baltimore-marble-stoop-row-plum
```

### Ifugao Raised Bale

`ifugao-raised-bale` interprets the raised timber houses of the Ifugao in the
Philippine Cordillera. Four posts carry the sleeping room over an open
undercroft. Projecting wooden rat guards sit just below the bearers, and a
leaning ladder reaches the **0.76 × 1.26 m** doorway. A steep roof shelters the
boarding; hips, rafters, laths, and overlapping grass bundles are separate
members. Larger envelopes add boards and roof members while keeping the
four-post plan and fixed doorway. The seed varies floor elevation, the short
ridge length, and the color of thatch bundles.

Choose `roof=pyramidal` (a compact capped apex) or `roof=short-ridge`, with
either finish. Envelope: 3.8–6 m wide, 5.6–7.5 m high, and 4.2–6.8 m deep;
depth must be 1–1.35 times width. This is an architectural interpretation,
not a structural model or a reproduction of a specific house.

```sh
blockn make ifugao-raised-bale --seed 41 --param roof=pyramidal \
  --variant dark-hardwood-and-gold-grass --bundle builds/architect-stage/ifugao-raised-bale
blockn make ifugao-raised-bale --seed 41 --param roof=short-ridge \
  --variant silver-timber-and-weathered-grass --bundle builds/architect-stage/ifugao-raised-bale-silver
```

## Ethiopian Highland Tukul

`ethiopian-highland-tukul` interprets an earthen-walled Ethiopian highland
roundhouse with a conical grass roof. A segmented basalt footing supports
staggered mud-brick courses around a compacted-earth floor. Radial hardwood
rafters run from the eaves to a central mast, with purlin rings supporting
courses of overlapping grass bundles.

Choose `straight-cone` or `flared-skirt` independently of the earth-and-grass
finish. The seed varies eave height, skirt drop (when flared), and bundle
shading. Larger diameters add spokes and masonry units without widening the
0.88 × 1.86 m doorway. The circular envelope accepts diameters of 5–10 m and
heights of 4.8–8 m, with height between 65% and 104% of diameter. This is an
architectural interpretation, not a structural model or measured restoration.

```sh
blockn make ethiopian-highland-tukul --seed 41 --param roof=straight-cone \
  --variant red-earth-and-gold-grass --bundle builds/architect-stage/ethiopian-highland-tukul
blockn make ethiopian-highland-tukul --seed 41 --param roof=flared-skirt \
  --variant pale-earth-and-silver-grass --bundle builds/architect-stage/ethiopian-highland-tukul-flared
```

## Aotearoa Wharenui

`aotearoa-wharenui` interprets the form of a Māori meeting house: a long
continuous gable shelters a recessed front wall and roofed porch (mahau).
The approach leads to an off-centre **1.04 × 2.06 m** doorway beside a divided
front window. Larger halls add framing bays and shingles rather than
stretching the entrance. Seeded variation adjusts the gable rise and bay spacing.

Choose a **1.85 m open mahau** or **2.65 m sheltered mahau** with low side
screens, independently of the finish. The envelope is 6–11 m wide, 4.8–7 m
high, and 9–18 m deep. This is a study of the building's form: the simple
bargeboard stripes do not reproduce carvings, ancestral figures, or patterns
from a particular meeting house.

```sh
blockn make aotearoa-wharenui --seed 41 --param porch=open-mahau \
  --variant red-ochre-and-cream --bundle builds/architect-stage/aotearoa-wharenui
blockn make aotearoa-wharenui --seed 41 --param porch=sheltered-mahau \
  --variant weathered-red-and-timber --bundle builds/architect-stage/aotearoa-wharenui-sheltered
```

## Lunenburg Bump House

`lunenburg-bump-house` interprets the projecting entrance and upper window bay
found on clapboard houses in Lunenburg, Nova Scotia. Individual clapboard
courses run around divided sash windows, and two granite steps lead to a
**0.96 × 2.08 m** entrance. The main gable and the smaller projecting roof
are assembled from rafters and shingle courses.

Choose a **gable bump** or **hipped bump** independently of the paint finish.
Wider or deeper houses add sash bays and cladding members. The seed varies
main roof pitch where the height permits, preserving clearance above the
upper windows. The envelope is 7–13 m wide, 7.2–9 m high, and 7–12 m deep.

```sh
blockn make lunenburg-bump-house --seed 41 --param crown=gable-bump \
  --variant oxblood-and-ivory --bundle builds/architect-stage/lunenburg-bump-house
blockn make lunenburg-bump-house --seed 41 --param crown=hipped-bump \
  --variant sea-green-and-white --bundle builds/architect-stage/lunenburg-bump-house-green
```

## New Orleans Creole Cottage

`new-orleans-creole-cottage` builds a low street frontage under a ridge parallel
to the street. The front rafters break to a shallower pitch over a **1.10 m**
fore-eave, without a line of porch posts. Beveled clapboards sit over a low brick
base; dressed thresholds interrupt the base at each **1.04 × 2.14 m** doorway.
Choose a central pair of door openings with flanking windows, or French-door
openings across the full frontage. Either layout works with either finish.
Wider cottages add paired frontage bays; deeper ones add roof courses. The
seed varies roof rise. Envelopes are 7–12 m wide, 5.1–6.5 m high, and 6–11 m deep.

```sh
blockn make new-orleans-creole-cottage --seed 41 --param front=doors-and-windows \
  --variant ochre-and-cypress --bundle builds/architect-stage/new-orleans-creole-cottage
blockn make new-orleans-creole-cottage --seed 41 --param front=all-french-doors \
  --variant blue-and-ivory --bundle builds/architect-stage/new-orleans-creole-cottage-blue
```

## Québécois Maple Sugar Shack

`quebec-maple-sugar-shack` builds a timber boiling shed with battened siding,
a stone base, and a sheet-metal gable. The center roof panels stop short of
one another to leave a **0.72 m steam throat** beneath a raised hood. Choose
open sides or pitched wooden louvers independently of the finish. Deeper sheds
add window and framing bays, while the front doorway stays **1.28 × 2.10 m**.
The seed varies the main roof pitch. Envelopes are 5–8 m wide, 4.8–6.2 m high,
and 7–15 m deep.

```sh
blockn make quebec-maple-sugar-shack --seed 41 --param vent=open-monitor \
  --variant cedar-and-galvanized --bundle builds/architect-stage/quebec-maple-sugar-shack
blockn make quebec-maple-sugar-shack --seed 41 --param vent=louvered-monitor \
  --variant barn-red-and-charcoal --bundle builds/architect-stage/quebec-maple-sugar-shack-red
```

## Jura Watchmakers’ House

`jura-watchmakers-house` is a non-voxel townhouse inspired by the watchmaking
urbanism of La Chaux-de-Fonds and Le Locle. Tall, closely grouped upper-floor
lights serve shallow workbenches; the lower residential floors have individual
sash windows. Rendered limestone courses, dressed stone surrounds, timber
rafters and small roof tiles build up the envelope.

Choose `paired-lights` or `triple-lights` independently of either finish.
Wider houses add whole façade bays without stretching the **0.50 × 1.27 m**
workshop openings or the **1.10 × 2.16 m** entrance above its threshold.
Depth adds roof and floor members. The seed varies the roof pitch on taller
houses. Envelopes are 7–17 m wide, 8.3–10 m high and 6–11 m deep.

```sh
blockn make jura-watchmakers-house --seed 41 --param workshop=triple-lights \
  --variant ochre-and-clay --bundle builds/architect-stage/jura-watchmakers-house
blockn make jura-watchmakers-house --seed 41 --param workshop=paired-lights \
  --variant sage-and-slate --bundle builds/architect-stage/jura-watchmakers-house-sage
```

## Western Boomtown Storefront

`western-boomtown-storefront` models a timber shop with a tall street façade
that hides a separate, working gable. The street elevation stacks limestone
sill blocks, glazed display bays with transoms, a blank sign fascia, and either
an overhanging bracketed cornice or a three-tier stepped parapet. Individual
boards, battens, rafters, and shingles make up the shell.

Crown and finish vary independently. Wider shops add pairs of **0.82 m** display
lights around a fixed **1.08 × 2.18 m** entrance; deeper shops add rafters. The
seed varies the roof pitch, subject to the parapet clearance. Envelopes are
5.4–11 m wide, 5.4–7 m high, and 7–16 m deep.

```sh
blockn make western-boomtown-storefront --seed 41 --param crown=bracketed-cornice \
  --variant sage-and-ivory --bundle builds/architect-stage/western-boomtown-storefront
blockn make western-boomtown-storefront --seed 41 --param crown=stepped-parapet \
  --variant umber-and-cream --bundle builds/architect-stage/western-boomtown-storefront-stepped
```

## Provençal Génoise Farmhouse

`provencal-genoise-mas` builds a Provençal farmhouse with a long south-facing
range of shuttered windows, fewer openings on the north wall, and a shallow
clay-tiled gable. At both eaves, terracotta half-round channels are bedded in
stepped masonry tiers, each projecting beyond the one below.

Choose `double-genoise` or `triple-genoise` independently of the finish. Wider
farmhouses add pairs of window bays around the **1.10 × 2.15 m** doorway; the
seed varies the roof pitch without sacrificing clearance above the upper
windows. Envelopes are 7–19 m wide, 5.8–8 m high, and 5.5–10 m deep.

```sh
blockn make provencal-genoise-mas --seed 41 --param cornice=double-genoise \
  --variant honey-stone-and-olive --bundle builds/architect-stage/provencal-genoise-mas
blockn make provencal-genoise-mas --seed 41 --param cornice=triple-genoise \
  --variant limewash-and-blue --bundle builds/architect-stage/provencal-genoise-mas-blue
```

## Paris Guimard Métro Pavilion

`paris-guimard-metro-pavilion` is inspired by Hector Guimard's glazed Art
Nouveau Métro édicules, not a measured reconstruction. A two-wing dragonfly
canopy rises at the street entrance, above splayed cast-iron supports and
curved railing stems. Granite treads descend to a lower landing beneath it.

The `low-sweep` and `high-sweep` canopy profiles work with either finish. The
seed varies the sweep within each profile. Longer pavilions add glazing bays
and railing sections; wider ones add lights across each wing. Both retain
180 mm risers and 310 mm treads. Envelopes are 3.6–6 m wide, 4–5.5 m high and
5–9 m deep, measured from the bottom of the stair enclosure.

```sh
blockn make paris-guimard-metro-pavilion --seed 41 --param canopy=low-sweep \
  --variant verdigris-and-aqua --bundle builds/architect-stage/paris-guimard-metro-pavilion
blockn make paris-guimard-metro-pavilion --seed 41 --param canopy=high-sweep \
  --variant deep-green-and-opal --bundle builds/architect-stage/paris-guimard-metro-pavilion-opal
```

### Miami Beach Deco Hotel

`miami-beach-deco-hotel` is inspired by the low-rise Art Deco hotels of Miami
Beach. The street front is divided into a taller, fluted central entrance
blade and two symmetrical wings. Projecting concrete eyebrows shade the
recessed sash windows; choose one ribbon per wing or individual hoods.
The pink/teal and ivory/coral finishes work with either arrangement.

Spans range from 10–24 m wide, 8–19 m high, and 9–22 m deep. Wider and deeper
plans add window bays, taller hotels add storeys, and the seed varies the
blade's rise above the wing parapets. The central entry remains 1.40 × 2.24 m.

```sh
blockn make miami-beach-deco-hotel --seed 41 --param eyebrows=ribbon-eyebrows \
  --variant shell-pink-and-teal --bundle builds/architect-stage/miami-beach-deco-hotel
blockn make miami-beach-deco-hotel --seed 41 --param eyebrows=individual-eyebrows \
  --variant ivory-and-coral --bundle builds/architect-stage/miami-beach-deco-hotel-coral
```

### Chicago School Office Block

`chicago-school-office-block` interprets early Chicago commercial buildings as
three parts: a glazed shop base, a repetitive masonry office shaft, and a
pronounced terracotta crown. Each recessed Chicago window has a broad fixed
center light and two narrower sash lights. The entrance stays centered on an
odd street grid and keeps a 1.24 × 2.32 m opening.

Choose a projecting dentilled cornice or a shallower paneled parapet with
either finish. Width adds paired street bays, depth adds return bays, height
adds office storeys, and the seed varies the base height. Envelopes span
10–26 m wide, 15–36 m high, and 10–28 m deep.

```sh
blockn make chicago-school-office-block --seed 41 --param crown=dentilled-cornice \
  --variant buff-terracotta --bundle builds/architect-stage/chicago-school-office-block
blockn make chicago-school-office-block --seed 41 --param crown=paneled-parapet \
  --variant umber-and-cream --bundle builds/architect-stage/chicago-school-office-block-umber
```

### Icelandic rétt sheepfold

`icelandic-rett-sheepfold` interprets Iceland's communal sheep-sorting folds:
a clear central court, a through lane for the flock, and wedge-shaped pens
around it. Individual volcanic stones form tapered walls with staggered
joints. The **0.96 m** pen mouths remain fixed as the fold grows; a larger
plan adds sectors rather than stretching the entrances. The seed varies the
stone joint spacing. Choose generous or compact pens with either stone finish.

```sh
blockn make icelandic-rett-sheepfold --seed 41 --param pen-layout=generous-pens \
  --variant blue-black-basalt --bundle builds/architect-stage/icelandic-rett-sheepfold
blockn make icelandic-rett-sheepfold --seed 41 --param pen-layout=compact-pens \
  --variant rust-brown-volcanic-stone --bundle builds/architect-stage/icelandic-rett-sheepfold-rust
```

### Castles of Germany

Three exterior studies interpret German landmarks as editable BlockN assemblies, not survey reconstructions. `neuschwanstein-inspired-palace` follows the [mapped ridge plan](NEUSCHWANSTEIN.md): an angled two-part Palas with opposing stair towers, two court levels, and a separate eastern gate. `burg-eltz-inspired-castle` clusters four family houses on a rock spur; their upper floors project over the masonry below. `hohenzollern-inspired-castle` follows the [bastioned approach and royal wings](HOHENZOLLERN.md) of the third hilltop castle. The rock is in situ; the towers, walls and roof coverings are assembled from individual members.

```sh
for castle in neuschwanstein-inspired-palace burg-eltz-inspired-castle hohenzollern-inspired-castle; do
  python -m blockn make "$castle" --seed 41 --param roofline=dormered-ridge --bundle "builds/german-castles/$castle"
done
```

Use `--param roofline=plain-ridge` to omit dormers or `--variant warm-ivory` for a lighter finish. `scripts/render_german_castles.py` renders the exported documents into a [three-study plate](../builds/german-castles/castles-of-germany.jpg) and a [12-second orbit film](../builds/german-castles/german-castles.mp4).
