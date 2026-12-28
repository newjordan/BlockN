"""Inspectable craft traditions and measured checks for classical column work."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import numpy as np

from .baywork import traditions as bay_traditions


TRADITIONS = {
    **bay_traditions(),
    "english-hammerbeam-hall": {
        "name": "English hammerbeam hall", "orders": [],
        "system": "Open oak hammerbeam frames on buttressed masonry walls",
        "rules": ["Repeat complete frames as the hall lengthens",
                  "Brace short projecting hammerbeams from wall posts",
                  "Support principal rafters on hammerposts and connect them with a collar",
                  "Place tall mullioned and transomed windows between buttresses"],
        "load_path": ["roof covering", "purlins and principal rafters", "hammerposts and braced hammerbeams", "buttressed walls"],
    },
    "romanesque-barrel-chapel": {
        "name": "Romanesque barrel chapel", "orders": [],
        "system": "Round masonry barrel vault stiffened by transverse arches",
        "rules": ["Repeat transverse arches and buttresses together as the nave lengthens",
                  "Limit openings to the center of each wall bay", "Spring the vault from continuous side walls",
                  "Keep a separate pitched weather roof above the stone vault"],
        "load_path": ["barrel vault and transverse arches", "nave walls and buttresses", "ground"],
    },
    "roman-brick-insula": {
        "name": "Roman brick insula", "orders": [],
        "system": "Brick party-wall housing above street-facing tabernae",
        "rules": ["Add shops as the street frontage grows", "Stack window lights over the shop grid",
                  "Span between party walls with timber joists", "Repeat tied rafter pairs beneath the tile roof"],
        "load_path": ["terracotta tiles", "tied rafters", "brick facade and party walls", "stone socle"],
    },
    "roman-courtyard-horreum": {
        "name": "Roman courtyard horreum", "orders": [],
        "system": "Brick storage cells arranged in two roofed ranges facing a loading court",
        "rules": ["Add cells along both ranges as the plan lengthens", "Keep the loading court open to the sky",
                  "Face the storage doors inward", "Span each range independently with timber and tile"],
        "load_path": ["terracotta tiles", "rafters and purlins", "cross walls", "stone socle"],
    },
    "alsatian-timber-market-hall": {
        "name": "Alsatian timber market hall", "orders": [],
        "system": "An open market arcade below a braced oak and plaster upper hall",
        "rules": ["Repeat paired posts and ties along the arcade", "Keep the central passage clear",
                  "Frame upper casements between braces", "Lay staggered tile courses over paired rafters"],
        "load_path": ["clay tiles", "rafters and purlins", "upper studs and ties", "oak posts", "sandstone plinths"],
    },
    "shaker-round-stone-barn": {
        "name": "Shaker round stone barn", "orders": [],
        "system": "Coursed stone ring enclosing radial feeding and hay storage zones",
        "rules": ["Add radial bays as circumference grows", "Keep an outer stock aisle clear",
                  "Leave a central opening in the hay loft", "Vent the roof through a louvered cupola"],
        "load_path": ["cedar shingles", "radial principals", "wall plate and inner posts", "stone foundation"],
    },
    "soho-cast-iron-loft": {
        "name": "SoHo cast-iron commercial loft", "orders": [],
        "system": "Cast-iron street front and column grid with masonry party walls",
        "rules": ["Align cast columns vertically between storeys", "Add bays as frontage grows",
                  "Frame deep floors with repeated girders and joists", "Leave a central storefront entry"],
        "load_path": ["sheeted timber roof", "joists", "girders", "columns and party walls", "footings"],
    },
    "belfast-bowstring-hangar": {
        "name": "Belfast timber bowstring hangar", "orders": [],
        "system": "Circular timber bows and triangulated webs above a continuous horizontal tie",
        "rules": ["Add web panels as span increases", "Repeat transverse trusses as depth increases",
                  "Support each truss on perimeter piers, leaving the floor free of columns"],
        "load_path": ["metal roof", "purlins", "bowstring trusses", "brick piers", "footings"],
    },
    "masonry-coastal-lighthouse": {
        "name": "Battered coastal lighthouse", "orders": [],
        "system": "Annular masonry courses taper beneath a glazed service lantern",
        "rules": ["Break joints in successive beds", "Leave jamb openings beneath spanning stones",
                  "Carry the gallery on radial corbels and reach it on an equal-rise spiral"],
        "load_path": ["metal cap", "lantern mullions", "gallery", "ashlar drum", "plinth"],
    },
    "iban-longhouse": {
        "name": "Bornean Iban longhouse", "orders": [],
        "system": "Raised timber family units sharing a continuous ruai gallery",
        "rules": ["Add one family unit per transverse bay",
                  "Keep the ruai continuous and connect each bilik to it",
                  "Carry the shared roof on repeated transverse timber frames"],
        "load_path": ["shingles", "rafters", "wall plates", "posts", "stilts"],
    },
    "town-lattice-covered-bridge": {
        "name": "New England Town lattice covered bridge", "orders": [],
        "system": "Paired crossed-plank timber trusses over stone abutments",
        "rules": ["Repeat the crossed plank grid along the span",
                  "Terminate the lattice at lower and upper chords or portal posts",
                  "Carry floorbeams across the crossing between the two trusses",
                  "Protect the timber with a shingled gable roof and vented siding"],
        "load_path": ["deck boards", "floorbeams", "lattice trusses", "bearing sills", "stone abutments"],
    },
    "catalan-cooperative-cellar": {
        "name": "Catalan Modernista cooperative cellar", "orders": [],
        "system": "Repeated parabolic brick diaphragm arches over a clear nave",
        "rules": ["Increase length by adding transverse arches",
                  "Land arch feet on brick buttress piers",
                  "Keep the handling aisle clear between end doors",
                  "Put recessed lights high in the walls between frames"],
        "load_path": ["clay roof tiles", "rafters and purlins", "brick diaphragms", "buttress piers", "stone plinth"],
    },
    "icelandic-turf-farm": {
        "name": "Icelandic turf farm", "orders": [],
        "system": "Joined timber gables on shared stone walls under turf",
        "rules": ["Add narrow parallel gabled rooms as the farm widens",
                  "Lay turf over timber decking and paired rafters",
                  "Seat roof valleys on shared walls with a cross passage",
                  "Present timber gables to the front and stone to the rear"],
        "load_path": ["turf", "decking", "paired rafters", "wall plates", "stone walls", "footings"],
    },
    "bernese-timber-chalet": {
        "name": "Bernese timber chalet", "orders": [],
        "system": "Coursed softwood walls on a granite socle beneath a projecting gable",
        "rules": ["Raise the timber walls clear of the ground on a stone socle",
                  "Repeat narrow window bays as the footprint grows",
                  "Keep the braced front gallery inside the roof drip line",
                  "Run the ridge along the building and repeat paired rafters"],
        "load_path": ["slate courses", "rafters", "ridge and purlins", "cross frames", "timber walls", "granite socle"],
    },
    "english-tithe-barn": {
        "name": "English aisled tithe barn", "orders": [],
        "system": "Oak arcade frames inside an uninterrupted steep roof",
        "rules": ["Add transverse frames along the ridge instead of stretching bays",
                  "Keep a central threshing bay with opposing wagon doors",
                  "Support the inner roof on two rows of oak arcade posts",
                  "Raise the wall boarding above a stone plinth"],
        "load_path": ["tile courses", "purlins", "principal rafters", "arcade posts", "stone pads"],
    },
    "new-orleans-shotgun": {
        "name": "New Orleans single shotgun", "orders": [],
        "system": "Raised weatherboard house with rooms in single file behind a gabled street porch",
        "rules": ["Lengthen the house by repeating rooms, not widening the front",
                  "Align door openings through successive rooms without a separate hall",
                  "Give each room a pair of side lights and raise the floor on brick piers"],
        "load_path": ["slate roof", "rafters", "wall plates and porch posts", "deck framing", "brick piers"],
    },
    "ottoman-courtyard-han": {
        "name": "Ottoman courtyard han", "orders": [],
        "system": "Inward-facing masonry lodging wings with flat timber roofs",
        "rules": ["Keep the central court open to the sky", "Align the street gate with a courtyard bay",
                  "Repeat arched cells along each wing", "Run the roof joists across the shallow wings"],
        "load_path": ["roof panels", "joists", "arcades and perimeter walls", "base"],
    },
    "new-england-saltbox": {
        "name": "New England saltbox", "orders": [],
        "system": "Clapboard timber house with a rear lean-to under a continuous catslide roof",
        "rules": ["Keep two street storeys and one rear storey",
                  "Use the same pitch for both slopes; extend the rear run to the lower eave",
                  "Stack sash windows in an odd number of narrow bays around the entry",
                  "Leave a roof opening for the ridge chimney"],
        "load_path": ["roof", "gable and bearing walls", "plinth"],
    },
    "streamline-moderne": {
        "name": "Streamline Moderne passenger terminal", "orders": [],
        "system": "Concrete decks with rounded corners and ribbon glazing",
        "rules": ["Repeat compact bays around centered entrances",
                  "Carry continuous horizontal bands around radiused corners",
                  "Keep the roof flat and add levels rather than stretching windows"],
        "load_path": ["decks", "piers", "base"],
    },
    "venetian-gothic": {
        "name": "Venetian Gothic palazzo", "orders": [],
        "system": "Stacked limestone arcades in front of a recessed brick enclosure",
        "rules": ["Keep an odd number of canal bays for a centered water gate",
                  "Add bays rather than exceed a three-metre arcade module",
                  "Align the piers and capitals of the two arcade tiers",
                  "Recess the piano nobile windows behind the upper loggia"],
        "load_path": ["spandrels", "voussoirs", "capitals", "piers", "plinth"],
    },
    "timber-lattice-court": {
        "name": "Timber lattice shade court", "orders": [],
        "system": "Open louvers over independent post-and-beam bays",
        "rules": ["Seat posts on individual pads", "Splice headers over posts",
                  "Seat transverse joists on paired headers", "Support louvers at ends and midspan"],
        "load_path": ["louvers", "joists", "headers", "posts", "pads"],
    },
    "corbelled-waystation-gallery": {
        "name": "Corbelled waystation", "orders": [],
        "system": "Paired stepped stone walls under capstones",
        "rules": ["Step courses inward by 100 mm", "Keep capstone clear spans within 1.1 m",
                  "Bridge each internal joint by at least 150 mm on both sides",
                  "Seat capstones on both walls"],
        "load_path": ["capstones", "corbel courses", "walls", "foundations"],
    },
    "marsh-boardwalk-timber": {
        "name": "Timber marsh boardwalk", "orders": [],
        "system": "Gapped transverse boards over segmented longitudinal timbers",
        "rules": ["Seat each post on its own pad", "Carry crossheads on paired posts",
                  "Splice stringers over crossheads", "Add a middle stringer on wide decks"],
        "load_path": ["deck boards", "stringers", "crossheads", "posts", "pads"],
    },
    "precast-market-grid": {
        "name": "Precast market hall", "orders": [],
        "system": "Precast planks on girders and paired rows of piers",
        "rules": ["Limit girder bay length", "Seat each girder end on a pier",
                  "Seat each plank near both ends", "Use repeatable plank widths"],
        "load_path": ["roof planks", "girders", "piers", "foundation pads"],
    },
    "municipal-industrial-brick": {
        "name": "Municipal brick pump house", "orders": [],
        "system": "English-bond bearing walls under a timber deck",
        "rules": ["Alternate headers and stretchers", "Seat lintels on both jambs",
                  "Lay the deck on joists crossing paired wall plates"],
        "load_path": ["deck", "joists", "plates", "brick walls", "footings"],
    },
    "railway-platform-timber": {
        "name": "Railway platform canopy", "orders": [],
        "system": "Repeated paired timber frames under a tiled shed roof",
        "rules": ["Every post bears on a pad", "Ties span between paired posts",
                  "Purlins splice over ties", "Tiles are cut from handheld stock"],
        "load_path": ["tiles", "rafters", "purlins", "ties", "posts", "pads"],
    },
    "timber-framing": {
        "name": "Half-timbered house framing", "orders": [],
        "system": "Braced post-and-beam bays with limewashed infill",
        "rules": ["Openings sit between posts below continuous plates", "Gables close the roof ends",
                  "Upper floors project on joists and leave a stairwell"],
        "load_path": ["pitched roof", "top plate", "braced posts", "plinth"],
    },
    "greek-doric": {
        "name": "Greek Doric stonework", "orders": ["doric"],
        "system": "Stone post-and-lintel order with timber and tile roof",
        "rules": ["Shaft meets the stylobate without an individual base", "20 concave shaft flutes with taper and entasis",
                  "Annuli, spreading echinus and square abacus", "Triglyph rhythm over supports and between columns"],
        "load_path": ["roof framing", "entablature", "abacus and echinus", "column shaft", "stylobate and foundation"],
    },
    "greek-ionic": {
        "name": "Greek Ionic stonework", "orders": ["ionic"],
        "system": "Slender stone post-and-lintel order with moulded bases and scroll capitals",
        "rules": ["24 concave shaft flutes separated by fillets", "Torus and scotia base profiles",
                  "Opposed spiral volutes and a thin abacus", "Three advancing architrave fasciae and continuous frieze"],
        "load_path": ["roof framing", "entablature", "abacus and capital cushion", "shaft", "moulded base", "foundation"],
    },
    "roman-masonry": {
        "name": "Roman masonry and vaults", "orders": [],
        "system": "Arches, annular seating, groin vaults and domed chambers",
        "rules": ["Arcade tiers align with their piers", "Seat courses follow radial or elliptical sectors",
                  "Domes retain a hollow interior and continuous bearing ring", "Groin-vault hall has corner supports",
                  "Walls are coursed ashlars, not monolithic slabs"],
        "load_path": ["vault or arch", "springing and bearing", "ashlar courses", "foundation"],
    },
    "ashlar-masonry": {
        "name": "Human-scale ashlar masonry", "orders": [],
        "system": "Coursed stone blocks in running bond; openings are voids closed by lintels",
        "rules": ["Walls are stacked courses of lift-able stones, not one slab",
                  "Vertical joints stagger between courses",
                  "A doorway is the void left in the bond, spanned by a lintel stone",
                  "A stone is about one cubit high and two cubits long"],
        "load_path": ["lintel or arch", "ashlar courses", "foundation"],
    },
    "classical-revival": {
        "name": "Roman and later classical orders", "orders": ["tuscan", "corinthian", "composite"],
        "system": "Reusable classical orders also used by Renaissance and later architects",
        "rules": ["Tuscan shafts remain unfluted", "Corinthian bell carries shaped foliage",
                  "Composite capitals combine foliage and volutes", "Members retain a continuous column stack"],
        "load_path": ["entablature", "capital", "shaft", "base", "foundation"],
    },
    "gothic-masonry": {
        "name": "Gothic ribbed construction", "orders": [],
        "system": "Pointed vault ribs, clustered piers and flying buttresses",
        "rules": ["Ribs follow the nave and choir bays", "Flying arches land on external buttress piers",
                  "Pointed portals remain open", "Roof inspection preserves the complete export scene"],
        "load_path": ["vault ribs and webs", "clustered piers and flying buttresses", "buttress piers", "foundation"],
    },
    "rainbell-catchments": {
        "name": "Rainwright catchments", "orders": [],
        "system": "Inward-folded ceramic roofs on fired pipe rings and timber knees",
        "rules": ["Fold the roof down to an open throat", "Share valley edges between adjacent petals",
                  "Seat courses of hollow pipe under every intake", "Spill into an open basin or a falling ceramic race",
                  "Keep the processional route or the gravity channel clear"],
        "load_path": ["glazed tiles", "laminated ribs", "branching timber and leader", "landing and piers"],
    },
    "celestial-court": {
        "name": "Celestial instrument court", "orders": [],
        "system": "An original fantasy order: a stone meridian on an arcaded bridge",
        "rules": ["Keep a central bay on the gate axis", "Land the rim on a flat saddle",
                  "Pair the trunnions at the wheel's equator", "Close every orbit with matching radial cuts"],
        "load_path": ["meridian", "saddle and trunnions", "arcade and lantern towers", "foundation"],
    },
    "norman-masonry": {
        "name": "Norman castle masonry", "orders": [],
        "system": "Thick walls of ashlar facing over a rubble core, round arches, battered plinths",
        "rules": ["A keep is entered at the first floor, by an external stair or forebuilding",
                  "The plinth spreads toward its foot",
                  "Shallow pilasters and clasping corner turrets stiffen the wall",
                  "Roofs sit below the wall-walk either side of a spine wall",
                  "Merlons cover a standing defender; curtain towers are rectangular until about 1200"],
        "load_path": ["roof and floors", "spine wall and outer walls", "battered plinth", "foundation"],
    },
    "egyptian-trabeated": {
        "name": "Egyptian trabeated stonework", "orders": [],
        "system": "Stone beams on plant-form columns under flat slab roofs; battered pylons and walls",
        "rules": ["No arch: every span is a single stone beam or slab",
                  "Slab span sets the column spacing",
                  "Pylon towers and outer walls lean inward as they rise",
                  "A taller nave is lit by a clerestory of stone grilles",
                  "Roofs fall and floors rise from pylon to sanctuary"],
        "load_path": ["roof slabs", "architraves", "abacus and capital", "column drums", "foundation"],
    },
    "mesoamerican-terraced": {
        "name": "Mesoamerican terraced platforms", "orders": [],
        "system": "Cut-stone facing over a rubble and earth core, raised in receding terraces",
        "rules": ["Every terrace stands inside the one below",
                  "Openings are lintelled; there is no true arch",
                  "Talud-tablero: a sloping talud under a framed vertical panel",
                  "A radial pyramid counts the year: four stairs of 91 steps and the platform",
                  "The stair arrives at the temple floor between sloping balustrades"],
        "load_path": ["temple", "summit platform", "terrace facings and core", "ground"],
    },
    "japanese-timber": {
        "name": "Japanese timber pagoda framing", "orders": [],
        "system": "Post-and-beam frame with bracket sets and deep eaves around a free central pillar",
        "rules": ["An odd number of storeys, each narrower than the one below",
                  "Each storey is a three-bay ring of twelve posts tied at the head",
                  "Bracket arms step outward to carry eaves nearly as deep as the body is wide",
                  "Upper storeys stand on beams laid across the frame below",
                  "The central pillar is independent of the floors and carries only the finial"],
        "load_path": ["tile and rafters", "eave purlin and bracket arms", "posts", "cross beams and struts", "stone podium"],
    },
    "chinese-timber": {
        "name": "Chinese timber hall framing",
        "orders": [],
        "system": "Post-and-beam hall on a stone terrace, with bracket sets (dougong) carrying deep tiled eaves",
        "rules": ["Bays are odd in number and shorten outward from a widest middle bay",
                  "An eave column stands no higher than its bay is wide",
                  "A bracket set steps out three doukou at a jump, and every set under an eave steps out alike",
                  "The roof steepens at every purlin step toward the ridge (jujia)",
                  "A corner shoots three doukou out and lifts four; an owl-tail bites each end of the ridge"],
        "load_path": ["tiles and rafters", "eave and frame purlins", "bracket sets and cross-beams",
                      "columns", "stone terrace"],
    },
    "dravidian-tiered": {
        "name": "Dravidian tiered temple towers",
        "orders": [],
        "system": "A stack of talas (storeys), each roofed by a prastara that carries a hara of miniature shrines",
        "rules": ["Every tala stands inside the one below it and is lower than it, giving the tower its concave profile",
                  "The summit of a gopuram is about a third of its base",
                  "Each prastara carries a hara: kutas at the corners, shalas along the sides, panjaras between",
                  "Kudu arches run along every eave, and pilasters march at even spacing along every face",
                  "A gopuram is a gate: its passage runs open through the stone base; kalasas crown every tower"],
        "load_path": ["crown and kalasa", "hara and prastara of each tala", "pilastered tala wall",
                      "stone base or sanctum", "moulded plinth"],
    },
    "nordic-stave": {
        "name": "Nordic stave timber framing",
        "orders": [],
        "system": "Load-bearing vertical pine staves on a stone foundation sill under steep shingled roofs and an encircling svalgang gallery",
        "rules": ["Every timber stave stands on the stone foundation sill, clear of bare earth",
                  "Shingled roof slopes hold a steep snow-shedding Nordic pitch",
                  "Raised-nave churches tier cleanly from svalgang gallery to aisle to nave to takrytter spire",
                  "Dragon-head finials and pierced ridge crests crown the gable peaks symmetrically",
                  "Choir and semicircular apse project east of the nave; lofts cantilever their upper gallery over the ground floor"],
        "load_path": ["wood shingles and ridge turret", "wall plates and scissor braces", "vertical pine staves",
                      "oak ground sills", "granite foundation sill"],
    },
    "sudano-sahelian": {
        "name": "Djenné earthen mosque building",
        "region": "Djenné, Mali (West Africa)",
        "period": "Early 20th century; present Great Mosque completed in 1907",
        "orders": [],
        "system": "Mud-brick walls and piers on a raised platform, with palm timbers under a flat earth roof",
        "rules": ["An open courtyard precedes the roofed, pillared prayer hall",
                  "Three battered towers mark the qibla facade, with the middle tower highest",
                  "Engaged buttresses taper toward their heads",
                  "Embedded palm toron project in rows for renewing the earthen plaster"],
        "load_path": ["earthen roof", "palm joists and beams", "earthen walls and piers", "raised platform"],
    },
    "imperial-inka": {
        "name": "Imperial Inka kancha",
        "region": "Cusco region, central Andes (Peru)",
        "period": "Imperial Inka, 15th to early 16th century",
        "orders": [],
        "system": "Fitted stone walls and steep roofs around an enclosed courtyard",
        "rules": ["Independent rectangular halls open inward to a shared courtyard",
                  "Door jambs incline toward narrow heads under stone lintels",
                  "Dry-fitted stone blocks share matching polygonal joints",
                  "Paired timber rafters form steep gables without covering the court"],
        "load_path": ["thatch", "timber rafters and ties", "fitted stone walls and gables", "ground"],
    },
    "angkor-temple-mountain": {
        "name": "Angkor Khmer temple-mountain",
        "region": "Angkor, Cambodia (mainland Southeast Asia)",
        "period": "12th century, Angkor Wat period of the Khmer Empire",
        "orders": [],
        "system": "Sandstone sanctuaries, corbelled galleries, and faced laterite platforms",
        "rules": ["Three elevated terraces recede toward the summit",
                  "Axial stairs climb each terrace",
                  "One central sanctuary tower rises above four corner towers",
                  "Gallery roofs close with overlapping stone courses stepped inward beneath a ridge"],
        "load_path": ["sandstone crowns and gallery ridges", "tower walls and gallery pier lines",
                      "sandstone terrace paving and laterite cores", "ground"],
    },
    "swahili-stone-house": {
        "name": "Swahili Coast stone house", "region": "Lamu, Kenya (Swahili Coast)",
        "period": "18th–19th-century Swahili domestic tradition", "orders": [],
        "system": "Coral-rag masonry around open courts, with timber joists and flat lime decks",
        "rules": ["Narrow street plots extend back through one or more open courts",
                  "A carved entrance and baraza benches address the street",
                  "An offset inner opening screens the domestic rooms from the street",
                  "Flat decks span only the enclosed room ranges; the courts remain open"],
        "load_path": ["lime roof decks", "timber joists", "coral-limestone walls", "ground"],
    },
    "minangkabau-timber": {
        "name": "Minangkabau Rumah Gadang", "region": "West Sumatra, Indonesia",
        "period": "Traditional Minangkabau communal houses", "orders": [],
        "system": "Raised timber bents on padstones with a swept gonjong roof",
        "rules": ["Padstones seat the timber posts above ground",
                  "Lengthwise girders carry a raised floor and leave an open undercroft",
                  "In these modeled variants the Bodi Caniago floor stays level and the Koto Piliang plan has paired raised anjuang",
                  "Swept ridge pairs rise to pointed gonjong tips"],
        "load_path": ["palm-fiber covering", "curved timber rafters", "timber bents", "stone pads", "ground"],
    },
    "chacoan-sandstone": {
        "name": "Chacoan great house", "region": "Chaco Canyon, New Mexico, United States",
        "period": "Ancestral Pueblo Chacoan great houses, 9th–12th centuries", "orders": [],
        "system": "Coursed sandstone room ranges with flat timber-and-earth roofs and recessed round kivas",
        "rules": ["Plaza-facing room ranges recede in tiers from a broad open court",
                  "Sandstone courses wrap the curved rear of the modeled house",
                  "Timber vigas span beneath flat earthen terrace decks",
                  "Open cutaways reveal recessed kiva floors, radial stone linings and low benches"],
        "load_path": ["earthen roof decks", "timber vigas", "sandstone room walls", "ground"],
    },
    "byzantine-cross-in-square": {
        "name": "Middle Byzantine cross-in-square church", "region": "Constantinople, Macedonia and Greece",
        "period": "9th–12th centuries", "orders": [],
        "system": "Banded brick and ashlar walls around a nine-bay naos, with a pendentive dome",
        "rules": ["Four great arches define the central square",
                  "Four pendentives transition from the square to a circular drum",
                  "The drum has evenly spaced arched lights",
                  "Raised roofs over the four arms make the cross legible above the corner bays",
                  "The narthex opens into the naos through a triple arcade"],
        "load_path": ["dome", "drum", "pendentives and great arches", "columns or piers", "ground"],
    },
    "kalinga-rekha-deul": {
        "name": "Kalinga rekha deul", "region": "Odisha (Kalinga), eastern India",
        "period": "7th–13th centuries", "orders": [],
        "system": "Two ratha-planned towers on one axis over a stepped platform: a curvilinear sanctuary and a lower porch",
        "rules": ["Every face is cut into ratha bands from the corners to the central raha",
                  "The sanctuary tower curves inward through its bhumis, each marked by corner bhumi-amla discs",
                  "A ribbed amalaka, wider than the tower's top, carries the finial on the axis",
                  "The porch stands west of the sanctuary, wider than it and lower than its tower",
                  "The porch roof rises in diminishing tiers, or runs in two slopes with a clerestory"],
        "load_path": ["kalasa", "amalaka", "gandi courses", "bada and cella walls", "pista platform", "ground"],
    },
    "andalusi-hypostyle-mosque": {
        "name": "Andalusi hypostyle mosque", "region": "al-Andalus and the Maghrib",
        "period": "8th–10th centuries, the mosque of Cordoba and its extensions", "orders": [],
        "system": "Two tiers of arches over a forest of reused columns, a walled court and a square minaret",
        "rules": ["Every bay rises in two tiers: a horseshoe arch below, a pier, a semicircular arch above",
                  "Every arch alternates its voussoirs, red brick with pale stone",
                  "The nave of the mihrab is the widest, and the mihrab stands on its axis at the qibla wall",
                  "The court lies open before the hall, ringed by a gallery of alternating posts and columns",
                  "The hall is roofed in timber, and a square minaret rises over a corner of the court"],
        "load_path": ["poplar planks", "oak beams", "semicircular arches on piers", "horseshoe arches on reused columns", "paving", "ground"],
    },
    "ottoman-imperial-mosque": {
        "name": "Ottoman imperial mosque", "region": "Anatolia and Rumelia",
        "period": "16th–17th centuries, the classical age", "orders": [],
        "system": "One great lead dome over four piers, Turkish triangles to the drum, an arcaded court and pencil minarets",
        "rules": ["Four piers carry four arches; Turkish triangles corbel the square to the drum",
                  "The great dome covers the square, its drum lights evenly spaced",
                  "Round minarets rise taller than the dome, a serefe at every level, conical lead caps",
                  "The court keeps its ablution fountain, the imperial court arcaded round it",
                  "The mihrab stands on the qibla axis with the minbar beside it"],
        "load_path": ["lead domes", "drum and Turkish triangles", "great arches", "piers", "paving", "ground"],
    },
    "brutalist-concrete": {
        "name": "Brutalism Studio", "region": "International postwar architecture",
        "period": "Mid-20th-century New Brutalism and subsequent concrete Brutalisms", "orders": [],
        "system": "Exposed cast members, deep reveals and public voids; one studio interpretation of Brutalism",
        "rules": ["Reserve circulation and gathering space before placing the solid masses",
                  "Seat major slabs and beams on explicitly expressed supports",
                  "Repeat datums with a cadence appropriate to the program",
                  "Contrast concrete structure with recessed infill rather than imitating another substrate"],
        "load_path": ["roof or deck", "girder, wall or bearing seat", "pier or wall", "ground"],
    },
    "mesopotamian-ziggurat": {
        "name": "Mesopotamian ziggurat", "region": "Southern Mesopotamia (Ur, Uruk, Babylon; modern Iraq)",
        "period": "Ur III to Neo-Babylonian, about 2100–550 BCE", "orders": [],
        "system": "A solid sun-dried brick massif in a jacket of baked brick, climbed by open stairs",
        "rules": ["Each stage stands on the one below and inside its edge",
                  "Every face leans inward and is ribbed with shallow buttresses",
                  "The only ascent is by open stairs on the front, which meet at a gate",
                  "The one room is the shrine on the highest stage",
                  "The mass is solid; there is no interior"],
        "load_path": ["summit shrine", "baked-brick facing and sun-dried brick core, stage by stage", "ground"],
    },
    "buddhist-stupa": {
        "name": "Buddhist stupa", "region": "Central India (Sanchi) and Sri Lanka (Anuradhapura)",
        "period": "Maurya to Satavahana, 3rd–1st century BCE, and the Anuradhapura period", "orders": [],
        "system": "A solid brick mound faced in stone or lime plaster, on a round drum inside a railed path",
        "rules": ["The mound is solid; nothing is entered and nothing is spanned",
                  "A clear path circles the mound between the drum and the railing",
                  "A gateway stands on each of the four cardinal axes, and all four are alike",
                  "The dome sits on a round drum and is narrower than it",
                  "A square harmika, a mast and diminishing parasols stand on the dome's axis"],
        "load_path": ["parasols and mast", "harmika", "dome facing and brick core", "terrace drum", "ground"],
    },
    "muscovite-church": {
        "name": "Muscovite masonry church", "region": "Muscovy (Moscow, Vladimir and the Russian north)",
        "period": "Late 15th to 17th centuries", "orders": [],
        "system": "A white-stone cube on a podium, with gabled wall bays, eastern apses, and drums carrying "
                  "sheet-covered domes or a masonry tent",
        "rules": ["Each wall bay ends in a round zakomara or a keeled kokoshnik instead of a level eave",
                  "One or three half-round apses project from the east wall and stay below the eaves",
                  "Every dome springs from its own drum, and every drum stands on the vault or on the tent",
                  "A five-domed church sets one great drum over the centre and four equal lesser drums on the diagonals",
                  "A tent-roofed church raises an octagon on the cube and narrows an eight-sided tent to one small drum",
                  "Every dome carries a cross on its axis"],
        "load_path": ["crosses and sheet-covered domes", "drums", "vault deck or octagon and tent",
                      "interior piers and cube walls", "podium", "ground"],
    },
    "zimbabwe-dry-stone": {
        "name": "Great Zimbabwe dry-stone enclosure",
        "region": "Great Zimbabwe, Masvingo (Zimbabwe plateau, southern Africa)",
        "period": "Shona state of Great Zimbabwe, about 1100–1450 CE", "orders": [],
        "system": "Coursed granite laid dry in two battered faces over a packed core, on a closed curving plan",
        "rules": ["Granite blocks are laid dry in level courses; no mortar is used anywhere",
                  "A wall follows one continuous curve, with no straight run and no corner",
                  "Walls are battered: wide at the foot and narrower at the head",
                  "A solid conical tower stands free inside the enclosure",
                  "A decorated band and upright monoliths crown the highest stretch of the outer wall"],
        "load_path": ["decorated band and monoliths", "coursed granite faces and packed core", "ground"],
    },
    "lalibela-rock-hewn": {
        "name": "Lalibela rock-hewn church", "region": "Lalibela, Lasta, Amhara highlands (Ethiopia)",
        "period": "Zagwe dynasty, traditionally the reign of King Lalibela, about 1200 CE", "orders": [],
        "system": "A monolithic church freed from living volcanic rock by a surrounding trench and hollowed in place",
        "rules": ["The church stands wholly inside its pit with a clear trench on every side",
                  "The roof is the old ground surface: level with the surrounding rock, never above it",
                  "A stepped plinth, banded Aksumite walls, pillars and roof are one stone with the pit floor",
                  "The plan is a Greek cross of four equal arms, or a rectangle ringed by an unbroken colonnade",
                  "The only approach descends by a rock-cut stair or tunnel from the ground to the pit floor"],
        "load_path": ["rock roof", "hewn walls, pillars and colonnade piers", "stepped plinth",
                      "bedrock of the pit floor"],
    },
    "artdeco-setback": {
        "name": "Art Deco setback skyscraper",
        "region": "New York City and North American cities that adopted its zoning",
        "period": "Under the 1916 Zoning Resolution, about 1923–1940", "orders": [],
        "system": "Stone cladding piers on a concealed iron frame, with recessed terracotta spandrels and glass, "
                  "massed under a sky-exposure plane",
        "rules": ["The base fills the lot up to the street-wall height",
                  "Above the street wall every mass stays under a plane that leans in one metre for every four of rise",
                  "A tower covering no more than a quarter of the lot rises free of the plane",
                  "Unbroken piers run the full height of each tier, with spandrels and glazing recessed between them",
                  "The crown narrows tier by tier to a finial"],
        "load_path": ["crown", "shaft cap", "cladding piers", "iron frame columns", "granite podium", "ground"],
    },
    "geodesic-lattice": {
        "name": "Geodesic lattice dome", "region": "International; first built in the United States and Canada",
        "period": "Mid-20th century, from Fuller's 1954 patent to Expo 67", "orders": [],
        "system": "Straight struts pinned at hubs on one sphere, from a subdivided icosahedron, on a round plinth",
        "rules": ["Every hub of a layer lies on one sphere",
                  "Every member is a straight strut between two hubs, and every opening is a triangle",
                  "Hubs inside the cut edge gather five or six struts; the five-strut hubs are the icosahedron's corners",
                  "A frequency fixes a few strut lengths, and those lengths build the whole shell",
                  "The sphere is cut by a level plane and every hub on the cut edge is carried to the ground"],
        "load_path": ["skin panels", "lattice struts and hubs", "legs under the cut edge", "footings and floor",
                      "ground"],
    },
    "tibetan-fortress-palace": {
        "name": "Tibetan fortress-palace",
        "region": "Tibetan Plateau and the eastern Himalaya (Lhasa, Shigatse, Bhutan)",
        "period": "17th century, the Potala Palace and the Bhutanese dzongs", "orders": [],
        "system": "Battered whitewashed stone masses on a faced base, with flat earth roofs and gilded roof crowns",
        "rules": ["Every wall leans inward, so each block is narrower at its head than at its foot",
                  "The lowest storey is blind and the windows grow larger toward the roof",
                  "Each window sits under a timber lintel in a black surround wider at the sill than the head",
                  "The block of highest rank is red, rises above the white wings, and carries a dark tamarisk "
                  "frieze directly under its parapet",
                  "A broad stair climbs a faced base to the single entrance"],
        "load_path": ["gilded roof crowns", "flat earth roofs", "battered stone walls", "faced base and fill",
                      "ground"],
    },
    "mughal-garden-tomb": {
        "name": "Mughal garden tomb", "region": "North India (Agra and Delhi)",
        "period": "Mughal Empire, about 1560–1650", "orders": [],
        "system": "Cut-stone facing and pointed voussoir arches on a brick-cored plinth, with a drum and dome "
                  "over the centre",
        "rules": ["The plan is one figure turned four times about the vertical axis",
                  "A square tomb with cut corners stands on a broad square plinth, inside its edge",
                  "On each face a framed portal rises above the wall head and holds a pointed iwan",
                  "A drum lifts the dome over the centre of the plan, and the finial is the highest point",
                  "Chhatris, and minarets where there are any, stand at the four diagonals below the dome"],
        "load_path": ["finial and dome", "drum", "roof deck and eight chamber piers",
                      "plinth paving and brick core", "ground"],
    },
}
HISTORIC_TRADITIONS = {
    "english-hammerbeam-hall": TRADITIONS["english-hammerbeam-hall"],
    "romanesque-barrel-chapel": TRADITIONS["romanesque-barrel-chapel"],
    "roman-brick-insula": TRADITIONS["roman-brick-insula"],
    "roman-courtyard-horreum": TRADITIONS["roman-courtyard-horreum"],
    "alsatian-timber-market-hall": TRADITIONS["alsatian-timber-market-hall"],
    "shaker-round-stone-barn": TRADITIONS["shaker-round-stone-barn"],
    "soho-cast-iron-loft": TRADITIONS["soho-cast-iron-loft"],
    "belfast-bowstring-hangar": {
        "name": "Belfast timber bowstring hangar", "orders": [],
        "system": "Circular timber bows and triangulated webs above a continuous horizontal tie",
        "rules": ["Add web panels as span increases", "Repeat transverse trusses as depth increases",
                  "Support each truss on perimeter piers, leaving the floor free of columns"],
        "load_path": ["metal roof", "purlins", "bowstring trusses", "brick piers", "footings"],
    },
    "new-orleans-shotgun": {
        "name": "New Orleans single shotgun", "orders": [],
        "system": "Raised weatherboard house with rooms in single file behind a gabled street porch",
        "rules": ["Lengthen the house by repeating rooms, not widening the front",
                  "Align door openings through successive rooms without a separate hall",
                  "Give each room a pair of side lights and raise the floor on brick piers"],
        "load_path": ["slate roof", "rafters", "wall plates and porch posts", "deck framing", "brick piers"],
    },
    "venetian-gothic": {
        "name": "Venetian Gothic palazzo", "orders": [],
        "system": "Stacked limestone arcades in front of a recessed brick enclosure",
        "rules": ["Keep an odd number of canal bays for a centered water gate",
                  "Add bays rather than exceed a three-metre arcade module",
                  "Align the piers and capitals of the two arcade tiers",
                  "Recess the piano nobile windows behind the upper loggia"],
        "load_path": ["spandrels", "voussoirs", "capitals", "piers", "plinth"],
    },"castle": "norman-masonry", "fantasy": "celestial-court", "rainwright": "rainbell-catchments", "egyptian": "egyptian-trabeated",
                       "mesoamerican": "mesoamerican-terraced", "pagoda": "japanese-timber",
                       "chinese": "chinese-timber", "dravidian": "dravidian-tiered",
                       "stave": "nordic-stave", "sahelian": "sudano-sahelian", "inka": "imperial-inka",
                       "khmer": "angkor-temple-mountain", "swahili": "swahili-stone-house",
                       "minangkabau": "minangkabau-timber", "chacoan": "chacoan-sandstone",
                       "brutalist": "brutalist-concrete", "byzantine": "byzantine-cross-in-square",
                       "kalinga": "kalinga-rekha-deul", "andalusi": "andalusi-hypostyle-mosque",
                       "ottoman": "ottoman-imperial-mosque",
                       "mesopotamian": "mesopotamian-ziggurat", "stupa": "buddhist-stupa",
                       "muscovite": "muscovite-church", "zimbabwe": "zimbabwe-dry-stone",
                       "lalibela": "lalibela-rock-hewn", "artdeco": "artdeco-setback",
                       "geodesic": "geodesic-lattice", "tibetan": "tibetan-fortress-palace",
                       "mughal": "mughal-garden-tomb", "railway": "railway-platform-timber",
                       "pumphouse": "municipal-industrial-brick", "precast": "precast-market-grid",
                       "boardwalk": "marsh-boardwalk-timber", "corbel": "corbelled-waystation-gallery",
                       "latticecourt": "timber-lattice-court", "venetian": "venetian-gothic", "streamline": "streamline-moderne",
                       "saltbox": "new-england-saltbox", "caravanserai": "ottoman-courtyard-han",
                       "shotgun": "new-orleans-shotgun", "tithebarn": "english-tithe-barn",
                       "chalet": "bernese-timber-chalet", "turfhouse": "icelandic-turf-farm",
                       "catalancellar": "catalan-cooperative-cellar",
                       "coveredbridge": "town-lattice-covered-bridge",
                       "iban": "iban-longhouse", "lighthouse": "masonry-coastal-lighthouse",
                       "belfast": "belfast-bowstring-hangar", "castiron": "soho-cast-iron-loft",
                       "roundbarn": "shaker-round-stone-barn",
                       "alsatian": "alsatian-timber-market-hall", "horreum": "roman-courtyard-horreum",
                       "insula": "roman-brick-insula", "romanesque": "romanesque-barrel-chapel",
                       "hammerhall": "english-hammerbeam-hall"}


def craft_catalog():
    return {"schema_version": "blockn.craft/v1", "traditions": deepcopy(TRADITIONS),
        "scope": "Architectural geometry and construction conventions; not a structural capacity calculation",
        "sources": ["https://www.metmuseum.org/essays/architecture-in-ancient-greece",
                    "https://penelope.uchicago.edu/Thayer/E/Roman/Texts/Vitruvius/3%2A.html",
                    "https://penelope.uchicago.edu/Thayer/E/Roman/Texts/Vitruvius/4%2A.html",
                    "https://www.english-heritage.org.uk/learn/story-of-england/medieval/architecture/",
                    "https://whc.unesco.org/en/list/87/", "https://whc.unesco.org/en/list/414/",
                    "https://whc.unesco.org/en/list/483/", "https://whc.unesco.org/en/list/660/",
                    "https://whc.unesco.org/en/list/439/", "https://whc.unesco.org/en/list/250/",
                    "https://whc.unesco.org/en/list/116/", "https://whc.unesco.org/en/list/273/",
                    "https://whc.unesco.org/en/list/668/", "https://whc.unesco.org/en/list/1055/",
                    "https://doi.org/10.1080/1363981042000263480",
                    "https://www.nps.gov/chcu/planyourvisit/pueblo-bonito.htm",
                    "https://www.architectural-review.com/archive/reputations/the-new-brutalism-by-reyner-banham",
                    "https://www.fondationlecorbusier.fr/en/work-architecture/achievements-unite-dhabitation-marseille-france-1945-1952/",
                    "https://www.archdaily.com/117442/ad-classics-boston-city-hall-kallmann-mckinnell-knowles",
                    "https://www.sescsp.org.br/unidades/pompeia/",
                    "https://whc.unesco.org/en/list/1481/", "https://whc.unesco.org/en/list/524/",
                    "https://whc.unesco.org/en/list/200/", "https://whc.unesco.org/en/list/545/",
                    "https://whc.unesco.org/en/list/634/", "https://whc.unesco.org/en/list/364/",
                    "https://whc.unesco.org/en/list/18/", "https://whc.unesco.org/en/list/707/",
                    "https://whc.unesco.org/en/list/252/", "https://whc.unesco.org/en/list/232/",
                    "https://patents.google.com/patent/US2682235A/en"]}


def _stage(placement):
    role, kind = placement.role, placement.kind
    if role == "bay.spandrel":
        return "04_spandrels"
    if role in {"bay.corbel", "bay.dentil"}:
        return "06_finish"
    if placement.parameters.get("construction") == "cast concrete" and role in {
            "living_deck", "gallery_deck", "sky_bridge", "bridge_seat", "transfer_girder", "portal_lintel"}:
        return "03_spanning_members"
    if kind in {"foundation", "slab"} or role == "podium":
        return "01_foundation"
    if kind in {"column", "pier", "wall"}:
        return "02_supports"
    # Timber houses tag their beams with the product. Historic beams carry the
    # architect id in the placement id. Other beams stay finishes.
    historic_member = bool(set(HISTORIC_TRADITIONS) & set(placement.id.split(".")))
    if kind in {"entablature", "arch", "bracket"} or "vault" in role or "buttress" in role or (
            kind == "beam" and (placement.parameters.get("product") == "timber-house" or historic_member)):
        return "03_spanning_members"
    if kind == "roof":
        return "04_roof"
    if kind in {"circulation", "seating", "platform"}:
        return "05_access"
    return "06_finish"


def construction_report(document, quality=None):
    groups = {}
    for p in document.placements:
        groups.setdefault(_stage(p), []).append(p.id)
    orders = sorted({str(p.parameters.get("order", "")).lower() for p in document.placements
                     if p.parameters.get("order")})
    product = document.request.product
    traditions = [key for key, value in TRADITIONS.items() if set(orders) & set(value["orders"])]
    roles = {p.role for p in document.placements}
    # Generic ribs also occur in Roman baths. Preserve product provenance in
    # composed IDs instead of assigning a historical tradition from one role.
    products = {product} | {token for p in document.placements for token in p.id.split(".")}
    if "timber-house" in products:
        traditions.append("timber-framing")
    if "gothic-cathedral" in products or {"nave_arcade", "flying_buttress"} <= roles:
        traditions.append("gothic-masonry")
    if products & {"classical-rotunda", "classical-baths", "classical-triumphal-arch",
                   "classical-aqueduct", "classical-theatre", "classical-amphitheatre",
                   "marble-run"} or roles & {"seating_tier", "channel_bed", "marble"}:
        traditions.append("roman-masonry")
    for token, tradition in HISTORIC_TRADITIONS.items():
        if token in products and tradition not in traditions:
            traditions.append(tradition)
    bay_orders = {p.parameters.get("tradition") for p in document.placements if p.role.startswith("bay.")}
    traditions.extend(sorted(bay_orders & TRADITIONS.keys()))
    masonry_units = Counter(str(p.parameters.get("unit", "")) for p in document.placements if p.parameters.get("unit"))
    if masonry_units.keys() & {"ashlar", "sill", "lintel", "jamb", "drum", "paving", "radial_ashlar"} or any(
            "ashlar" in str(p.parameters.get("construction", "")) for p in document.placements):
        if "ashlar-masonry" not in traditions:
            traditions.append("ashlar-masonry")
    checks = [] if quality is None else [c.to_dict() for c in quality.checks
                                        if c.code.startswith(("craft.", "classical.", "cathedral.", "timber.", "mesh.", "germancastles.",
                                                              *(f"{t}." for t in HISTORIC_TRADITIONS)))]
    courses = {int(p.parameters["course"]) for p in document.placements
               if isinstance(p.parameters.get("course"), int) or str(p.parameters.get("course", "")).isdigit()}
    physical = ((quality.metrics.get("physical") or {}) if quality is not None else {})
    works = {}
    if document.architect.id in {"castle", "germancastles", "fantasy"} or product in {"rainbell-keep", "rainbell-castle"}:
        from .castleworks import work_order
        works["castle_trades"] = work_order(document.placements)
    if document.architect.id == "rainwright":
        from .rainchecks import catchments
        from .rainkiln import mould_schedule
        works["catchments"] = catchments(document.placements)
        works["kiln"] = mould_schedule(document.placements)
        if product == "rainbell-aqueduct":
            from .rainrace import survey
            works["headrace"] = survey(document.placements)
    return {"schema_version": "blockn.construction/v1", "product": product, **works,
        "fingerprint": document.fingerprint(), "traditions": traditions, "orders": orders,
        "quality": None if quality is None else quality.status,
        "assembly_stages": [{"stage": stage, "count": len(ids), "primitive_ids": ids}
                            for stage, ids in sorted(groups.items())],
        "role_counts": dict(sorted(Counter(p.role for p in document.placements).items())),
        "materials": {
            "bill_of_materials": physical.get("bill_of_materials", {}),
            "total_mass_kg": physical.get("total_mass_kg"),
            "center_of_mass_m": physical.get("center_of_mass_m"),
            "footprint_area_m2": physical.get("footprint_area_m2"),
            "ground_bearing_pressure_kpa": physical.get("ground_bearing_pressure_kpa"),
            "max_member_utilisation": physical.get("max_member_utilisation"),
            "basis": "per-substance mass and volume from compiled meshes at one block unit per metre",
        },
        "masonry": {"stone_units": dict(sorted(masonry_units.items())),
                    "course_count": len(courses),
                    "bond": "running" if masonry_units else None},
        "checks": checks, "scope": "Geometry, member identity and bearing diagnostics",
        "not_evaluated": ["lateral stability and wind", "thrust lines in arches and vaults",
                          "tension and bending capacity", "foundations and soil",
                          "connections", "building-code compliance"]}


def order_checks(document, scene):
    """Measure actual shafts and require each ordered capital's defining parts.

    Bearings below are projected envelope/contact diagnostics. They do not
    infer compression stress, thrust lines, material strength or capacity.
    """
    from .quality import _check
    placements = document.placements
    shafts = [p for p in placements if p.role == "column_shaft"]
    if not shafts:
        return []
    meshes = {b.parameters.get("primitive_id"): b.mesh for b in scene.blocks}
    failures, profiles, bearings = [], [], []
    structural = [p for p in placements if p.role in {"architrave", "entablature", "drum", "bearing_ring"}]
    stacks = defaultdict(list)
    for shaft in shafts:
        host = shaft.parameters.get("host_id")
        key = host or (round(float(shaft.position[0]), 4), round(float(shaft.position[2]), 4))
        stacks[key].append(shaft)
    for stack in stacks.values():
        stack.sort(key=lambda item: item.position[1])
        top = stack[-1]
        order = str(top.parameters.get("order", document.request.variant)).lower()
        diameters = []
        for shaft in stack:
            item = meshes.get(shaft.id)
            if item is None:
                continue
            lo, hi = item.bounds
            diameters.append(max(hi[0]-lo[0], hi[2]-lo[2]))
        if not diameters:
            continue
        diameter = max(diameters)
        y0 = min(p.position[1] - p.dimensions[1] / 2 for p in stack)
        y1 = max(p.position[1] + p.dimensions[1] / 2 for p in stack)
        parts = [p for p in placements if p.kind == "column"
                 and abs(p.position[0]-top.position[0]) < diameter*1.35
                 and abs(p.position[2]-top.position[2]) < diameter*1.35
                 and y0 - diameter <= p.position[1] <= y1 + diameter]
        elements = {p.parameters.get("element") for p in parts}
        if order == "doric" and (elements & {"base", "base_lower", "base_upper", "base_scotia"}
                                 or not {"capital_echinus", "capital_abacus", "capital_annuli"} <= elements):
            failures.append(top.id)
        if order == "ionic" and (not {"base_lower", "base_upper", "base_scotia", "capital_volute", "capital_cushion", "capital_abacus"} <= elements
                                  or sum(p.parameters.get("element") == "capital_volute" for p in parts) < 4):
            failures.append(top.id)
        if order in {"doric", "ionic"}:
            stack_bottom = meshes.get(stack[0].id)
            stack_top = meshes.get(stack[-1].id)
            taper_ok = False
            if stack_bottom is not None and stack_top is not None:
                blo, bhi = stack_bottom.bounds
                tlo, thi = stack_top.bounds
                bcenter = (blo + bhi) / 2
                tcenter = (tlo + thi) / 2
                bottom = stack_bottom.vertices[np.abs(stack_bottom.vertices[:,1]-blo[1])<1e-7]
                top_ring = stack_top.vertices[np.abs(stack_top.vertices[:,1]-thi[1])<1e-7]
                if len(bottom) and len(top_ring):
                    br = np.max(np.linalg.norm(bottom[:,[0,2]]-bcenter[[0,2]],axis=1))
                    tr = np.max(np.linalg.norm(top_ring[:,[0,2]]-tcenter[[0,2]],axis=1))
                    taper_ok = tr < br * .99
            drum = stack_bottom
            flutes_ok = False
            if drum is not None:
                lo, hi = drum.bounds
                center = (lo + hi) / 2
                vertices = drum.vertices
                ys = np.unique(np.round(vertices[:,1],9))
                y = ys[np.argmin(abs(ys-center[1]))]
                ring = vertices[np.abs(vertices[:,1]-y)<1e-7]
                radii = np.linalg.norm(ring[:,[0,2]]-center[[0,2]],axis=1)
                radii = radii[radii > diameter*.25]
                flutes_ok = len(radii)>=20 and np.ptp(radii)>diameter*.012
            if not (flutes_ok and taper_ok):
                profiles.append(top.id)
        abaci = [p for p in parts if p.parameters.get("element") == "capital_abacus"]
        host = top.parameters.get("host_id")
        if host:
            capitals = [p for p in abaci if p.parameters.get("host_id") == host]
        else:
            capitals = [p for p in abaci
                        if abs(p.position[0]-top.position[0]) < diameter
                        and abs(p.position[2]-top.position[2]) < diameter]
        if capitals:
            clo = np.min([np.asarray(p.position)-np.asarray(p.dimensions)/2 for p in capitals], axis=0)
            chi = np.max([np.asarray(p.position)+np.asarray(p.dimensions)/2 for p in capitals], axis=0)
            supporting=[]
            for beam in structural:
                blo=np.asarray(beam.position)-np.asarray(beam.dimensions)/2
                bhi=np.asarray(beam.position)+np.asarray(beam.dimensions)/2
                overlap=np.minimum(chi[[0,2]],bhi[[0,2]])-np.maximum(clo[[0,2]],blo[[0,2]])
                if abs(blo[1]-chi[1])<max(1e-4,diameter*.003) and np.all(overlap>diameter*.03):
                    supporting.append(beam.id)
            if not supporting:
                bearings.append(capitals[0].id)
    return [
        _check("craft.order_members", not failures, "Doric and Ionic columns retain their defining members.",
               "A column has incompatible or missing order-specific members.", primitive_ids=sorted(set(failures))),
        _check("craft.shaft_profiles", not profiles, "Classical shafts have measured concave flutes and taper.",
               "A Doric or Ionic shaft lacks physical flute depth or taper.", primitive_ids=profiles),
        _check("craft.capital_bearings", not bearings, "Every capital meets a spanning member with positive projected bearing.",
               "A capital lacks a spanning member at its top bearing surface.", primitive_ids=bearings),
    ]
