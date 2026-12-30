"""Andalusi architect: the great hypostyle mosque of al-Andalus and the Maghrib.

A hypostyle mosque is a forest of columns under a flat timber roof. Reused
columns are too short for the room the congregation needs, so each bay is
built in two tiers: a horseshoe arch springs from the capital of one column
and lands on the next, a pier rises from its crown, and a semicircular arch
carries the roof line. The voussoirs alternate red brick with pale stone. The
qibla wall runs along the south, with the mihrab at the centre of the widest
nave, and a walled courtyard (sahn) lies before the prayer hall, ringed by an
arcaded gallery of alternating piers and columns. A square minaret rises over
a corner of the court; from it the muezzin calls, and it is the tower the
town sees.

Three plans are built. ``cordoba`` is the mosque of Abd al-Rahman I: an
eleven-aisle hall of two-tier bays, a court half as deep, and the minaret of
Abd ar-Rahman III. ``maqsura`` adds the enclosure before the mihrab: three
bays under domes of eight intersecting stone ribs that cross to make an
eight-pointed star, a scalloped cupola over each, and a mihrab that is a real
room, a heptagonal chamber with a shell cupola. ``almanzor`` extends the hall
east by eight more naves, as Almanzor did in 987, so the mihrab no longer
stands on the building's axis. This is an original composition from the
style's rules, not a survey of one monument.

``bays`` is the count of naves across the hall, an odd number so the mihrab
nave keeps its place (Almanzor's east wing is added past them). ``levels`` is
the count of bays every nave runs from the court to the qibla wall.
"""
from __future__ import annotations

from collections import defaultdict
import math
import sys

import numpy as np
import trimesh

from .coursed import Coursed, Lights, arc_x, clip, hull, oriented_profile
from .historic import DETAILS, Form, TAU, clamp, number, unmirrored
from .masonry import course_target, stretcher_target
from .schema import ArchitectInfo

ARCHITECT = ArchitectInfo("andalusi", "1.0.0", "Andalusi Architect")
STYLE = "andalusi"
PRODUCT = "andalusi-mosque"
KINDS = {
    "core_fill": "core", "paving": "slab",
    "wall": "wall", "respond": "pier", "buttress": "pier", "pier": "pier",
    "column_base": "column", "column_shaft": "column", "capital": "column",
    "arcade_arch": "arch", "door_arch": "arch", "gallery_arch": "arch", "window_arch": "arch",
    "beam": "beam", "plank": "slab",
    "mihrab": "ornament", "mihrab_shell": "vault", "chamber": "wall", "chamber_dome": "roof",
    "dome": "roof", "dome_rib": "vault", "cupola": "roof",
    "minaret_wall": "wall", "minaret_deck": "slab", "minaret_cap": "roof", "finial": "ornament",
    "gallery_post": "pier", "gallery_roof": "roof",
}
FORMS = {form.name: form for form in (
    Form("andalusi-mosque",
         "Andalusi hypostyle mosque: two tiers of arches over a forest of columns, a court, a square minaret",
         (26, 40, 38), ("cordoba", "maqsura", "almanzor"),
         frozenset({"column_shaft", "arcade_arch", "beam", "minaret_wall", "mihrab"}),
         {"bays": 11, "levels": 5}, parameters=("funduq", "watercourt", "noria", "dyeworks", "mirage", "azud", "harir", "aljibe", "waraq", "sikka", "rukham", "rasad", "xativa", "maydan", "zayt", "kitab", "attar", "mizan", "qalam", "fidda", "saah", "thalj"),
         rules={"bays": [7, 19], "bays_step": 2, "bays_meaning": "odd number of naves across the prayer hall",
                "levels": [4, 10], "levels_meaning": "bays each nave runs from the court to the qibla wall",
                "width": [12, 64], "height": [26, 62], "depth": [20, 72],
                "period": "Umayyad Cordoba, 785 to 987",
                "region": "al-Andalus and the Maghrib",
                "plan": "a walled court before a hypostyle hall of naves running north to south",
                "structure": "reused columns carry horseshoe arches, piers carry semicircular arches, timber roof"}),
)}
TYPLOGY = {"cordoba": "hypostyle mosque of the first Umayyad plan",
           "maqsura": "hypostyle mosque with the domed maqsura before the mihrab",
           "almanzor": "hypostyle mosque extended east of the mihrab's axis"}
BRICK_RED, STONE_PALE = (168, 84, 62, 255), (214, 206, 190, 255)
ASHLAR, ASHLAR_DARK = (212, 204, 188, 255), (198, 189, 172, 255)
MARBLE, OAK, PLANK = (228, 224, 214, 255), (128, 96, 62, 255), (162, 130, 92, 255)
IRON = (72, 70, 68, 255)
PALETTE = {
    "core_fill": (150, 140, 124, 255), "paving": ASHLAR,
    "wall": ASHLAR, "respond": ASHLAR, "buttress": ASHLAR, "pier": ASHLAR,
    "column_base": MARBLE, "column_shaft": MARBLE, "capital": MARBLE,
    "arcade_arch": BRICK_RED, "door_arch": BRICK_RED, "gallery_arch": BRICK_RED,
    "beam": OAK, "plank": PLANK,
    "mihrab": MARBLE, "mihrab_shell": MARBLE, "chamber": ASHLAR, "chamber_dome": ASHLAR,
    "dome": ASHLAR, "dome_rib": STONE_PALE, "cupola": STONE_PALE,
    "minaret_wall": ASHLAR, "minaret_deck": ASHLAR, "minaret_cap": ASHLAR, "finial": IRON,
    "gallery_post": ASHLAR, "gallery_roof": PLANK,
}
# Spolia columns of marble and jasper; ashlar walls; red brick and pale stone
# in the arches; oak beams and poplar planks for the flat roof.
SUBSTANCES = {"column_base": "marble", "column_shaft": "marble", "capital": "marble",
              "arcade_arch": "fired-clay-brick", "door_arch": "fired-clay-brick", "gallery_arch": "fired-clay-brick",
              "beam": "oak", "plank": "softwood", "gallery_roof": "softwood", "minaret_deck": "softwood",
              "mihrab_shell": "marble", "finial": "wrought-iron"}
DEFAULT_SUBSTANCE = "limestone"

REGION = "al-Andalus and the Maghrib"
PERIOD = "785 to 987, the mosque of Cordoba and its extensions"


def substances_for(form):
    return {"limestone", "fired-clay-brick", "marble", "oak", "poplar", "wrought-iron", "glazed-tile", "sandstone"}


def build_document(request):
    return Mosque(request).compose()


def random_controls(product, rng):
    """Random controls for one mosque: an odd nave count, a hall of whole bays, the plot the rules allow."""
    return controls_for_variant(product, rng, rng.choice(FORMS[product].variants))


def controls_for_variant(product, rng, variant):
    # Set out the old axis *before* adding Almanzor's eight naves. Leave room
    # for the full ±8% variation of the hall share and both tiers of arches.
    rules = FORMS[product].rules
    bays = rng.choice((7, 9, 11, 13, 15, 17, 19))
    naves = bays + (8 if variant == "almanzor" else 0)
    width = rng.randint(2 * naves + 3, min(int(naves * 2.9 + 3), rules['width'][1]))
    levels = rng.randint(*rules['levels'])
    walls = 2 * clamp(.045 * width, .8, 1.5)
    depth = rng.randint(math.ceil(walls + levels * 2.8 / (.52 * .92)),
                        min(math.floor(walls + levels * 4.4 / (.52 * 1.08)), rules['depth'][1]))
    height = rng.randint(38, rules['height'][1])
    return {"variant": variant, "bays": bays, "levels": levels, "width": width, "height": height, "depth": depth,
            "detail": rng.choice(DETAILS[:2])}


class Mosque(Coursed):
    """One Andalusi mosque, raised from one set of course lines to the minaret's finial."""
    PALETTE = PALETTE
    TIMBER_KINDS = frozenset({"beam", "plank", "gallery_roof"})

    def compose(self):
        self.plan()
        self.paving()
        self.walls()
        self.supports()
        self.arcades()
        self.roof()
        self.court()
        self.mihrab()
        if self.variant != "cordoba":
            self.maqsura()
        self.minaret()
        if self.request.parameters.get("funduq"):
            from .funduq import build_inn
            build_inn(self)
        palace = self.request.parameters.get("mirage")
        azud = self.request.parameters.get("azud")
        silk = self.request.parameters.get("harir")
        tank = self.request.parameters.get("aljibe")
        paper = self.request.parameters.get("waraq") or self.request.parameters.get("xativa") or self.request.parameters.get("kitab")
        if self.request.parameters.get("kitab") and self.request.parameters.get("xativa"):
            raise ValueError("Choose one paper crossing")
        mint = self.request.parameters.get("sikka")
        mill = self.request.parameters.get("rukham")
        sky = self.request.parameters.get("rasad")
        arena = self.request.parameters.get("maydan")
        oil = self.request.parameters.get("zayt")
        if self.request.parameters.get("qalam") and (self.request.parameters.get("mizan") or self.request.parameters.get("attar") or oil or arena or sky or mill or mint or paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Qalam requires the east outlet")
        if self.request.parameters.get("mizan") and (self.request.parameters.get("attar") or oil or arena or sky or mill or mint or paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Mizan requires the east outlet")
        if self.request.parameters.get("attar") and (oil or arena or sky or mill or mint or paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Attar requires the east outlet")
        if oil and (arena or sky or mill or mint or paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Zayt requires the east outlet")
        if arena and (sky or mill or mint or paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Maydan requires the east outlet")
        if sky and (mill or mint or paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Rasad requires the east outlet")
        if mill and (mint or paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Rukham requires the east outlet")
        if mint and (paper or tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Sikka requires the east outlet")
        if paper and (tank or silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Waraq requires the east outlet")
        if tank and (silk or azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Aljibe requires the east outlet")
        if silk and (azud or palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Harir requires the east outlet")
        if azud and (palace or self.request.parameters.get("dyeworks")):
            raise ValueError("Azud requires the east outlet")
        if palace and self.request.parameters.get("dyeworks"):
            raise ValueError("Mirage and Indigo occupy the same aqueduct outlet")
        lift = self.request.parameters.get("qalam") or self.request.parameters.get("mizan") or self.request.parameters.get("attar") or oil or arena or sky or mill or mint or paper or tank or silk or azud or palace or self.request.parameters.get("noria") or self.request.parameters.get("dyeworks")
        if self.request.parameters.get("thalj"):
            if lift or self.request.parameters.get("saah") or self.request.parameters.get("fidda"):
                raise ValueError("Thalj requires a dedicated outlet")
            lift = True
        if self.request.parameters.get("saah"):
            if lift or self.request.parameters.get("fidda"):
                raise ValueError("Saah needs the undivided east outlet")
            lift = True
        if self.request.parameters.get("fidda"):
            if lift and any(self.request.parameters.get(k) for k in FORMS["andalusi-mosque"].parameters if k not in ("fidda", "watercourt", "noria")):
                raise ValueError("Fidda requires the east outlet")
            lift = True
        if self.request.parameters.get("watercourt") or lift:
            from .watercourt import build_court
            build_court(self)
            if lift:
                from .albolafia import build_noria
                build_noria(self)
                if self.request.parameters.get("thalj"):
                    from .thalj import compose
                    compose(self)
                elif self.request.parameters.get("saah"):
                    from .saah import compose
                    compose(self)
                elif self.request.parameters.get("fidda"):
                    from .fidda import compose
                    compose(self)
                elif self.request.parameters.get("qalam"):
                    from .qalam import compose
                    compose(self)
                elif self.request.parameters.get("mizan"):
                    from .mizan import compose
                    compose(self)
                elif self.request.parameters.get("attar"):
                    from .attar import compose
                    compose(self)
                elif oil:
                    from .zayt import compose
                    compose(self)
                elif arena:
                    from .maydan import compose
                    compose(self)
                elif sky:
                    from .rasad import compose
                    compose(self)
                elif mill:
                    from .rukham import compose
                    compose(self)
                elif mint:
                    from .sikka import compose
                    compose(self)
                elif paper:
                    from .waraq import compose
                    compose(self)
                elif tank:
                    from .aljibe import compose
                    compose(self)
                elif silk:
                    from .harir import compose
                    compose(self)
                elif azud:
                    from .azud import compose
                    compose(self)
                elif palace:
                    from .mirage import compose
                    compose(self)
                elif self.request.parameters.get("dyeworks"):
                    from .dyeworks import compose
                    compose(self)
        return self.document({
            "typology": TYPLOGY[self.variant], "plan": "court before hall, naves north to south",
            "naves": self.naves, "hall_bays": self.levels, "nave_width": round(self.nave, 3),
            "mihrab_nave_width": round(self.nave * self.wide, 3),
            "court_depth": round(self.court_d, 3), "hall_depth": round(self.hall_d, 3),
            "column_height": round(self.ch, 3), "tiers": [round(self.spring1, 3), round(self.spring2, 3)],
            "roof_height": round(self.deck, 3), "minaret_side": round(self.ms, 3), "minaret_height": round(self.mh, 3),
            "region": REGION, "period": PERIOD, "spire_tip": round(self.h, 3),
        })

    # ---------------------------------------------------------------- plan
    def plan(self):
        name = self.form.name
        for key, size in (("width", "w"), ("height", "h"), ("depth", "d")):
            number(getattr(self, size), f"{name} {key}", *self.form.rules[key])
        self.bays = self.control("bays", *self.form.rules["bays"])
        if self.bays % 2 == 0:
            raise ValueError(f"{name} takes an odd number of naves so the mihrab nave keeps its place")
        self.levels = self.control("levels", *self.form.rules["levels"])
        self.wing = 8 if self.variant == "almanzor" else 0    # Almanzor's eight naves east of the old axis
        self.naves = self.bays + self.wing

        self.pitch, self.stretch = course_target(self.grade), stretcher_target(self.grade)
        self.y_f = .12                                        # the hall floor stands one step above the ground
        T = self.T = clamp(.045 * self.w, .8, 1.5)            # thick outer walls, fortress-like
        self.x0, self.x1 = -(self.w / 2 - T), self.w / 2 - T          # inner faces, west and east
        self.z0, self.zq = -(self.d / 2 - T), self.d / 2 - T          # inner faces, court and qibla
        # The naves: the mihrab nave is wider, as the nave of the mihrab was.
        self.wide = clamp(1.25 * self.vary("nave", .05), 1.12, 1.4)
        self.nave = (self.x1 - self.x0) / (self.naves - 1 + self.wide)
        if not 1.2 <= self.nave <= 3.3:
            raise ValueError(f"{name} requires width between "
                             f"{1.2 * (self.naves - 1 + self.wide) + 2 * T + 1.6:.0f} and "
                             f"{3.3 * (self.naves - 1 + self.wide) + 2 * T + 1.6:.0f}")
        mihrab = self.mihrab_nave = (self.bays - 1) // 2      # the mihrab nave, on the old axis
        edges = [self.x0]
        for k in range(self.naves):
            edges.append(edges[-1] + self.nave * (self.wide if k == mihrab else 1.0))
        self.edges = edges
        self.axis = (edges[mihrab] + edges[mihrab + 1]) / 2   # the mihrab's axis
        # The hall runs south from the court wall; the court takes the rest.
        hall_share = clamp(.52 * self.vary("hall", .08), .42, .62)
        self.hall_d = hall_share * (self.zq - self.z0)
        self.bay = self.hall_d / self.levels
        if not 2.8 <= self.bay <= 4.4:
            raise ValueError(f"{name} requires depth between "
                             f"{2.8 * self.levels / hall_share + 2 * T + 1.6:.0f} and "
                             f"{4.4 * self.levels / hall_share + 2 * T + 1.6:.0f}")
        self.court_d = self.zq - self.z0 - self.hall_d
        self.z_hall0 = self.z0 + self.court_d                 # the wall between court and hall
        self.zc = [self.z_hall0 + self.bay * k for k in range(self.levels)]   # the bay lines
        # Heights: reused columns are short, so each bay rises in two tiers.
        r = self.r = clamp(.15 * self.nave, .22, .42)         # the column shaft's radius
        self.off = clamp(.9 * r, .22, .6)                     # where an arch springs inside its span
        self.ch = clamp(4.3 * self.vary("column", .05), 3.9, 4.7)   # column, capital and impost
        self.spring1 = self.ch + .01
        self.half_x = self.nave / 2 - self.off                # arches across a nave
        self.half_z = self.bay / 2 - self.off                 # arches along a nave
        self.lift1 = clamp(.85 * self.vary("horseshoe", .12), .5, 1.3)
        self.spring2 = self.spring1 + self.lift1 + self.half_z + clamp(2.2 * self.vary("pier", .1), 1.6, 2.8)
        self.crown2x, self.crown2z = self.spring2 + self.half_x, self.spring2 + self.half_z
        self.beam_h, self.plank_h = .55, .18
        self.deck = self.crown2z + self.beam_h + self.plank_h - .05
        if not self.deck <= .34 * self.h:
            raise ValueError(f"{name} requires height between {self.deck / .34:.0f} and {self.form.rules['height'][1]}")
        self.wall_top = self.deck + .65                       # the parapet above the roof
        # The minaret of Abd ar-Rahman III: square, nearly a third of the hall's width.
        self.ms = clamp(.33 * self.w, 4.5, 13) * self.vary("minaret", .04)
        self.mh = self.h
        self.mT = clamp(.12 * self.ms, .7, 1.2)
        self.g = clamp(self.bay * .8, 2.2, 3.6)               # the gallery's depth round the court

    # ------------------------------------------------------------- members
    def paving(self):
        """One step of paving under the whole mosque: the hall floor and the court."""
        self.ashlar("paving", (0, self.y_f / 2, 0), (self.x1 - self.x0, self.y_f, self.zq - self.z0))

    def walls(self):
        """The perimeter: thick walls with buttresses; three doors from the court into the hall; a gate to the court."""
        w = self.x1 - self.x0
        side = self.zq - self.z0 + 2 * self.T
        runs = (("x", 0, self.z0 - self.T / 2, w), ("x", 0, self.zq + self.T / 2, w),
                ("x", 0, self.z_hall0, w),                    # the court-hall wall carries the three doors
                ("z", 0, self.x0 - self.T / 2, side), ("z", 0, self.x1 + self.T / 2, side))
        for axis, along, cross, length in runs:
            voids = None
            if abs(cross - (self.z0 - self.T / 2)) < 1e-6:    # the court's gate, a horseshoe doorway on the axis
                voids = Lights(self.y_f)
                half = clamp(.06 * w, 1.0, 1.6)
                voids.arch(0, half, self.y_f, self.y_f + 2.6, .28, "court.gate", role="door_arch", lift=.35)
            elif abs(cross - self.z_hall0) < 1e-6:            # three doors lead from the court into the hall
                voids = Lights(self.y_f)
                half = clamp(.055 * w, .9, 1.4)
                for k, cx in enumerate((-w * .3, 0.0, w * .3)):
                    voids.arch(cx, half, self.y_f, self.y_f + 2.4, .26, f"hall.door.{k}", role="door_arch", lift=.3)
            self.wall("wall", axis, along, cross, length, 0, self.wall_top, voids, part="perimeter")
        # Buttresses against the outer faces, as the sloping site demanded.
        for cross in (self.z0 - self.T / 2, self.zq + self.T / 2):
            for x in np.linspace(self.x0 * .75, self.x1 * .75, max(2, round(w / 8.0))):
                # Keep the axial court gate clear even with an odd buttress count.
                if cross < self.z0 and abs(x) < clamp(.06 * w, 1., 1.6) + .9:
                    continue
                self.buttress(float(x), cross, "z")
        for x in (self.x0 - self.T / 2, self.x1 + self.T / 2):
            for z in np.linspace(self.z0 * .8, self.zq * .8, max(2, round((self.zq - self.z0) / 8.0))):
                self.buttress(x, float(z), "x")

    def buttress(self, x, z, axis):
        deep, wide = .5, clamp(.055 * self.w, .8, 1.2)
        self.stack("buttress", x, 0, z, wide if axis == "z" else 2 * deep, wide if axis == "x" else 2 * deep,
                   self.wall_top * .8, construction="ashlar stack", unit="drum")

    # ------------------------------------------------------------ supports
    def column(self, x, z, base="column_base", shaft="column_shaft", cap="capital"):
        """A reused column: plinth, torus, a shaft with a gentle swell, and the impost the lower arch springs from."""
        self.add(base, (x, self.y_f + .07, z), (2.9 * self.r, .14, 2.9 * self.r), construction="marble plinth")
        self.drum(base, x, z, self.y_f + .14, self.y_f + .3, 1.3 * self.r, 1.05 * self.r, sides=16,
                  construction="ashlar stack", unit="drum")
        foot, head = self.y_f + .3, self.y_f + self.ch - .44
        self.lathe(shaft, x, z, [(foot, 1.02 * self.r), (foot + (head - foot) * .4, 1.06 * self.r),
                                 (head, .96 * self.r)], sides=16)
        self.frustum(cap, x, z, head, self.y_f + self.ch, 1.35 * self.r, 2.6 * self.r, sides=8,
                     rot=TAU / 16, rise=.44, construction="wicker-work capital")

    def supports(self):
        """The forest: a column on every nave line at every bay line, and responds on the qibla wall."""
        for x in self.edges:
            for z in self.zc:
                self.column(x, z)
                self.stilt(x, z)
        skip = set() if self.variant == "cordoba" else {self.mihrab_nave, self.mihrab_nave + 1}
        for i, x in enumerate(self.edges):                # responds where the naves meet the qibla wall
            if i in skip:
                continue
            self.stilt(x, self.zq - .6*self.r)
            self.stack("respond", x, self.y_f, self.zq - .6 * self.r, 1.5 * self.r, 1.2 * self.r,
                       self.spring1 - self.y_f, construction="ashlar stack", unit="drum")

    # ------------------------------------------------------------ arcades
    def ring(self, role, axis, along, cross, half, spring, ring, opening_id, lift, thick, tier):
        """A bare arch of alternating voussoirs: horseshoe when ``lift`` is set, otherwise round.

        The ring runs between two capitals; there is no wall, so no spandrels: only the ring,
        cut off at the springing line where a horseshoe turns wider above its feet.
        """
        outer, host = half + ring, self.host(role)
        tilt = math.asin(min(lift / half, .92)) if lift else 0.0
        centre, start, span = spring + lift, -tilt, math.pi + 2 * tilt
        count = max(7, int(math.ceil(span * half / .3)) | 1)
        for index in range(count):
            q0, qm, q1 = (start + span * (index + step) / count for step in (0, .5, 1))
            polygon = [(outer * math.cos(q), centre + outer * math.sin(q)) for q in (q0, qm, q1)]
            polygon += [(half * math.cos(q), centre + half * math.sin(q)) for q in (q1, qm, q0)]
            if lift:
                polygon = clip(polygon, lambda p: p[1] >= spring - 1e-9,
                               lambda p, q: (p[0] + (q[0] - p[0]) * (spring - p[1]) / (q[1] - p[1]), spring))
            profile = self.plate(polygon, thick, axis, along, cross)
            if profile is not None:
                self.mesh(role, profile, unit="voussoir", construction="ashlar voussoir arch", host_id=host,
                          course=index, keystone=index == count // 2, opening_id=opening_id, tier=tier)
                red = index % 2 == 0
                self.placements[-1].material = BRICK_RED if red else STONE_PALE
                self.placements[-1].substance = "fired-clay-brick" if red else "limestone"
        return host

    def bay_arches(self, axis, mid, cross, span, opening_id):
        """One bay's two tiers, with the pier between them: horseshoe below, semicircular above."""
        half = span / 2 - self.off
        lift = min(self.lift1, .85 * half)            # the horseshoe never closes tighter than its opening
        thick = clamp(.22 * self.nave, .3, .5)
        self.ring("arcade_arch", axis, mid, cross, half, self.spring1, .22, opening_id, lift, thick, "lower")
        self.ring("arcade_arch", axis, mid, cross, half, self.spring2, .22, opening_id, 0.0, thick, "upper")

    def stilt(self, x, z):
        # Carry the upper springings directly over each capital, not on the lower keys.
        self.stack('pier', x, self.spring1, z, 2*self.off, 2*self.off,
                   self.spring2-self.spring1, construction='ashlar stack', unit='drum', tier='pier')

    def arcades(self):
        """The two tiers in both directions: horseshoe below, pier, semicircular above, in every nave and bay.

        In the later plans the mihrab nave's last bay is the chamber, and its arch yields to it.
        """
        chamber = self.variant != "cordoba"
        for i, x in enumerate(self.edges):                # along each nave, from court wall to the qibla respond
            for j in range(self.levels):
                if chamber and i in (self.mihrab_nave, self.mihrab_nave + 1) and j + 1 == self.levels:
                    continue                              # the chamber and the responds stand here
                z0 = self.zc[j]
                z1 = self.zq - .6 * self.r if j + 1 == self.levels else self.zc[j + 1]
                self.bay_arches("z", (z0 + z1) / 2, x, z1 - z0, f"nave.{i}.{j}")
        for j, z in enumerate(self.zc):                   # across the naves at every bay line
            for i in range(self.naves):
                self.bay_arches("x", (self.edges[i] + self.edges[i + 1]) / 2, z,
                                self.edges[i + 1] - self.edges[i], f"bay.{i}.{j}")

    # ---------------------------------------------------------------- roof
    def roof(self):
        """The flat timber roof: beams along the nave lines over the arches, planks over them, nothing masonry."""
        y = self.crown2z - .05
        for i, x in enumerate(self.edges):                # a beam over every bay of every nave line
            for j in range(self.levels):
                z0 = self.zc[j]
                z1 = self.zq - .6 * self.r if j + 1 == self.levels else self.zc[j + 1]
                self.add("beam", (x, y + self.beam_h / 2, (z0 + z1) / 2), (.5, self.beam_h, z1 - z0),
                         construction="oak beam")
        top = y + self.beam_h - .02
        for i in range(self.naves):
            x0, x1 = self.edges[i], self.edges[i + 1]
            for j in range(self.levels):
                z0 = self.zc[j]
                z1 = self.zq - .6 * self.r if j + 1 == self.levels else self.zc[j + 1]
                if self.variant != "cordoba" and j == self.levels-2 and abs(i-self.mihrab_nave) <= 1:
                    continue
                boards = max(1, round((x1 - x0 - .1) / .32))     # planks a saw can cut, laid side by side
                bw = (x1 - x0 - .1) / boards
                for b in range(boards):
                    self.add("plank", (x0 + .05 + (b + .5) * bw, top + self.plank_h / 2, (z0 + z1) / 2),
                             (bw, self.plank_h, z1 - z0 - .1), construction="poplar planks")

    # ---------------------------------------------------------------- court
    def court(self):
        """The sahn: open to the sky, ringed by a gallery of alternating piers and columns under a canopy."""
        mzx0, _ = self.minaret_span()
        runs = []
        for x, lo, hi, count in ((self.x0 + self.g / 2, self.z0 + self.g + self.ms + .8, self.z_hall0 - 1.2, 11),
                                 (self.x1 - self.g / 2, self.z0 + self.g + .6, self.z_hall0 - 1.2, 13)):
            runs.append((x, list(np.linspace(lo, hi, count))))
        runs.append((self.z0 + self.g / 2, []))           # the north run is along x, not z
        for x in np.linspace(self.minaret_span()[1] + .8, self.x1 - self.g - .6, 12):
            runs[-1][1].append((float(x), self.z0 + self.g / 2))
        step = max(self.nave * 1.9, 3.4)
        for x, zs in runs[0:2]:
            zs = sorted(zs)
            n = max(1, round((zs[-1] - zs[0]) / step))
            self.gallery_run("z", x, list(np.linspace(zs[0], zs[-1], n + 1)))
        xs = sorted(x for x, _ in runs[2][1])
        self.gallery_run("x", self.z0 + self.g / 2, xs)

    def gallery_run(self, axis, cross, marks):
        """One straight run of the court gallery: posts, arches between them, a canopy over each span."""
        for k, along in enumerate(marks):
            if k % 2:
                if axis == "z":
                    self.stack("gallery_post", cross, 0.0, along, 1.5 * self.r, 1.5 * self.r, 3.1,
                               construction="ashlar stack", unit="drum")
                else:
                    self.stack("gallery_post", along, 0.0, cross, 1.5 * self.r, 1.5 * self.r, 3.1,
                               construction="ashlar stack", unit="drum")
            elif axis == "z":
                self.column(cross, along, base="gallery_post", shaft="gallery_post", cap="gallery_post")
            else:
                self.column(along, cross, base="gallery_post", shaft="gallery_post", cap="gallery_post")
        for a, b in zip(marks, marks[1:]):
            half = (b - a) / 2 - .28
            mid = (a + b) / 2
            if half < .3:
                continue
            if axis == "z":
                self.ring("gallery_arch", "z", mid, cross, half, 3.05, .18, f"gallery.{round(cross, 2)}.{round(mid, 2)}",
                          0.0, .3, "gallery")
                canopy_mid = (cross, mid)
            else:
                self.ring("gallery_arch", "x", mid, cross, half, 3.05, .18, f"gallery.{round(cross, 2)}.{round(mid, 2)}",
                          0.0, .3, "gallery")
                canopy_mid = (mid, cross)
            crown = 3.05 + half + .18
            long, cross_span = (b - a + .5, self.g) if axis == "z" else (self.g, b - a + .5)
            boards = max(1, round(cross_span / .32))
            bw = cross_span / boards
            for b_ in range(boards):
                off = (b_ + .5) * bw - cross_span / 2
                if axis == "z":
                    self.add("gallery_roof", (canopy_mid[0] + off, crown - .02, canopy_mid[1]),
                             (bw, .18, long), construction="poplar canopy")
                else:
                    self.add("gallery_roof", (canopy_mid[0], crown - .02, canopy_mid[1] + off),
                             (long, .18, bw), construction="poplar canopy")

    def minaret_span(self):
        """The minaret's foot: it stands in the court's north-west corner, and the gallery steps round it."""
        return (self.x0, self.x0 + self.ms)

    # ---------------------------------------------------------------- mihrab
    def mihrab(self):
        """The prayer niche on the qibla wall, on the axis of the widest nave; the later plans make it a room."""
        if self.variant == "cordoba":
            deep, wide, base = .8, self.nave * self.wide * .62, self.y_f
            half = wide / 2 - .1
            reach = self.zq                               # the wall's inner face
            mid = reach - deep / 2 + .05                  # the recess, lapped onto the wall
            for side in (-1, 1):                          # jambs either side, in two stones each
                for k, y in enumerate((base + .9, base + 2.6)):
                    self.add("mihrab", (self.axis + side * (wide / 2 - .2), y, mid), (.4, 1.7, deep + .15),
                             construction="marble jamb")
            self.ring("mihrab", "x", self.axis, mid, half, base + 2.4, .2, "mihrab.arch", .3, .4, "mihrab")
            start = len(self.placements)                  # a shell cupola over the niche, half a bowl
            self.dome("mihrab_shell", (self.axis, mid - .1), base + 2.2, deep * .8, .22, arc=(0.0, math.pi))
            self.turn_by(start, -math.pi / 2, self.axis, mid - .1)
            self.add("mihrab", (self.axis, base + .9, mid - deep / 2 + .32), (wide - .8, 1.8, .22),
                     construction="mosaic panel", material=(186, 152, 74, 255))
        else:
            r_out = clamp(self.nave * self.wide / 2 - .18, 1.0, 1.6)
            cz = self.zq - r_out - .25
            gaps = ((-math.pi / 2, clamp(self.nave * .38, .5, .9), self.y_f, self.y_f + 2.6),)   # the door faces north
            self.radial("chamber", (self.axis, cz), max(r_out - .45, .5), r_out, self.y_f, self.y_f + 3.6, gaps, faces=7)
            self.dome("chamber_dome", (self.axis, cz), self.y_f + 3.55, r_out - .05, .24)
            self.add("mihrab", (self.axis, self.y_f + 1.2, cz + r_out - .75), (1.2, 2.2, .3),
                     construction="mosaic mihrab", material=(186, 152, 74, 255))

    # ---------------------------------------------------------------- maqsura
    def maqsura(self):
        """Three bays before the mihrab, each under a dome of eight crossing ribs that make an eight-pointed star."""
        bay = self.levels - 2                             # the bay row before the mihrab's
        zm = (self.zc[bay] + self.zc[bay + 1]) / 2
        base = self.deck + .22
        for i in range(self.mihrab_nave-1, self.mihrab_nave+2):
            xm = (self.edges[i]+self.edges[i+1])/2
            dx, dz = self.edges[i+1]-xm, self.bay/2
            radius = min(dx, dz)-.04
            shell = min(.24, .19*radius)
            # Fan-cut squinch courses: include the exact corners in the radial divisions.
            angles = sorted(set(round(t, 10) for t in [*(TAU*k/32 for k in range(33)),
                            *(math.atan2(z,x)%TAU for x in (-dx,dx) for z in (-dz,dz))]))
            for a,b in zip(angles, angles[1:]):
                pts = []
                for t in (a,b):
                    u,v = math.cos(t),math.sin(t)
                    edge = 1/max(abs(u)/dx,abs(v)/dz)
                    for r,y in [(edge,self.crown2z), (edge,base), (radius-shell,base),
                                (radius-shell*.4,self.crown2z)]:
                        pts.append((xm+r*u,y,zm+r*v))
                self.mesh('pier', hull(pts), construction='squinch', bay=i)
            top, _ = self.dome('dome', (xm,zm), base, radius, shell)
            for rib in range(8):
                self.star_rib(xm, zm, base, radius-shell, rib, i)
            self.frustum('cupola', xm, zm, top, top+.45, max(.29,radius*.34), radius*.18,
                         sides=8, construction='scalloped cupola')
            self.drum("cupola", xm, zm, top + .45, top + .57, radius * .18, radius * .05,
                      sides=8, construction="scalloped cupola")

    def star_rib(self, xm, zm, base, radius, rib, bay):
        """Octagram chord between every third octagon vertex; leave the centre open."""
        theta = TAU*rib/8
        u,v = math.cos(theta), math.sin(theta)
        offset = radius*math.sin(math.pi/8)
        reach = radius*math.cos(math.pi/8)
        beds = []
        for t in np.linspace(0, math.pi, 14):
            bed = []
            for depth in (.78,1.08):
                run = reach*depth*math.cos(t)
                y = base+reach*depth*math.sin(t)
                for w in (-.053,.053):
                    bed.append((xm+run*u-(offset+w)*v,y,zm+run*v+(offset+w)*u))
            beds.append(bed)
        for k,(a,b) in enumerate(zip(beds,beds[1:])):
            self.mesh('dome_rib', hull(a+b), construction='ashlar rib', rib=rib, bay=bay, course=k)

    # ---------------------------------------------------------------- minaret
    def minaret(self):
        """The tower over the court's north-west corner: square, with a door, lights, and a dome and finial."""
        s, T = self.ms, self.mT
        cx, cz = self.x0 + s / 2, self.z0 + s / 2
        cap_r = (s - 2 * T) / 2 + .12                    # the cap laps onto the walls it closes
        cap_top = self.mh - clamp(.055 * self.h, 1.2, 2.2)     # room under the cap for the finial
        base = cap_top - cap_r * math.sqrt(max(0.0, 1 - (.48 / cap_r) ** 2))
        for axis, cross in (("x", cz - s / 2 + T / 2), ("x", cz + s / 2 - T / 2),
                            ("z", cx - s / 2 + T / 2), ("z", cx + s / 2 - T / 2)):
            voids = Lights(0.0)
            if axis == "z" and cross < cx:                # the door faces east into the court
                voids.arch(0.0, clamp(.045 * self.w, .7, .9), 0.0, 2.6, .22, "minaret.door", role="door_arch", lift=.3)
            else:                                         # one small light high up on every other face
                voids.arch(0.0, .45, self.mh * .55, self.mh * .55 + 1.1, .2,
                           "minaret.light", role="window_arch", lift=.15)
            along = cx if axis == "x" else cz
            length = s if axis == "x" else s - 2 * T      # the north and south faces run the full width
            self.wall("minaret_wall", axis, along, cross, length, 0, base, voids, part="minaret")
        for level in (self.mh * .3, self.mh * .62):       # internal platforms, boarded
            span = s - 2 * T + .15
            boards = max(1, round(span / .32))
            bw = span / boards
            for b_ in range(boards):
                self.add("minaret_deck", (cx - span / 2 + (b_ + .5) * bw, level, cz),
                         (bw, .2, span), construction="timber platform")
        top, _ = self.dome("minaret_cap", (cx, cz), base, cap_r, .3)
        self.drum("minaret_cap", cx, cz, top - .06, top + .16, .34, .28, sides=8,      # the oculus is plugged
                  construction="ashlar stack", unit="drum")
        self.add("finial", (cx, (top + .1 + self.mh) / 2, cz), (.16, self.mh - top - .1, .16),
                 construction="iron finial", material=IRON)


# ---------------------------------------------------------------- rule checks
def _lo(p):
    return np.asarray(p.position, dtype=float) - np.asarray(p.dimensions, dtype=float) / 2


def _hi(p):
    return np.asarray(p.position, dtype=float) + np.asarray(p.dimensions, dtype=float) / 2


def _select(placements, role, **tags):
    return [p for p in placements if p.role == role and all(p.parameters.get(k) == v for k, v in tags.items())]


def _groups(members):
    out = defaultdict(list)
    for p in members:
        out[p.parameters.get("host_id")].append(p)
    return out


def rule_checks(document, form):
    """Rules of the Andalusi mosque, measured from the members after any metadata is stripped."""
    placements = document.placements
    azud = document.request.parameters.get("azud")
    silk = document.request.parameters.get("harir")
    tank = document.request.parameters.get("aljibe")
    paper = document.request.parameters.get("waraq") or document.request.parameters.get("xativa") or document.request.parameters.get("kitab")
    sky = document.request.parameters.get("rasad")
    mill = document.request.parameters.get("rukham")
    mint = document.request.parameters.get("sikka")
    dye = document.request.parameters.get("dyeworks")
    palace = document.request.parameters.get("mirage")
    oil = document.request.parameters.get("zayt")
    arena = document.request.parameters.get("maydan")
    lift = document.request.parameters.get("thalj") or document.request.parameters.get("saah") or document.request.parameters.get("fidda") or document.request.parameters.get("qalam") or document.request.parameters.get("mizan") or document.request.parameters.get("attar") or oil or arena or sky or mill or mint or paper or tank or silk or azud or palace or document.request.parameters.get("noria") or dye
    if lift:
        from .albolafia import RISE, intact, faults
        m = Mosque(document.request)
        m.plan()
        m.y_f += RISE
        if document.request.parameters.get("thalj"):
            from . import thalj
            ok = thalj.intact(placements) and not any(thalj.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("thalj", ok, "Ice court connected.", "Broken ice well, spillway or cooling vault.", [])
        if document.request.parameters.get("saah"):
            from . import saah
            ok = saah.intact(placements) and not any(saah.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("saah", ok, "Hours connected.", "Broken clepsydra, court, arcade or channel.", [])
        if document.request.parameters.get("fidda"):
            from . import fidda
            ok = fidda.intact(placements) and not any(fidda.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("fidda", ok, "Convoy connected.", "Lost crossing, crusher, assay dome or race.", [])
        if document.request.parameters.get("qalam"):
            from . import qalam
            ok = qalam.intact(placements) and not any(qalam.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("qalam", ok, "Cascade connected.", "Lost mill, rib, race or passage.", [])
        if document.request.parameters.get("mizan"):
            from . import mizan
            ok = mizan.intact(placements) and not any(mizan.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("mizan", ok, "Meridian connected.", "Lost water clock, instrument, arch or passage.", [])
        if document.request.parameters.get("attar"):
            from . import attar
            ok = attar.intact(placements) and not any(attar.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("attar", ok, "Rose lock connected.", "Lost still, lock, shell, arch or passage.", [])
        if oil:
            from . import zayt
            ok = zayt.intact(placements) and not any(zayt.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("zayt", ok, "Oil port connected.", "Lost runner, cargo, shell or passage.", [])
        if arena:
            from . import maydan
            ok = maydan.intact(placements) and not any(maydan.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("maydan", ok, "Arena connected.", "Lost seating, arch, cupola or passage.", [])
        if sky:
            from . import rasad
            ok = rasad.intact(placements) and not any(rasad.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("rasad", ok, "Observatory connected.", "Lost instrument, shell, arch or passage.", [])
        if mill:
            from . import rukham
            ok = rukham.intact(placements) and not any(rukham.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("rukham", ok, "Saw terraces connected.", "Lost transmission, dome, arch or passage.", [])
        if mint:
            from . import sikka
            ok = sikka.intact(placements) and not any(sikka.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("sikka", ok, "Mint connected.", "Lost drive, dome, arch or passage.", [])
        if document.request.parameters.get("kitab"):
            from . import kitab
            ok = kitab.intact(placements) and not any(kitab.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("kitab", ok, "Book court connected.", "Lost rib, gallery, shell, manuscript or passage.", [])
        if document.request.parameters.get("xativa"):
            from . import xativa
            ok = xativa.intact(placements) and not any(xativa.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("xativa", ok, "Drying crossing connected.", "Lost bridge, paper rack, dome or route.", [])
        if paper:
            from . import waraq
            ok = waraq.intact(placements) and not any(waraq.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("waraq", ok, "Stamp mill connected.", "Lost drive, dome, arch or passage.", [])
        if tank:
            from . import aljibe
            ok = aljibe.intact(placements) and not any(aljibe.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("aljibe", ok, "Cistern and feeder connected.", "Lost arcade, filter or route.", [])
        if silk:
            from . import harir
            ok = harir.intact(placements) and not any(harir.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("harir", ok, "Boiling halls and terraces connected.", "Lost dome, vat, arcade or route.", [])
        if azud:
            from . import azud as cascade
            ok = cascade.intact(placements) and not any(cascade.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("azud", ok, "Three settling terraces connected.", "Lost scour vault, channel or inspection route.", [])
        if palace:
            from . import mirage
            ok = mirage.intact(placements) and not any(mirage.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("mirage", ok, "Water stair and pavilions intact.", "Lost canopy, channel or palace route.", [])
        if dye:
            from . import dyeworks
            ok = dyeworks.intact(placements) and not any(dyeworks.faults(m, [(_lo(p), _hi(p)) for p in placements]))
            yield ("dyeworks", ok, "Cascade and drying aisles clear.", "Broken launder, tank or drying hall.", [])
        ok = intact(placements) and not any(faults(m, [(_lo(p), _hi(p)) for p in placements]))
        yield ("noria", ok, "Wheel and galleries intact.", "Broken lift, vault or gallery route.", [])
    if document.request.parameters.get("watercourt") or lift:
        from .watercourt import intact, faults
        m = Mosque(document.request)
        m.plan()
        if lift:
            from .albolafia import RISE
            m.y_f += RISE
        ok = intact(placements) and not any(faults(m, [(_lo(p),_hi(p)) for p in placements]))
        yield ("watercourt", ok, "Court and rills clear.", "Broken canopy, canal or audience route.", [])
    if document.request.parameters.get("funduq"):
        from .funduq import intact, faults
        m = Mosque(document.request)
        m.plan()
        if lift:
            from .albolafia import RISE
            m.y_f += RISE
        ok = intact(placements) and not any(faults(m, [(_lo(p),_hi(p)) for p in placements]))
        yield ("funduq", ok, "Stalls and rooms accessible.", "Lost key or broken caravan route.", [])
    wanted = document.request.bays if document.request.bays is not None else form.controls["bays"]
    naves = wanted + (8 if str(document.request.variant) == "almanzor" else 0)
    columns = _select(placements, "column_shaft")
    arches = _select(placements, "arcade_arch")
    rings = _groups(arches)
    lower = [p for p in arches if p.parameters.get("tier") == "lower"]
    upper = [p for p in arches if p.parameters.get("tier") == "upper"]
    piers = _select(placements, "pier", tier="pier")
    mihrabs = _select(placements, "mihrab")
    beams = _select(placements, "beam")
    planks = _select(placements, "plank")
    # the court-hall wall is the middle of the three long walls that run east to west
    long_walls = [p for p in _select(placements, "wall", part="perimeter") if p.parameters.get("axis") == "x"]
    wall_z = sorted({round(float(p.position[2]), 1) for p in long_walls})
    z0 = min((float(_lo(p)[2]) for p in placements), default=0.0)
    zq = max((float(_hi(p)[2]) for p in placements), default=0.0)
    z_hall0 = wall_z[1] if len(wall_z) >= 3 else (z0 + zq) / 2
    qibla = wall_z[-1] if wall_z else zq

    # 1. Every bay rises in two tiers: a horseshoe arch below, a pier, a semicircular arch above.
    def span_of(members):
        if any(str(p.parameters.get("opening_id", "")).startswith("bay.") for p in members):
            lo = min(float(_lo(p)[0]) for p in members)
            hi = max(float(_hi(p)[0]) for p in members)
        else:
            lo = min(float(_lo(p)[2]) for p in members)
            hi = max(float(_hi(p)[2]) for p in members)
        return hi - lo

    def feet(members, spring):
        low = [p for p in members if abs(float(_lo(p)[1]) - spring) < .12]    # a stone's depth of the springing
        return span_of(low) if low else 0.0

    spring1 = min((float(_lo(p)[1]) for p in lower), default=0.0)
    spring2 = min((float(_lo(p)[1]) for p in upper), default=0.0)
    horseshoe = [g for g in rings.values() if g and g[0].parameters.get("tier") == "lower"]
    round_tier = [g for g in rings.values() if g and g[0].parameters.get("tier") == "upper"]
    swelled = sum(1 for g in horseshoe if span_of(g) > feet(g, spring1) + .04)
    stays = sum(1 for g in round_tier if abs(span_of(g) - feet(g, spring2)) < .15)
    ok = (len(lower) >= naves * 2 and len(upper) >= naves * 2 and piers
          and swelled >= len(horseshoe) * .95 and stays >= len(round_tier) * .95)
    yield ("two_tier_arcades", ok, "Every bay rises in two tiers: a horseshoe arch below, a pier, a semicircular arch above.",
           "The two-tier arcades are missing a tier, or an arch is neither horseshoe below nor round above.",
           [p.id for p in lower + upper] * (not ok))

    # 2. The voussoirs of every arch alternate red brick with pale stone.
    striped, offenders = 0, []
    for host, stones in rings.items():
        ordered = sorted(stones, key=lambda p: int(p.parameters.get("course", 0)))
        tones = [str(p.material[:3]) for p in ordered]
        if len(tones) >= 4 and all(tones[k] != tones[k + 1] for k in range(len(tones) - 1)):
            striped += 1
        else:
            offenders += [p.id for p in ordered]
    ok = len(rings) >= naves * 2 and striped >= len(rings) * .95
    yield ("alternating_voussoirs", ok, "Every arch alternates its voussoirs, red brick with pale stone.",
           "An arch's voussoirs no longer alternate, or an arch is missing.",
           offenders * (not ok))

    # 3. The forest: a column on every nave line at every bay line, all of one height.
    lines = sorted({round(float(p.position[0]), 1) for p in columns})
    per_line = defaultdict(set)
    for p in columns:
        per_line[round(float(p.position[0]), 1)].add(round(float(p.position[2]), 2))
    heights = [max(float(_hi(p)[1]) for p in g) for g in _groups(columns).values()]   # one per column
    ok = (len(lines) == naves + 1 and all(len(per_line[line]) >= 2 for line in lines)
          and heights and max(heights) - min(heights) < .2)
    yield ("forest_of_columns", ok, f"A column stands on every one of the {naves + 1} nave lines at every bay line.",
           "The forest of columns is missing a nave line, or the columns are not of one height.",
           [p.id for p in columns] * (not ok))

    # 4. The nave of the mihrab is the widest, and the mihrab stands on its axis at the qibla wall.
    gaps = [b - a for a, b in zip(lines, lines[1:])]
    widest = max(gaps) if gaps else 0.0
    axis = float(np.mean([float(p.position[0]) for p in mihrabs])) if mihrabs else -9e9
    axis_gap = 0.0
    for k in range(len(lines) - 1):
        if lines[k] - .4 <= axis <= lines[k + 1] + .4:
            axis_gap = gaps[k]
    ok = (mihrabs and axis_gap >= widest - .05
          and sum(1 for g in gaps if g < widest - .05) >= naves - 1
          and max((float(_hi(p)[2]) for p in mihrabs), default=0.0) > qibla - 7.0)
    yield ("mihrab_nave_is_widest", ok, "The nave of the mihrab is the widest, and the mihrab stands on its axis at the qibla wall.",
           "The mihrab nave is no longer the widest, or the mihrab has left the qibla wall.",
           [p.id for p in mihrabs] * (not ok))

    # 5. The court lies open before the hall, ringed by a gallery of alternating posts and columns.
    inside = [p for p in placements if p.role in ("column_shaft", "gallery_post")
              and float(_lo(p)[2]) > z0 + 1.0 and float(_hi(p)[2]) < z_hall0 - 1.0]
    posts = [g for g in _groups(_select(placements, "gallery_post")).values() if len(g) >= 4]
    strayed = [p.id for p in inside if p.role == "column_shaft"]
    ok = (z_hall0 > z0 + 4 and len(posts) >= 2
          and sum(1 for p in inside if p.role == "gallery_post") >= 8 and not strayed)
    yield ("court_open_with_its_gallery", ok, "The court lies open before the hall, ringed by a gallery of alternating posts and columns.",
           "The court is built over, its gallery has lost its posts, or a hall column stands in the court.",
           [p.id for p in inside] * (not ok))

    # 6. The hall is roofed in timber: beams over the arches, planks over them, and no masonry vault.
    deck = max((float(_hi(p)[1]) for p in planks), default=0.0)
    hall = [p for p in placements if p.kind in ("vault", "roof")
            and str(p.substance) not in ("oak", "softwood")
            and p.role not in ("mihrab_shell", "chamber_dome", "dome", "dome_rib", "cupola", "minaret_cap")]
    ok = (len(beams) >= naves + 1 and len(planks) >= naves * 2 and deck > 0
          and all(min(lines, key=lambda l: abs(l - float(p.position[0]))) - .9 < float(p.position[0]) < min(lines, key=lambda l: abs(l - float(p.position[0]))) + .9 for p in beams)
          and not hall)
    yield ("timber_roof_on_the_hall", ok, "The hall is roofed in timber: beams over the arches, planks over them.",
           "The hall's timber roof is missing its beams or planks, or a masonry vault has been thrown over the hall.",
           [p.id for p in beams + planks] * (not ok))

    # 7. A square minaret rises over a corner of the court, far taller than the hall.
    shafts = _select(placements, "minaret_wall")
    if shafts:
        tower_w = max(float(_hi(p)[0]) for p in shafts) - min(float(_lo(p)[0]) for p in shafts)
        tower_d = max(float(_hi(p)[2]) for p in shafts) - min(float(_lo(p)[2]) for p in shafts)
        top = max(float(_hi(p)[1]) for p in shafts)
        deck_top = deck if deck else 1.0
        square = abs(tower_w - tower_d) < .12 * max(tower_w, tower_d) and tower_w > 3.0
        stood = min(float(_lo(p)[2]) for p in shafts) < z_hall0 - 1.0
        tall = top > deck_top * 2.2
    else:
        square = stood = tall = False
    ok = len(shafts) >= 4 and square and stood and tall
    yield ("square_minaret_over_the_court", ok, "A square minaret rises over a corner of the court, far taller than the hall.",
           "The minaret is missing, not square, or no taller than the hall.",
           [p.id for p in shafts] * (not ok))

    # 8. The maqsura: three bays before the mihrab under domes of eight crossing ribs (the later plans).
    built_variant = next((str(p.parameters.get("style")) for p in placements if p.parameters.get("style")), "")
    if document.request.variant in ("auto", "random", "maqsura", "almanzor") and built_variant != "cordoba":
        domes = [g for g in _groups(_select(placements, "dome")).values() if len(g) >= 3]
        ribs = _select(placements, "dome_rib")
        centres = []
        for dome in domes:
            centres.append((sum(float(p.position[0]) for p in dome) / len(dome),
                            sum(float(p.position[2]) for p in dome) / len(dome)))
        per_dome = [set() for _ in domes]
        for p in ribs:                                    # each rib belongs to its nearest dome
            if "rib" not in p.parameters:
                continue
            if not centres:
                break
            k = min(range(len(centres)),
                    key=lambda i: math.hypot(float(p.position[0]) - centres[i][0], float(p.position[2]) - centres[i][1]))
            per_dome[k].add(p.parameters["rib"])
        chain = {(p.parameters.get('bay'),p.parameters.get('rib'),p.parameters.get('course')) for p in ribs}
        complete = all((i,r,k) in chain for i in range(wanted//2-1,wanted//2+2)
                       for r in range(8) for k in range(13))
        ok = complete and len(domes) >= 3 and all(len(mine) == 8 for mine in per_dome) and bool(_select(placements, "cupola"))
        yield ("maqsura_domes", ok, "Three bays before the mihrab carry domes of eight crossing ribs and a cupola.",
               "The maqsura domes are missing, or a dome has lost ribs.",
               [p.id for dome in domes for p in dome] * (not ok))


Mosque.module = sys.modules[__name__]


def maqsura_clear(m, boxes):
    """Central procession and three vertical sightlines through the opened roof."""
    bounds = np.asarray(boxes)
    def clear(lo, hi):
        return not np.any(np.all((bounds[:,1]>lo) & (bounds[:,0]<hi), axis=1))
    z = m.zc[-2]+m.bay/2
    if not clear([m.axis-.4,.16,m.z_hall0-2], [m.axis+.4,2.2,z+.2]):
        return False
    for i in range(m.mihrab_nave-1,m.mihrab_nave+2):
        x = (m.edges[i]+m.edges[i+1])/2
        if not clear([x-.06,.16,z-.06],[x+.06,m.deck+.45,z+.06]):
            return False
    return True
