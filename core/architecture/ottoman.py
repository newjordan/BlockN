"""Ottoman architect: the imperial mosque of the classical age, and the quarter mescit.

An Ottoman mosque is one room under one dome. Four great piers carry four
arches; Turkish triangles corbel the square out to the circle of a drum; and a
shallow lead dome covers everything. In the imperial plans a semi-dome flanks
the great one toward the qibla and the entrance, lesser domes fill the corner
bays, and a walled courtyard (avlu) lies before the porch, ringed by an arcade
of small domes around an octagonal ablution fountain (sadrvan). Round pencil
minarets rise at the corners, each with its ringed balconies (serefe) and a
conical lead cap. Inside, the mihrab stands on the qibla wall with the minbar
beside it.

Three plans are built. ``quarter`` is the neighbourhood mescit: one domed room,
a small porch of domed bays, one minaret. ``revak`` adds the ablution fountain
in a court of its own and a second minaret. ``imperial`` is the sultan's
mosque: semi-domes flanking the great one, four corner domes, the arcaded
court, and four minarets, two of them with a second serefe. This is an
original composition from the type's rules, not a survey of one monument.

``bays`` is the count of arched lights in the drum of the great dome, an even
number. ``levels`` is the count of serefe, the ringed balconies, on each
minaret.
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

ARCHITECT = ArchitectInfo("ottoman", "1.0.0", "Ottoman Architect")
STYLE = "ottoman"
PRODUCT = "ottoman-mosque"
KINDS = {
    "cauldron": "ornament",
    "bath_cap": "vault", "flue": "arch", "faience": "ornament",
    "core_fill": "core", "paving": "slab",
    "wall": "wall", "court_wall": "wall", "pier": "pier", "respond": "pier",
    "column_base": "column", "column_shaft": "column", "capital": "column",
    "great_arch": "arch", "door_arch": "arch", "window_arch": "arch", "arcade_arch": "arch",
    "sail": "vault", "triangles": "vault", "drum": "drum", "dome": "roof", "semi_dome": "roof", "porch_dome": "roof",
    "fountain_dome": "roof", "gallery_roof": "roof",
    "mihrab": "ornament", "minbar": "ornament", "fountain": "ornament",
    "minaret_wall": "wall", "sherefe": "entablature", "minaret_cap": "roof", "finial": "ornament",
}
FORMS = {form.name: form for form in (
    Form("ottoman-mosque",
         "Ottoman imperial mosque: one great lead dome over four arches, semi-domes, an arcaded court, pencil minarets",
         (30, 46, 40), ("quarter", "revak", "imperial"),
         frozenset({"great_arch", "dome", "minaret_wall", "mihrab"}),
         {"bays": 12, "levels": 2},
         parameters=("deve", "darphane", "zincir", "maslak", "kantar", "havuz", "memlaha", "koza", "buzluk", "tuzla", "boyahane", "fener", "karhane", "ipek", "rasat", "sirat", "tersane", "cark", "kagit", "kemer", "karavan", "pearl", "imaret", "kiln", "hammam", "muezzin"), rules={"bays": [8, 24], "bays_step": 2, "bays_meaning": "even count of arched lights in the great drum",
                "levels": [1, 3], "levels_meaning": "serefe, the ringed balconies, on each minaret",
                "width": [16, 52], "height": [30, 72], "depth": [20, 72],
                "period": "Classical Ottoman, 16th to 17th centuries",
                "region": "Anatolia and Rumelia (the Balkans)",
                "plan": "one domed room toward the qibla, a porch and arcaded court toward the entrance",
                "structure": "four piers carry four arches, Turkish triangles carry the drum, lead domes cover all"}),
)}
TYPLOGY = {"quarter": "single-domed neighbourhood mescit with one minaret",
           "revak": "domed mosque with a porch, an ablution court and two minarets",
           "imperial": "imperial mosque with semi-domes, an arcaded court and four minarets"}
ASHLAR, ASHLAR_DARK = (216, 208, 192, 255), (200, 192, 176, 255)
MARBLE, LEAD, IRON = (228, 224, 214, 255), (98, 106, 118, 255), (66, 68, 70, 255)
BRICK = (178, 116, 88, 255)
PALETTE = {
    "cauldron": IRON,
    "bath_cap": (150,165,172,255), "flue": BRICK, "faience": (32,131,144,255),
    "core_fill": (150, 140, 124, 255), "paving": ASHLAR,
    "wall": ASHLAR, "court_wall": ASHLAR, "pier": ASHLAR, "respond": ASHLAR,
    "column_base": MARBLE, "column_shaft": MARBLE, "capital": MARBLE,
    "great_arch": BRICK, "door_arch": BRICK, "window_arch": BRICK, "arcade_arch": BRICK,
    "sail": ASHLAR, "triangles": ASHLAR, "drum": ASHLAR, "dome": LEAD, "semi_dome": LEAD, "porch_dome": LEAD,
    "fountain_dome": LEAD, "gallery_roof": LEAD,
    "mihrab": MARBLE, "minbar": MARBLE, "fountain": MARBLE,
    "minaret_wall": ASHLAR, "sherefe": ASHLAR, "minaret_cap": LEAD, "finial": IRON,
}
# Cut stone and brick in lime mortar, marble for the fittings and the piers'
# capitals, lead over every dome and cone, iron for the alem finials.
SUBSTANCES = {"cauldron": "wrought-iron", "great_arch": "fired-clay-brick", "door_arch": "fired-clay-brick", "window_arch": "fired-clay-brick",
              "arcade_arch": "fired-clay-brick", "dome": "lead-sheet", "semi_dome": "lead-sheet",
              "porch_dome": "lead-sheet", "fountain_dome": "lead-sheet", "minaret_cap": "lead-sheet",
              "gallery_roof": "lead-sheet", "column_base": "marble", "column_shaft": "marble", "capital": "marble",
              "mihrab": "marble", "minbar": "marble", "fountain": "marble", "finial": "wrought-iron"}
DEFAULT_SUBSTANCE = "limestone"

REGION = "Anatolia and Rumelia"
PERIOD = "Classical Ottoman, 1517 to 1687"


def substances_for(form):
    return {"limestone", "fired-clay-brick", "marble", "lead-sheet", "wrought-iron"}


def build_document(request):
    return Mosque(request).compose()


def random_controls(product, rng):
    """Random controls: a variant, an even count of drum lights, a serefe count, and the plot that holds them."""
    variant = rng.choice(("quarter", "revak", "imperial"))
    bays = rng.choice((8, 10, 12, 14, 16, 18, 20, 22, 24))
    levels = rng.randint(1, 3)
    naves = 1 if variant == "quarter" else 2
    width = round(rng.uniform(16 + naves * 9.0, 16 + naves * 14.0))
    height = round(clamp(rng.uniform(1.15, 1.55) * width, 30, 72))
    depth = round(width * rng.uniform(1.0, 1.45) + (9.0 if variant != "quarter" else 0.0))
    return {"variant": variant, "bays": bays, "levels": levels, "width": width, "height": height, "depth": depth,
            "detail": rng.choice(DETAILS[:2])}


class Mosque(Coursed):
    """One Ottoman mosque, raised from one set of course lines to the alem of the last minaret."""
    PALETTE = PALETTE
    TIMBER_KINDS = frozenset()

    def compose(self):
        self.plan()
        self.paving()
        self.walls()
        self.supports()
        self.crown()
        self.inside()
        if self.variant != "quarter":
            self.court()
            self.porch()
        self.minarets()
        if any(self.request.parameters.get(k) for k in ('kagit','cark','tersane')):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln')):
                raise ValueError('kagit requires a vacant imperial 42 x 72 precinct')
            if self.request.parameters.get('tersane') and self.request.parameters.get('cark'):
                raise ValueError('tersane and cark share the east leat')
            from .kagit import mill
            mill(self)
            if self.request.parameters.get('tersane'):
                from .tersane import dockyard
                dockyard(self)
            if self.request.parameters.get('cark'):
                from .cark import cascade
                cascade(self)
        if self.request.parameters.get('deve'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('darphane','zincir','maslak','kantar','havuz','memlaha','koza','buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('deve needs the vacant imperial east bank')
            from .deve import works
            works(self)
        if self.request.parameters.get('darphane'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('zincir','maslak','kantar','havuz','memlaha','koza','buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('darphane needs the vacant imperial east bank')
            from .darphane import works
            works(self)
        if self.request.parameters.get('zincir'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('maslak','kantar','havuz','memlaha','koza','buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('zincir needs the vacant imperial east bank')
            from .zincir import works
            works(self)
        if self.request.parameters.get('maslak'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('kantar','havuz','memlaha','koza','buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('maslak needs the vacant imperial east bank')
            from .maslak import works
            works(self)
        if self.request.parameters.get('kantar'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('havuz','memlaha','koza','buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('kantar needs the vacant imperial east bank')
            from .kantar import works
            works(self)
        if self.request.parameters.get('havuz'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('memlaha','koza','buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('havuz needs the vacant imperial east bank')
            from .havuz import works
            works(self)
        if self.request.parameters.get('memlaha'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('koza','buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('memlaha needs the vacant imperial east bank')
            from .memlaha import works
            works(self)
        if self.request.parameters.get('koza'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('buzluk','tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('koza needs the vacant imperial east bank')
            from .koza import works
            works(self)
        if self.request.parameters.get('buzluk'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('tuzla','boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('buzluk needs the vacant imperial east bank')
            from .buzluk import works
            works(self)
        if self.request.parameters.get('tuzla'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('boyahane','fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('tuzla needs the vacant imperial east bank')
            from .tuzla import works
            works(self)
        if self.request.parameters.get('boyahane'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('fener','karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('boyahane needs the vacant imperial east bank')
            from .boyahane import works
            works(self)
        if self.request.parameters.get('fener'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('karhane','ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln','kagit','cark','tersane')):
                raise ValueError('fener needs the vacant imperial east bank')
            from .fener import lighthouse
            lighthouse(self)
        if self.request.parameters.get('karhane'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('ipek','rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln')):
                raise ValueError('karhane needs the vacant imperial east bank')
            from .karhane import icehouse
            icehouse(self)
        if self.request.parameters.get('ipek'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('rasat','sirat','kemer','pearl','imaret','karavan','hammam','kiln')):
                raise ValueError('ipek needs the vacant imperial east bank')
            from .ipek import silk
            silk(self)
        if self.request.parameters.get('rasat'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('sirat','kemer','pearl','imaret','karavan','hammam','kiln')):
                raise ValueError('rasat needs the vacant imperial east bank')
            from .rasat import observatory
            observatory(self)
        if self.request.parameters.get('sirat'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('kemer','pearl','imaret','karavan','hammam','kiln')):
                raise ValueError('sirat needs the vacant imperial east bank')
            from .sirat import crossing
            crossing(self)
        if self.request.parameters.get('kemer'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('pearl','imaret','karavan','hammam','kiln')):
                raise ValueError('kemer requires a vacant imperial 42 x 72 precinct')
            from .kemer import bridge
            bridge(self)
        if self.request.parameters.get('karavan'):
            if not (self.sails and self.d == 72 and self.w == 42) or any(
                    self.request.parameters.get(k) for k in ('pearl','imaret')):
                raise ValueError('karavan requires the vacant east court of the 42 x 72 imperial mosque')
            from .karavan import karavan
            karavan(self)
        if self.request.parameters.get('pearl'):
            if not (self.sails and self.d == 72 and self.w == 42) or self.request.parameters.get('imaret'):
                raise ValueError('pearl requires the vacant east court of the 42 x 72 imperial mosque')
            from .halvet import pearl
            pearl(self)
        if self.request.parameters.get('imaret'):
            if not (self.sails and self.d == 72 and self.w == 42):
                raise ValueError('imaret requires the 42 x 72 imperial sail court')
            from .imaret import imaret
            imaret(self)
        if self.request.parameters.get('kiln'):
            if not (self.sails and self.d == 72 and self.w == 42):
                raise ValueError('kiln requires the 42 x 72 imperial sail court')
        if self.request.parameters.get("hammam") or self.request.parameters.get('kiln'):
            from .imperial_baths import baths
            baths(self)
        return self.document({
            "typology": TYPLOGY[self.variant], "plan": "one room, one dome, qibla to the south",
            "dome_diameter": round(2 * self.rd, 3), "drum_lights": self.bays,
            "pier_square": round(2 * self.a, 3), "semi_dome_radius": round(self.rs, 3),
            "court_depth": round(self.court_d, 3), "sherefe": self.levels,
            "minarets": len(self.spots),
            "dome_crown": round(self.crown_h, 3), "region": REGION, "period": PERIOD, "spire_tip": round(self.h, 3),
        })

    # ---------------------------------------------------------------- plan
    def plan(self):
        name = self.form.name
        for key, size in (("width", "w"), ("height", "h"), ("depth", "d")):
            number(getattr(self, size), f"{name} {key}", *self.form.rules[key])
        self.bays = self.control("bays", *self.form.rules["bays"])
        if self.bays % 2:
            raise ValueError(f"{name} takes an even number of lights in the drum (8 to 24)")
        self.levels = self.control("levels", *self.form.rules["levels"])
        self.pitch, self.stretch = course_target(self.grade), stretcher_target(self.grade)
        self.y_f = .12
        T = self.T = clamp(.05 * self.w, .8, 1.6)             # thick stone walls
        self.x0, self.x1 = -(self.w / 2 - T), self.w / 2 - T  # inner faces, west and east
        # The naos: a square between the piers, the dome's square.
        naos = self.naos = self.w - 2 * T - (0 if self.variant == "quarter" else clamp(.36 * self.w, 9, 20))
        self.rs = clamp(.3 * naos, 3.0, 9.0)                  # the semi-domes' radius
        self.rd = clamp(naos / 2 - T * 1.7, 2.6, 11.0)        # the great dome's radius
        self.a = naos / 2 - T * .9                            # the piers stand on the corners of this square
        # From the qibla wall northward: the naos, its semi-domes, the porch, then the court.
        self.zq = self.d / 2 - T                              # the qibla wall's inner face
        self.z_n = self.zq - naos / 2 - T * .9 - self.rs_ext()
        self.porch_d = 4.5
        self.zc = self.z_n - naos / 2 - self.porch_d          # the porch's north edge, where the court begins
        self.z0 = -(self.d / 2 - T)                           # the court's north wall
        self.court_d = self.zc - self.z0
        least = 2.0 if self.variant == "quarter" else .55 * naos
        if not self.court_d >= least:
            raise ValueError(f"{name} requires depth between "
                             f"{naos + 2 * self.rs_ext() + self.porch_d + least + 2 * T + 1.6:.0f}"
                             f" and {self.form.rules['depth'][1]}")
        # Heights: the piers, the triangles, the drum, the dome; the minarets top the whole.
        r = self.r = clamp(.16 * self.rd, .24, .5)            # the column shafts of the arcades
        self.yp = clamp(.27 * self.h, 6.0, 16.0)              # the great piers and their arches springing
        self.tri = clamp(.09 * self.h, 1.0, 2.6)              # the Turkish triangles' rise
        self.hd = clamp(.14 * self.h, 2.2, 6.0)               # the drum
        self.crown_h = self.yp + self.tri + self.hd + self.rd * .92
        if not self.crown_h <= .72 * self.h:                  # the minarets crown the whole, as they do
            raise ValueError(f"{name} requires height between {self.crown_h / .72:.0f} and {self.form.rules['height'][1]}")
        self.wall_top = self.yp + clamp(.2 * self.h, 2.0, 5.0)
        self.court_top = self.wall_top * .82
        # The minarets: round, tapering, with a serefe at every level.
        self.mr = clamp(.045 * self.w, .85, 1.6)              # the shaft's radius at the foot
        self.mh = self.h
        self.cap = clamp(.14 * self.h, 3.0, 7.0)              # the conical cap
        self.g = clamp(.1 * self.w, 2.4, 4.2)                 # the arcade's depth round the court
        self.walk = self.request.parameters.get("muezzin", False)
        self.sails = (self.variant == "imperial" and self.w >= 40 and self.court_d >= 32)

        if self.walk and not (self.sails and self.w >= 42 and self.h >= 54 and self.levels == 2):
            raise ValueError("muezzin requires imperial sails, width >=42, height >=54 and two galleries")

    def rs_ext(self):
        """How far the semi-domes reach past the naos square."""
        return self.rs * .62 if self.variant == "imperial" else 0.0

    # ------------------------------------------------------------- members
    def paving(self):
        """One step of paving under the whole mosque."""
        self.ashlar("paving", (0, self.y_f / 2, 0), (self.x1 - self.x0, self.y_f, self.d - 2 * self.T))

    def arch_ring(self, role, axis, along, cross, half, spring, ring, opening_id, lift=0.0, thick=.3, tier=None):
        """A bare arch of brick voussoirs between two supports: horseshoe when ``lift`` is set, otherwise round."""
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
                params = {"opening_id": opening_id}
                if tier:
                    params["tier"] = tier
                self.mesh(role, profile, unit="voussoir", construction="ashlar voussoir arch", host_id=host,
                          course=index, **params)
        return host

    def row(self, role, axis, along, cross, length, thick, y0, y1, **params):
        """A straight wall in one lift, cut into stones no longer than a stretcher."""
        count, step = max(1, math.ceil(length / 1.45)), length / max(1, math.ceil(length / 1.45))
        lifts = max(1, math.ceil((y1 - y0) / .75))
        build = params.pop("construction", "ashlar stack")
        for lift in range(lifts):
            a, b = y0 + (y1 - y0) * lift / lifts, y0 + (y1 - y0) * (lift + 1) / lifts
            for index in range(count):
                t = along - length / 2 + step * (index + .5)
                if axis == "x":
                    position, dims = (t, (a + b) / 2, cross), (step, b - a, thick)
                else:
                    position, dims = (cross, (a + b) / 2, t), (thick, b - a, step)
                self.add(role, position, dims, construction=build, stone_index=index, course=lift, **params)

    def ring_boxes(self, role, cx, cz, hx, hz, thick, y0, y1, **params):
        """Four walls of a rectangular ring in one lift."""
        for sign in (-1, 1):
            self.row(role, "x", cx, cz + sign * (hz - thick / 2), 2 * hx, thick, y0, y1, **params)
            self.row(role, "z", cz, cx + sign * (hx - thick / 2), 2 * (hz - thick), thick, y0, y1, **params)

    def column(self, x, z):
        """A slender marble column: plinth, torus, tapering shaft, and the impost the arch springs from."""
        self.add("column_base", (x, self.y_f + .07, z), (2.6 * self.r, .14, 2.6 * self.r), construction="marble plinth")
        self.drum("column_base", x, z, self.y_f + .14, self.y_f + .3, 1.2 * self.r, self.r, sides=16,
                  construction="ashlar stack", unit="drum")
        foot, head = self.y_f + .3, self.y_f + 2.35
        self.lathe("column_shaft", x, z, [(foot, self.r), (foot + (head - foot) * .5, .94 * self.r), (head, .8 * self.r)], sides=16)
        self.frustum("capital", x, z, head, self.y_f + 2.6, .9 * self.r, 1.9 * self.r, sides=8,
                     rot=TAU / 16, rise=.25, construction="impost capital")

    def walls(self):
        """The perimeter walls with two rows of arched windows, the qibla wall, and the court wall."""
        w = self.x1 - self.x0
        runs = [("x", 0, self.z0 - self.T / 2, w), ("x", 0, self.zq + self.T / 2, w),
                ("z", (self.z0 + self.zq) / 2, self.x0 - self.T / 2, self.zq - self.z0 + self.T),
                ("z", (self.z0 + self.zq) / 2, self.x1 + self.T / 2, self.zq - self.z0 + self.T)]
        if self.variant != "quarter":                     # the court wall between court and naos
            runs.append(("x", 0, self.zc, w))
        for axis, along, cross, length in runs:
            voids = Lights(self.y_f)
            if abs(cross - (self.z0 - self.T / 2)) < 1e-6:      # the entrance gate on the axis
                voids.arch(0, clamp(.05 * self.w, 1.1, 1.8), self.y_f, self.y_f + 3.2, .3, "gate",
                           role="door_arch", lift=.25)
            elif self.sails and axis == "x" and cross == self.zc:
                voids.arch(0, 1.8, self.y_f, 3.4, .32, "prayer", role="door_arch")
                for k in (-2, -1, 1, 2):
                    for name, sill in (("low", 1.52), ("up", self.wall_top - 4)):
                        voids.arch(k*self.naos/4, 1.2, sill, sill+1.8, .24, f"win.{name}.court.{k}", role="window_arch")
            elif abs(cross - (self.zq + self.T / 2)) < 1e-6:
                pass                                            # the qibla wall carries the mihrab, not windows
            else:
                if axis == 'z' and cross > 0 and (any(self.request.parameters.get(k) for k in ('kagit','cark','tersane'))):
                    voids.arch(-23.4, 1.25, self.y_f, 3, .32, 'paper.gate', role='door_arch')
                if axis == 'z' and cross > 0 and (self.request.parameters.get('deve') or self.request.parameters.get('darphane') or self.request.parameters.get('zincir') or self.request.parameters.get('maslak') or self.request.parameters.get('kantar') or self.request.parameters.get('havuz') or self.request.parameters.get('memlaha') or self.request.parameters.get('koza') or self.request.parameters.get('buzluk') or self.request.parameters.get('tuzla') or self.request.parameters.get('boyahane') or self.request.parameters.get('fener') or self.request.parameters.get('karhane') or self.request.parameters.get('ipek') or self.request.parameters.get('sirat') or self.request.parameters.get('rasat')):
                    voids.arch(-23.4, 1.25, self.y_f, 3, .32, 'sirat.gate', role='door_arch')
                if axis == 'z' and cross > 0 and self.request.parameters.get('kemer'):
                    voids.arch(-23.4, 1.25, self.y_f, 3, .32, 'kemer.gate', role='door_arch')
                if axis == 'z' and cross > 0 and self.request.parameters.get('karavan'):
                    voids.arch(-23.4, 1.25, self.y_f, 3, .32, 'han.gate', role='door_arch')
                if axis == 'z' and cross > 0 and self.request.parameters.get('pearl'):
                    voids.arch(-23.4, 1.25, self.y_f, 3, .32, 'pearl.gate', role='door_arch')
                if axis == 'z' and cross > 0 and self.request.parameters.get('imaret'):
                    voids.arch(-23.4, 1.25, self.y_f, 3, .32, 'soup.gate', role='door_arch')
                if axis == 'z' and cross < 0 and self.request.parameters.get('kiln'):
                    voids.arch(-23.4, 1.25, self.y_f, 3, .32, 'steam.gate', role='door_arch')
                half = clamp(.045 * self.w, .7, 1.2)
                lower, upper = self.y_f + 1.4, self.wall_top - 2.2
                for k in (-2, -1, 0, 1, 2):                     # two rows of round-arched windows
                    voids.arch(k * self.naos / 4, half, lower, lower + 1.8, .24, f"win.low.{round(cross,1)}.k{k}", role="window_arch")
                    voids.arch(k * self.naos / 4, half, upper, upper + 1.8, .24, f"win.up.{round(cross,1)}.k{k}", role="window_arch")
            self.wall("wall", axis, along, cross, length, 0, self.wall_top, voids, part="perimeter")

    def supports(self):
        """Four great piers on the corners of the square, and the columns of the arcades."""
        T = self.T
        pw = clamp(.13 * self.naos, .9, 2.6)
        for sx in (-1, 1):
            for sz in (-1, 1):
                self.ashlar("pier", (sx * self.a, (self.y_f + self.yp) / 2, self.z_n + sz * self.a),
                            (pw, self.yp - self.y_f, pw), corner=f"{sx:+d}{sz:+d}")
        self.stack("respond", 0, self.y_f, self.zq - .6 * self.r, 1.6 * self.r, 1.2 * self.r,
                   self.yp - self.y_f, construction="ashlar stack", unit="drum")
        pw = clamp(.13 * self.naos, .9, 2.6)
        span = 2 * self.a - pw
        for axis, along, cross in (("x", 0.0, self.z_n + self.a), ("x", 0.0, self.z_n - self.a),
                                   ("z", self.z_n, self.a), ("z", self.z_n, -self.a)):
            half = span / 2 - .2
            self.arch_ring("great_arch", axis, along, cross, half, self.yp, .3,
                           f"great.{axis}.{along:.1f}.{cross:.1f}", thick=.45)

    def triangles(self):
        """Turkish triangles: three stepped courses corbelling the square out to the drum's circle."""
        T = self.T
        steps = 3
        for k in range(steps):
            share = 1 - (1 - self.rd / (self.a - T * .55)) * (k + 1) / steps
            half = (self.a - T * .55) * max(share, self.rd / (self.a - T * .55))
            y0 = self.yp + self.tri * k / steps
            self.ring_boxes("triangles", 0, self.z_n, half, half, T * .8, y0, y0 + self.tri / steps,
                            construction="ashlar running bond", step=k + 1)

    def crown(self):
        """The drum and the great lead dome, and in the imperial plan the semi-domes and corner domes."""
        self.triangles()
        base = self.yp + self.tri
        lights = []
        for k in range(self.bays):
            theta = TAU * k / self.bays
            # the lights leave solid drum between them: their gaps never take more than four fifths of a bay
            half = max(.2, min(clamp(.11 * self.rd, .35, .9),
                               .8 * (self.rd - self.T * .4) * TAU / (2 * self.bays) - .26))
            lights.append((theta, base + 1.2, half,
                           base + 1.2 + clamp(.2 * self.rd, 1.2, 2.2), .26, f"drum.{k}"))
        self.curved("drum", (0, self.z_n), self.rd, base - .12, base + self.hd, lights=lights, thick=self.T * .8)
        top, _ = self.dome("dome", (0, self.z_n), base + self.hd - .12, self.rd - self.T * .6, self.T * .9)
        self.crown_top = top
        self.drum_base = base
        if self.variant == "imperial":
            for sz, role in ((1, "north"), (-1, "south")):
                if self.sails:
                    # Open the two exedrae away from the square on pierced curved beds.
                    center = (0, self.z_n + sz*self.a)
                    arc = (0, math.pi) if sz > 0 else (-math.pi, 0)
                    radius = self.rs - self.T*.7
                    lights = [(sz*math.pi/2 + i*.94, 0, 1.65, 4.2, .3, f"exedra.{sz}.{i}")
                              for i in (-1, 0, 1)]
                    self.curved("respond", center, radius, 0, self.yp, lights, arc, thick=1.28)
                    self.dome("semi_dome", center, self.yp, radius, 1.28, arc=arc)
                    continue
                zm = self.z_n + sz * (self.a + self.rs * .62)
                start = len(self.placements)
                self.dome("semi_dome", (0, zm), self.yp, self.rs - self.T * .7, self.T * .8, arc=(0.0, math.pi))
                self.turn_by(start, math.pi / 2 if sz > 0 else -math.pi / 2, 0, zm)
            corner = self.naos / 2 - 1.9
            for sx in (-1, 1):
                for sz in (-1, 1):
                    self.dome("porch_dome", (sx * corner, self.z_n + sz * corner), self.yp,
                              self.rs * .52 - self.T * .6, self.T * .8)

    def inside(self):
        """The mihrab on the qibla wall, the minbar to its right, and the sultan's gallery seat."""
        reach = self.zq
        half = clamp(self.rd * .34, .9, 1.8)
        mid = reach - .35
        for side in (-1, 1):                              # jambs either side of the recess
            self.add("mihrab", (side * (half + .2), self.y_f + 1.6, mid), (.4, 3.2, .9),
                     construction="marble jamb")
        self.arch_ring("mihrab", "x", 0, mid, half, self.y_f + 2.6, .2, "mihrab.arch", lift=.25, thick=.4)
        self.add("mihrab", (0, self.y_f + 1.0, mid - .3), (min(half * 1.6, 3.0), 2.0, .22),
                 construction="mosaic panel", material=(186, 152, 74, 255))
        # the minbar: six steps and a little pedimented canopy, to the right of the mihrab
        x = -(self.a * .9)
        stair_z = self.zq - 2.6
        for k in range(6):                                # the stair climbs toward the wall
            self.add("minbar", (x, self.y_f + .35 * (k + .5), stair_z + .3 * k),
                     (1.2, .35, 2.4 - .3 * k), construction="marble step")
        platform = self.y_f + 2.1
        self.add("minbar", (x, platform + .1, stair_z + 1.8), (1.6, .2, 1.2), construction="marble platform")
        for sx in (-1, 1):
            self.lathe("minbar", x + sx * .65, stair_z + 2.15, [(platform + .2, .14), (platform + .9, .12)], sides=8)
        self.frustum("minbar", x, stair_z + 2.15, platform + .9, platform + 1.5, .85, .3, sides=4, rot=math.pi / 4,
                     rise=.6, construction="minbar canopy")

    def court(self):
        """The ablution court: in the imperial plan an arcade of domed bays round it, and the fountain."""
        cx = 0.0
        cz = (self.z0 + self.zc) / 2
        hx, hz = self.x1 - self.x0, self.zc - self.z0
        hx = max(hx - 2 * self.g, self.naos * .5)
        if self.sails:
            self.sail_court()
        elif self.variant == "imperial":                    # an arcade of domed bays along the three free edges
            step = clamp(self.naos / 5, 3.0, 4.6)
            zs = list(np.linspace(self.z0 + self.g + 1.0, self.zc - 1.0,
                                  max(2, round((self.zc - self.z0 - self.g - 2.0) / step) + 1)))
            self.arcade_run("z", self.x0 + self.g / 2, zs)
            self.arcade_run("z", self.x1 - self.g / 2, zs)
            xs = list(np.linspace(self.x0 + self.g + 1.0, self.x1 - self.g - 1.0,
                                  max(2, round((hx - self.g - 2.0) / step) + 1)))
            self.arcade_run("x", self.z0 + self.g / 2, xs)
        if self.walk:
            from .muezzin import fountain
            fountain(self, cz)
        else:
            fr = clamp(.11 * self.w, 1.6, 3.0)
            self.radial("fountain", (cx, cz), max(fr - .5, .6), fr, self.y_f, self.y_f + 1.9, faces=8)
            self.dome("fountain_dome", (cx, cz), self.y_f + 1.85, fr - .35, .22)
            self.add("fountain", (cx, self.y_f + .65, cz), (2.4, 1.3, 2.4), construction="octagonal fountain", material=MARBLE)
            for k in range(8):                            # the taps
                a = TAU * k / 8 + TAU / 16
                self.drum("fountain", cx + (fr - .1) * math.cos(a), cz + (fr - .1) * math.sin(a),
                          self.y_f + 1.0, self.y_f + 1.3, .12, .1, sides=6, construction="brass tap")

    def sail_court(self):
        """Spherical sails cut on four planes; each edge is a two-metre semicircle."""
        import trimesh

        spring = self.y_f + 2.6
        feet, edges = set(), set()
        for i, j in SAIL_BAYS:
            x, z = 4*i, self.z0 + 7 + 4*j
            for sign in (-2, 2):
                edges.add(("x", x, z+sign))
                edges.add(("z", z, x+sign))
                feet.update([(x+sign, z-2), (x+sign, z+2)])
            # A single crown key; adjacent stones share exact radial heights.
            for u in range(9):
                for v in range(9):
                    vertices = []
                    for a in (4*u/9-2, 4*(u+1)/9-2):
                        for b in (4*v/9-2, 4*(v+1)/9-2):
                            y = spring + math.sqrt(max(0, 8-a*a-b*b))
                            vertices.extend([(x+a, y, z+b), (x+a, y+.28, z+b)])
                    self.mesh("sail", trimesh.convex.convex_hull(vertices), bay=(i,j),
                              stone=(u,v), construction="spherical sail vault")
        for x, z in sorted(feet):
            self.column(x, z)
        for k, (axis, along, cross) in enumerate(sorted(edges)):
            self.arch_ring("arcade_arch", axis, along, cross, 1.72, spring, .28,
                           f"sail.{k}", thick=.36)

    def arcade_run(self, axis, cross, marks):
        """One run of the court arcade: columns, arches, and a small dome over each bay."""
        for k, along in enumerate(marks):
            if axis == "z":
                self.column(cross, along)
            else:
                self.column(along, cross)
        for a, b in zip(marks, marks[1:]):
            half = (b - a) / 2 - .2
            mid = (a + b) / 2
            if half < .4:
                continue
            if axis == "z":
                self.arch_ring("arcade_arch", "z", mid, cross, half, self.y_f + 2.6, .18,
                               f"revak.{round(cross, 2)}.{round(mid, 2)}")
                dome_at = (cross, mid)
            else:
                self.arch_ring("arcade_arch", "x", mid, cross, half, self.y_f + 2.6, .18,
                               f"revak.{round(cross, 2)}.{round(mid, 2)}")
                dome_at = (mid, cross)
            top = self.y_f + 2.6 + half + .18
            self.ring_boxes("drum", dome_at[0], dome_at[1], half + .2, half + .2, .3, top - .2, top + .25,
                            construction="ashlar running bond", unit="ashlar")
            self.dome("porch_dome", dome_at, top + .15, half, .2)

    def porch(self):
        """The five-bay porch before the entrance, each bay under its own little dome."""
        span = min(self.naos, self.x1 - self.x0 - 2 * self.g)
        zs = list(np.linspace(-span / 2, span / 2, 6))
        depth = self.porch_d
        cz = self.zc - depth / 2
        for x in zs:
            self.column(x, cz)
        for a, b in zip(zs, zs[1:]):
            half = (b - a) / 2 - .2
            mid = (a + b) / 2
            self.arch_ring("arcade_arch", "x", mid, cz, half, self.y_f + 2.6, .18, f"porch.{round(mid, 2)}")
            top = self.y_f + 2.6 + half + .18
            self.ring_boxes("drum", mid, cz, half + .2, half + .2, .3, top - .2, top + .25,
                            construction="ashlar running bond", unit="ashlar")
            self.dome("porch_dome", (mid, cz), top + .15, half, .2)
        for sx in (-1, 1):                                # respond walls at the ends
            self.ashlar("respond", (sx * (span / 2 + .2), self.y_f + 1.6, cz), (self.T, 3.2, depth), part="porch")

    def minaret_places(self):
        """Where the pencil minarets stand: one, two or four at the court's corners."""
        south = [(self.x0 + self.mr + .3, self.z0 + self.mr + .3), (self.x1 - self.mr - .3, self.z0 + self.mr + .3)]
        north = [(self.x0 + self.mr + .3, self.zc - self.mr - .3), (self.x1 - self.mr - .3, self.zc - self.mr - .3)]
        if self.variant == "quarter":
            return south[:1]
        if self.variant == "revak":
            return south
        if self.walk:
            south = [(s*(self.x1-2.5), self.z0+2.5) for s in (-1,1)]
        return south + north

    def minarets(self):
        """Round tapering shafts, a ringed serefe at every level, conical lead caps and alem finials."""
        spots = self.minaret_places()
        self.spots = spots
        for k, (mx, mz) in enumerate(spots):
            host_top = self.mh - self.cap - 1.0                # room under the alem for the ball
            if self.walk and k < 2:
                from .muezzin import tower
                tower(self, k, mx, mz, host_top)
            else:
                self.ring("minaret_wall", mx, mz, self.mr, self.mr * .55, 0.0, host_top, top_radius=self.mr * .8,
                          gaps=((math.pi / 2, .45, self.y_f + 2.0, self.y_f + 3.4),) if k == 0 else ())
                for level in range(self.levels):
                    y = host_top * (1 - (level + .5) / self.levels)
                    self.ring("sherefe", mx, mz, self.mr + .08, .26, y - .3, y + .2, top_radius=self.mr + .38,
                              balcony=level + 1)
            self.ring("minaret_cap", mx, mz, self.mr * .82, .22, host_top - .1, host_top + self.cap * .45,
                      top_radius=self.mr * .5, cone="lower")
            self.ring("minaret_cap", mx, mz, self.mr * .5, .18, host_top + self.cap * .45 - .05,
                      host_top + self.cap, top_radius=self.mr * .12, cone="upper")
            ball_top = host_top + self.cap + .3
            self.drum("finial", mx, mz, host_top + self.cap - .05, ball_top, .3, .22, sides=8,
                      construction="alem ball", material=IRON)
            self.add("finial", (mx, (ball_top - .12 + self.mh) / 2, mz), (.14, self.mh - ball_top + .12, .14),
                     construction="iron alem", material=IRON)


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


def self_pier_top(placements):
    piers = _select(placements, "pier")
    return max((float(_hi(p)[1]) for p in piers), default=0.0)


def rule_checks(document, form):
    """Rules of the Ottoman mosque, measured from the members after any metadata is stripped."""
    placements = document.placements
    if document.request.parameters.get('tersane'):
        from .tersane import intact as dock_intact
        yield ('tersane', dock_intact(placements), 'Twin naval slips', 'Broken arsenal', [])
    if document.request.parameters.get('cark'):
        from .cark import intact as cascade_intact
        yield ('cark', cascade_intact(placements), 'Three wheel cascade', 'Broken cascade', [])
    if any(document.request.parameters.get(k) for k in ('kagit','cark','tersane')):
        from .kagit import intact as paper_intact
        yield ('kagit', paper_intact(placements), 'Paper mill and drying courts', 'Broken paper works', [])
    if document.request.parameters.get('deve'):
        from .deve import intact
        yield ('deve', intact(placements), 'Caravan market', 'Broken supply or market bay', [])
    if document.request.parameters.get('darphane'):
        from .darphane import intact
        yield ('darphane', intact(placements), 'Imperial mint', 'Lost arch key, drive or headrace', [])
    if document.request.parameters.get('zincir'):
        from .zincir import intact
        yield ('zincir', intact(placements), 'Arsenal sea gate', 'Lost key, chain or boom', [])
    if document.request.parameters.get('maslak'):
        from .maslak import intact as pressure_intact
        yield ('maslak', pressure_intact(placements), 'Pressure bridge', 'Broken siphon', [])
    if document.request.parameters.get('kantar'):
        from .kantar import intact as han_intact
        yield ('kantar', han_intact(placements), 'Caravan hoist', 'Broken khan', [])
    if document.request.parameters.get('havuz'):
        from .havuz import intact as dock_intact
        yield ('havuz', dock_intact(placements), 'Admiralty docks', 'Broken dockyard', [])
    if document.request.parameters.get('memlaha'):
        from .memlaha import intact as gardens_intact
        yield ('memlaha', gardens_intact(placements), 'Salt gardens', 'Broken salt galleries', [])
    if document.request.parameters.get('koza'):
        from .koza import intact as han_intact
        yield ('koza', han_intact(placements), 'Silk han', 'Broken caravan route', [])
    if document.request.parameters.get('buzluk'):
        from .buzluk import intact as ice_intact
        yield ('buzluk', ice_intact(placements), 'Ice viaduct', 'Broken cold store', [])
    if document.request.parameters.get('tuzla'):
        from .tuzla import intact as salt_intact
        yield ('tuzla', salt_intact(placements), 'Salt customs', 'Broken saltworks', [])
    if document.request.parameters.get('boyahane'):
        from .boyahane import intact as dye_intact
        yield ('boyahane', dye_intact(placements), 'Steam rotundas', 'Broken dye train', [])
    if document.request.parameters.get('fener'):
        from .fener import intact as light_intact
        yield ('fener', light_intact(placements), 'Harbour light', 'Interrupted drive or ascent', [])
    if document.request.parameters.get('karhane'):
        from .karhane import intact as ice_intact
        yield ('karhane', ice_intact(placements), 'Ice wells', 'Broken ice chain', [])
    if document.request.parameters.get('ipek'):
        from .ipek import intact as silk_intact
        yield ('ipek', silk_intact(placements), 'Silk galleries', 'Broken dye court', [])
    if document.request.parameters.get('rasat'):
        from .rasat import intact as instrument_intact
        yield ('rasat', instrument_intact(placements), 'Meridian observatory', 'Broken instrument or feeder', [])
    if document.request.parameters.get('sirat'):
        from .sirat import intact as crossing_intact
        yield ('sirat', crossing_intact(placements), 'Gorge han', 'Broken caravan crossing', [])
    if document.request.parameters.get('kemer'):
        from .kemer import intact as bridge_intact
        yield ('kemer', bridge_intact(placements), 'Double road and water bridge', 'Broken bridge', [])
    if document.request.parameters.get('karavan'):
        from .karavan import intact as han_intact
        yield ('karavan', han_intact(placements), 'Two stable ranges and feeder', 'Broken caravanserai', [])
    if document.request.parameters.get('pearl'):
        from .halvet import intact as pearl_intact
        yield ('pearl', pearl_intact(placements), 'Nine pierced domes and furnace', 'Broken bathhouse', [])
    if document.request.parameters.get('imaret'):
        from .imaret import intact as kitchen_intact
        yield ('imaret', kitchen_intact(placements), 'Six hearths and arcade', 'Broken kitchen range', [])
    if document.request.parameters.get('kiln'):
        from .imperial_baths import service_intact
        yield ('kiln', service_intact(placements), 'Stokehouse and stair', 'Broken thermal service range', [])
    if document.request.parameters.get("hammam") or document.request.parameters.get('kiln'):
        from .imperial_baths import intact
        yield ("hammam", intact(placements), "Complete thermal vaults", "Missing dome stone or flue key", [])
    wanted = document.request.bays if document.request.bays is not None else form.controls["bays"]
    storeys = document.request.levels if document.request.levels is not None else form.controls["levels"]
    built_variant = next((str(p.parameters.get("style")) for p in placements if p.parameters.get("style")), "")
    domes = _select(placements, "dome")
    arches = _select(placements, "great_arch")
    piers = _select(placements, "pier")
    tri = _select(placements, "triangles")
    minarets = _select(placements, "minaret_wall")
    lights = [p for p in _select(placements, "window_arch") if str(p.parameters.get("opening_id", "")).startswith("drum.")
              and p.parameters.get("unit") == "voussoir"]
    apex = max((float(_hi(p)[1]) for p in domes), default=0.0)
    centre = float(np.mean([p.position[2] for p in domes])) if domes else 0.0

    # 1. Four piers carry four arches, Turkish triangles carry the drum, and the dome covers the square.
    steps = defaultdict(int)
    for p in tri:
        if "step" in p.parameters:
            steps[p.parameters["step"]] += 1
    dome_centre = float(np.mean([p.position[0] for p in domes])) if domes else 9e9
    ok = (len(_groups(arches)) == 4 and len(_groups(piers)) == 4
          and all(steps[k] >= 8 for k in (1, 2, 3))
          and domes and abs(dome_centre) < .05 * 30 and lights and len(_groups(lights)) == wanted)
    yield ("great_dome_over_the_square", ok, "Four piers carry four arches, triangles carry the drum, the dome covers the square.",
           "The dome has left the square of its piers, or the drum has lost lights.",
           [p.id for p in domes + arches + tri] * (not ok))

    # 2. The drum's lights are evenly spaced round it.
    rings = _groups(lights)
    def bearing(group):                               # a circular mean: the lights straddle the wrap
        xs = sum(math.cos(math.atan2(float(p.position[2]) - centre, float(p.position[0]))) for p in group)
        zs = sum(math.sin(math.atan2(float(p.position[2]) - centre, float(p.position[0]))) for p in group)
        return math.atan2(zs, xs) % TAU
    angles = sorted(bearing(g) for g in rings.values())
    gaps = [b - a for a, b in zip(angles, angles[1:])] + ([angles[0] + TAU - angles[-1]] if angles else [])
    ok = len(rings) >= 8 and gaps and max(gaps) - min(gaps) < .04
    yield ("drum_lights_even", ok, "The drum's arched lights are evenly spaced round it.",
           "The drum's lights are uneven, or a light is missing.",
           [p.id for p in lights] * (not ok))

    # 3. The imperial plan flanks its dome with semi-domes and fills its corners with lesser ones.
    if document.request.variant in ("auto", "random", "imperial") and built_variant == "imperial":
        semis = _groups(_select(placements, "semi_dome"))
        corners = _groups(_select(placements, "porch_dome"))
        north = [g for g in semis.values()
                 if abs(float(np.mean([p.position[0] for p in g]))) < .1 * 30
                 and float(np.mean([p.position[2] for p in g])) > centre + .2]
        south = [g for g in semis.values()
                 if abs(float(np.mean([p.position[0] for p in g]))) < .1 * 30
                 and float(np.mean([p.position[2] for p in g])) < centre - .2]
        over = [p for g in list(semis.values()) + list(corners.values()) for p in g
                if float(_hi(p)[1]) > apex + .05]
        pier_top = self_pier_top(placements)
        sunken = [p.id for g in semis.values()
                  if min(float(_lo(p)[1]) for p in g) < pier_top - .8 or min(float(_lo(p)[1]) for p in g) > pier_top + .5
                  for p in g]
        ok = len(north) >= 1 and len(south) >= 1 and len(corners) >= 4 and not over and not sunken
        yield ("semi_domes_flank_the_square", ok, "A semi-dome flanks the great dome toward the qibla and the entrance, and lesser domes fill the corners.",
               "The semi-domes have left the great dome's axis, a corner dome is missing, or one rises above it.",
               [p.id for g in list(semis.values()) + list(corners.values()) for p in g] * (not ok))

    # 4. The minarets: round, tapering, a serefe at every level, a conical cap, and taller than the dome.
    spots = _groups(minarets)
    sherefe = _groups(_select(placements, "sherefe"))
    caps = _select(placements, "minaret_cap")
    finials = _select(placements, "finial")
    wanted_n = {"quarter": 1, "revak": 2, "imperial": 4}.get(built_variant, 1)
    tapering, ringed, capped = 0, 0, 0
    base_y = 14 if (document.request.parameters.get("kemer") or document.request.parameters.get("sirat")) else 0
    if document.request.parameters.get("tersane"):
        base_y = 4.6
    if document.request.parameters.get("havuz") or document.request.parameters.get("kantar") or document.request.parameters.get("maslak") or document.request.parameters.get("zincir") or document.request.parameters.get("deve") or document.request.parameters.get("darphane"):
        base_y = 4.58
    if document.request.parameters.get("karhane"):
        base_y = 12.5
    for host, stones in spots.items():
        r_lo = max(float(_hi(p)[0]) - float(_lo(p)[0]) for p in stones if float(_lo(p)[1]) < base_y + 2.0)
        r_hi = max(float(_hi(p)[0]) - float(_lo(p)[0]) for p in stones if float(_hi(p)[1]) > base_y + (apex-base_y) * .75)
        if 0 < r_hi < r_lo:
            tapering += 1
        top = max(float(_hi(p)[1]) for p in stones)
        cx, _, cz = np.mean([p.position for p in stones], axis=0)
        mine = [g for g in sherefe.values()
                if min(math.hypot(p.position[0]-cx, p.position[2]-cz) for p in g) < 2.5]
        if len(mine) == storeys:
            ringed += 1
        if caps and finials and top > apex:
            capped += 1
    ok = (len(spots) == wanted_n and tapering == wanted_n and ringed == wanted_n
          and capped == wanted_n and all(max(float(_hi(p)[1]) for p in s) > apex for s in spots.values()))
    yield ("minarets_over_the_court", ok, "Round tapering minarets with a serefe at every level rise taller than the dome.",
           "A minaret is missing, does not taper, has lost a serefe, or is no taller than the dome.",
           [p.id for s in spots.values() for p in s] * (not ok))

    if document.request.parameters.get("muezzin"):
        from .muezzin import intact
        yield ("muezzin_walk", intact(placements), "Twin stairs and fountain intact.",
               "Lost tread, landing, corbel, parapet or fountain stone.", [])

    # 5. The court keeps its fountain, and in the imperial plan its arcade of domed bays.
    if document.request.variant in ("auto", "random", "revak", "imperial") and built_variant != "quarter":
        fountains = _select(placements, "fountain_dome")
        fountain = [p for p in _select(placements, "fountain") if p.parameters.get("construction") == "octagonal fountain"]
        revak = _groups(_select(placements, "arcade_arch"))
        court_x = float(np.mean([p.position[0] for p in fountain])) if fountain else 9e9
        court_z = float(np.mean([p.position[2] for p in fountain])) if fountain else 9e9
        ok = (bool(fountains) and len(_groups(fountains)) == 1 and bool(fountain)
              and abs(court_x) < .09 * form.defaults[0] and (len(revak) >= 8 if built_variant == "imperial" else True))
        yield ("court_with_fountain", ok, "The ablution fountain stands centred in its court, the imperial court arcaded round it.",
               "The fountain has left the court, or the imperial arcade has lost its bays.",
               [p.id for p in fountain + fountains] * (not ok))

    # 6. The mihrab stands on the qibla axis with the minbar beside it.
    mihrabs = _select(placements, "mihrab")
    minbars = _select(placements, "minbar")
    axis_x = float(np.mean([p.position[0] for p in mihrabs])) if mihrabs else 9e9
    on_axis = [p for p in mihrabs if abs(float(p.position[0])) < .3]
    ok = (mihrabs and on_axis and minbars
          and max(abs(float(p.position[0]) - axis_x) for p in minbars) < 9e9
          and max(float(_hi(p)[2]) for p in mihrabs) > centre + .2)
    yield ("mihrab_on_the_qibla_axis", ok, "The mihrab stands on the qibla axis with the minbar beside it.",
           "The mihrab has left the qibla wall, or the minbar is missing.",
           [p.id for p in mihrabs + minbars] * (not ok))

    # 7. Two rows of windows light the walls.
    lower = [p for p in _select(placements, "window_arch") if str(p.parameters.get("opening_id", "")).startswith("win.low.")]
    upper = [p for p in _select(placements, "window_arch") if str(p.parameters.get("opening_id", "")).startswith("win.up.")]
    ok = len(_groups(lower)) >= 8 and len(_groups(upper)) >= 8
    yield ("two_rows_of_windows", ok, "Two rows of round-arched windows light the walls.",
           "A row of windows is missing from the walls.",
           [p.id for p in lower + upper] * (not ok))

    # 8. The entrance porch carries its little domes (the larger plans).
    if document.request.variant in ("auto", "random", "revak", "imperial") and built_variant != "quarter":
        porch = [g for g in _groups(_select(placements, "arcade_arch")).values()
                 if str(g[0].parameters.get("opening_id", "")).startswith("porch.")]
        porch_domes = _groups(_select(placements, "porch_dome"))
        ok = len(porch) >= 5 and len(porch_domes) >= 5
        yield ("porch_of_domed_bays", ok, "The entrance porch runs in bays, each under its own little dome.",
               "The porch has lost a bay or its domes.",
               [p.id for g in porch for p in g] * (not ok))


Mosque.module = sys.modules[__name__]


SAIL_BAYS = tuple((i,j) for i in range(-3,4) for j in range(6) if not j or abs(i)==3)


def intact_sails(placements):
    actual = {(tuple(p.parameters["bay"]), tuple(p.parameters["stone"]))
              for p in placements if p.role == "sail"}
    return actual == {(bay, (u,v)) for bay in SAIL_BAYS for u in range(9) for v in range(9)}


def avlu_clear(m, boxes):
    """Walk from gate around either side of fountain to prayer hall, and along both revaks."""
    bounds = np.asarray(boxes)
    if m.request.parameters.get("kemer") or m.request.parameters.get("sirat"):
        bounds = bounds - (0,14,0)
    if m.request.parameters.get("tersane"):
        bounds = bounds - (0,4.6,0)
    if m.request.parameters.get("havuz") or m.request.parameters.get("kantar") or m.request.parameters.get("maslak") or m.request.parameters.get("zincir") or m.request.parameters.get("deve") or m.request.parameters.get("darphane"):
        bounds = bounds - (0,4.58,0)
    if m.request.parameters.get("karhane"):
        bounds = bounds - (0,12.5,0)
    def free(x0, x1, z0, z1):
        return not np.any(np.all((bounds[:,0] < [x1,2.25,z1]) & (bounds[:,1] > [x0,.14,z0]), axis=1))
    return (free(-.65,.65,m.z0-2,m.z0+10) and free(-.65,.65,m.zc-7,m.z_n)
            and free(-12.6,12.6,m.z0+6.4,m.z0+7.6)
            and free(-6,6,m.zc-7,m.zc-5.8)
            and all(free(x-.6,x+.6,m.z0+7,end) for side in (-1,1)
                    for x,end in [(side*4.4,m.zc-6),(side*12,m.z0+29)]))
