"""Kalinga architect: the Hindu temples of Odisha, the eastern idiom of the Nagara school.

A Kalinga temple is two towers on one axis, both raised on a stepped platform (pista) and
both planned in ratha: each face is cut into vertical bands, pagas, that step out from the
corners to the centre. The sanctuary is the deul, a curvilinear tower (rekha deul). Its lower
wall, the bada, is a field of mouldings and niches; its tower, the gandi, curves inward as it
rises through storeys (bhumi), each marked on the corners by a small ribbed disc (bhumi-amla);
and its head, the mastaka, is a neck (beki), a great ribbed disc (amalaka) and a pot (kalasa).
Before it stands the jagamohana, the porch, wider and lower. In the early temples the porch
carries a low roof in two slopes with a clerestory of windows between them; later it is a pidha
deul, a pyramid of diminishing tiers under a bell and a pot. The greatest temples add a pillared
dancing hall, the nata-mandira, before the porch.

Three plans are built. ``flat-porch`` is the early temple (the Parasuramesvara, the
Muktesvara): a low porch with a clerestory and a weapon (ayudha) over the sanctuary.
``pidha-porch`` is the later temple (the Lingaraja, the Rajarani): a tiered porch and a pot.
``pidha-hall`` sets a pillared hall before the porch. This is an original composition from the
style's rules, not a survey of one monument. The ratha count and the bhumi count are the
controls; the seed moves proportions inside them.

``bays`` is the ratha: the paga bands on each face, an odd number from triratha (3) to
navaratha (9). ``levels`` is the number of bhumis in the tower.
"""
from __future__ import annotations

from collections import defaultdict
import math
import sys

import numpy as np
import trimesh

from .coursed import Coursed, Lights, hull, oriented_profile
from .historic import DETAILS, Form, TAU, clamp, number, unmirrored
from .masonry import course_target, stretcher_target
from .schema import ArchitectInfo

ARCHITECT = ArchitectInfo("kalinga", "1.0.0", "Kalinga Architect")
STYLE = "kalinga"
PRODUCT = "kalinga-temple"
KINDS = {
    "core_fill": "core", "platform": "foundation", "floor": "slab", "ceiling": "slab", "step": "circulation",
    "bada": "wall", "gandi": "wall", "cella": "wall", "clerestory": "wall", "parapet": "wall", "window_arch": "arch",
    "niche": "ornament", "figure": "ornament", "bhumi_amla": "ornament", "navagraha": "ornament",
    "door_frame": "ornament",
    "beki": "pier", "amalaka": "ornament", "khapuri": "roof", "kalasa": "ornament", "ayudha": "ornament",
    "pidha": "roof", "bell": "ornament",
    "column_base": "column", "column_shaft": "column", "capital": "column", "beam": "entablature",
}
FORMS = {form.name: form for form in (
    Form(PRODUCT,
         "Kalinga temple: a curvilinear sanctuary tower in ratha bands under a ribbed amalaka, with a wider porch",
         (15, 24, 22), ("flat-porch", "pidha-porch", "pidha-hall"),
         frozenset({"platform", "bada", "gandi", "bhumi_amla", "amalaka", "kalasa", "pidha", "navagraha"}),
         {"bays": 5, "levels": 7},
         rules={"bays": [3, 9], "bays_step": 2,
                "bays_meaning": "ratha: the paga bands on each face (triratha, pancharatha, saptaratha, navaratha)",
                "levels": [3, 11], "levels_meaning": "bhumis (storeys) of the tower",
                "width": [9, 30], "height": [11, 60], "depth": [11, 50],
                "height/width": [1.15, 2.9], "depth/width": [1.1, 2.2],
                "period": "7th to 13th century", "region": "Odisha (Kalinga), eastern India",
                "plan": "a sanctuary tower and a wider porch on one axis, each face cut into ratha bands",
                "structure": "corbelled stone courses; no true arch before the 13th century"}),
)}
TYPLOGY = {"flat-porch": "early Kalinga temple with a low porch and a clerestory",
           "pidha-porch": "Kalinga temple with a tiered pidha porch",
           "pidha-hall": "Kalinga temple with a pillared dancing hall and a pidha porch"}
STONE, STONE_DARK = (198, 174, 140, 255), (178, 152, 118, 255)
CARVED, DEEP = (214, 192, 158, 255), (146, 122, 94, 255)
MASSIVE = {"amalaka": "the great ribbed disc is carved as one block and set on the neck",
           "khapuri": "the cap stone of the mastaka is carved as one piece",
           "kalasa": "the pot that crowns the tower is carved as one piece",
           "ayudha": "the weapon finial of the early temples is one carved piece",
           "bell": "the inverted bell under the pidha cap is carved as one piece"}
PALETTE = {"core_fill": (158, 136, 110, 255), "foundation": (186, 164, 132, 255), "slab": STONE_DARK,
           "circulation": (186, 164, 132, 255), "wall": STONE, "arch": STONE, "ornament": CARVED,
           "pier": STONE, "roof": STONE, "column": STONE, "entablature": STONE}
DEFAULT_SUBSTANCE = "sandstone"


def substances_for(form):
    return {"sandstone"}


KALASA = ((0, .36), (.14, .64), (.4, 1.0), (.62, .8), (.8, .46), (1, .58))      # (height, radius): a pot
KHAPURI = ((0, .9), (.3, 1.0), (.7, .78), (1, .42))                              # a rounded cap
BELL = ((0, .45), (.35, .82), (.6, 1.0), (.82, .92), (1, .55))                  # an inverted bell
# face: (tangent axis, outward sign, owning direction). Each face lays the kanika of the corner
# at its owning end, so no corner is laid twice.
FACES = {"f": ("x", -1, 1), "b": ("x", 1, -1), "l": ("z", -1, -1), "r": ("z", 1, 1)}
REGION, PERIOD = "Odisha (Kalinga), eastern India", "7th to 13th century"


class Temple(Coursed):
    """One Kalinga temple: a platform, the sanctuary tower, its porch and, sometimes, a hall."""
    PALETTE = PALETTE

    def compose(self):
        self.plan()
        self.hosts, self.phases, self.units, self.courses = {}, {}, {}, {}
        self.pista()
        self.deul()
        self.porch()
        if self.halled:
            self.hall()
        return self.document({
            "typology": TYPLOGY[self.variant], "plan": "deul and jagamohana on one axis",
            "ratha": self.ratha, "bhumis": self.bhumi, "porch_roof": "two slopes and a clerestory" if self.flat else "pidha tiers",
            "porch_tiers": self.tiers, "sanctuary_side": round(self.side, 3), "porch_width": round(self.porch_w, 3),
            "bada_height": round(self.bada, 3), "gandi_height": round(self.tower, 3),
            "tower_top_share": round(self.neck, 4), "amalaka_ribs": self.ribs,
            "finial": "ayudha (a weapon)" if self.flat else "kalasa (a pot)",
            "hall": self.halled, "region": REGION, "period": PERIOD, "spire_tip": round(self.h, 3),
        })

    # ---------------------------------------------------------------- plan
    def plan(self):
        name = self.form.name
        for key, size in (("width", "w"), ("height", "h"), ("depth", "d")):
            number(getattr(self, size), f"{name} {key}", *self.form.rules[key])
        self.ratio(self.h / self.w, "height/width", *self.form.rules["height/width"])
        self.ratio(self.d / self.w, "depth/width", *self.form.rules["depth/width"])
        self.ratha = self.control("bays", 3, 9)
        if self.ratha not in (3, 5, 7, 9):
            raise ValueError(f"{name} ratha is an odd number of bands: 3, 5, 7 or 9")
        self.bhumi = self.control("levels", *self.form.rules["levels"])
        self.flat, self.halled = self.variant == "flat-porch", self.variant == "pidha-hall"
        self.pitch, self.stretch = course_target(self.grade), stretcher_target(self.grade)
        self.T = .6                                    # the lining of a cella, for the base's wall runner
        self.pista_h = clamp(.035 * self.h, .5, 1.6)
        self.y_f = self.pista_h                       # the temples stand on the platform's top step
        margin = self.margin = clamp(.055 * self.w, .75, 1.4)   # room for the proudest band and its carvings
        self.porch_w = (self.w - 2 * margin) * (.78 * self.vary("porch", .05) if self.halled else 1.0)
        self.side = self.porch_w / (1.35 * self.vary("deul", .06))      # the sanctuary is narrower than its porch
        self.bada, self.tower = .30 * self.h * self.vary("bada", .06), .53 * self.h * self.vary("tower", .05)
        self.head = self.h - self.pista_h - self.bada - self.tower
        if self.head < .13 * self.h:                  # a squat tower still needs its head
            share = (self.h - self.pista_h - .13 * self.h) / (self.bada + self.tower)
            self.bada, self.tower, self.head = self.bada * share, self.tower * share, .13 * self.h

        def porch_depth(hall):                        # the porch from its door to the sanctuary
            return self.d - 2 * margin - hall - self.side

        rest, least, most = self.d - 2 * margin - self.side, .5 * self.porch_w, 1.25 * self.porch_w
        hall = 0.0
        if self.halled:                                 # the hall and the porch share the room before the sanctuary
            depth = clamp(rest * .55 * self.vary("hall", .1), least, min(most, rest - 4.0))
            hall = rest - depth
        else:
            depth = rest
        if not least <= depth <= most or (self.halled and hall < 4.0):
            raise ValueError(f"{name} requires depth/width between "
                             f"{(2 * margin + hall + self.side + least) / self.w:.2f} and "
                             f"{(2 * margin + hall + self.side + most) / self.w:.2f}")
        self.porch_d, self.hall_d = depth, hall
        self.front = -self.d / 2
        self.z_h = self.front + margin                # the hall's west end
        self.z_p = self.z_h + hall                    # the porch's west face
        self.z_p1 = self.z_p + self.porch_d           # the sanctuary's west face
        self.z_pc = self.z_p + self.porch_d / 2       # the porch's own centre
        self.z_d = self.z_p1 + self.side / 2
        self.porch_h = clamp(self.h * .60 * self.vary("porch_h", .06), .45 * self.h, .72 * self.h)
        self.porch_bada = self.bada * .94
        self.raha = .30 * self.side * self.vary("raha", .05)
        self.anuratha = .115 * self.side * self.vary("anuratha", .06)
        self.lift = {"raha": min(.05 * self.side, .55), "anuratha": min(.025 * self.side, .28)}
        self.skin = clamp(min(.09 * self.side, .75), .45, .75)          # the depth of a paga's stones
        self.inner = clamp(.16 * self.side, 1.2, 3.2)                   # the sanctum's clear half-width
        self.neck = clamp(.13 * self.vary("neck", .08), .1, .17)        # the tower's top as a share of its foot
        self.curve = 1.7 * self.vary("curve", .2)                       # how fast the tower's curve steepens
        self.ribs = 12 + 2 * self.pick("ribs", (0, 2, 4))
        self.tiers = 2 if self.flat else int(clamp(round(self.bhumi * .9), 5, 10))

    def pista(self):
        """The platform in three steps, each a course of stones; the lowest step is the first tread."""
        for k in range(3):
            hx, hz = self.w / 2 - k * self.margin / 3, self.d / 2 - k * self.margin / 3
            self.ashlar("platform", (0, self.pista_h * (k + .5) / 3, 0), (2 * hx, self.pista_h / 3, 2 * hz))

    # ------------------------------------------------------------- the pagas
    def bands_at(self, span, base, skin):
        """The widths of the raha and of an anuratha on a face of half-length ``span``, laid from a foot of ``base``.

        A corner band is never starved by its neighbours, nor thinner than the stones are deep: where the face is
        too short for all of them the raha and the anurathas give way together.
        """
        sides = (self.ratha - 3) // 2
        raha, anuratha = self.raha * span / base, self.anuratha * span / base
        used = raha / 2 + sides * anuratha                         # the raha's half and the anurathas of one side
        share = min(1.0, span / (used + max(span - used, .45 * anuratha)))
        raha, anuratha = raha * share, anuratha * share
        used = raha / 2 + sides * anuratha
        share = min(1.0, (span - skin) / used) if used else 1.0
        return raha * share, anuratha * share

    def course_index(self, y):
        """Number a course by the height it starts from, in the order laid: a storey of a tower opens on a short
        course that shares no number with the full course over it."""
        if y not in self.courses:
            self.courses[y] = len(self.courses)
        return self.courses[y]

    def paga_host(self, role, key):
        """One host for each vertical band of a face, so its stones break joint within the band.

        A host is named, as everywhere, for the first stone laid in it: it is asked for only once a
        stone is about to be laid, so no two bands ever share a name.
        """
        if (role, key) not in self.hosts:
            self.hosts[role, key] = self.host(role)
        return self.hosts[role, key]

    def pagas(self, role, cx, cz, reach, y0, y1, project, faces="fblr", doors=(), niches=(), tag=None, foot=None,
              extent=None):
        """Lay the ratha bands of a part's faces between two heights, on the course lines.

        ``reach(face, y)`` is the distance from the part's axis to a face at height ``y``: a
        straight wall passes a number and a curvilinear tower a function. ``extent(face, y)`` is
        half the length of a face along its run, which differs from its reach on a rectangle; a
        square passes nothing. A face carries a central raha, anurathas either side of it and the
        kanika of its owning corner.
        ``project(paga, y)`` sets how far a band stands proud of the face. ``doors`` and
        ``niches`` are (face, width, bottom, top, recess) on the raha; a niche width below 1 is
        a share of the raha where it stands. Bands keep their proportions from ``foot``, the
        part's half-width where it begins: a tower laid storey by storey tapers as a whole.
        """
        for face in faces:
            axis, sign, own = FACES[face]
            length = extent or reach
            base = foot or (length(face, y0) if callable(length) else length)
            lines, first = self.lines(y0, y1)
            for ya, yb in zip(lines, lines[1:]):
                ym = (ya + yb) / 2
                hf = reach(face, ym) if callable(reach) else reach
                span = length(face, ym) if callable(length) else length
                skin = min(self.skin, .4 * hf)       # the skins of opposite faces never meet, even at a tower's neck
                sides = (self.ratha - 3) // 2
                raha, anuratha = self.bands_at(span, base, skin)
                corner = span - raha / 2 - sides * anuratha
                bands = [(-span + (skin + corner) / 2, corner - skin, "kanika")]     # the far corner: the face that owns
                for k in range(sides):                                             # it lays the corner cube itself
                    off = raha / 2 + (k + .5) * anuratha
                    bands.append((-off, anuratha, "anuratha"))
                bands.append((0.0, raha, "raha"))
                for k in range(sides):
                    off = raha / 2 + (k + .5) * anuratha
                    bands.append((off, anuratha, "anuratha"))
                bands.append((span - corner / 2, corner, "kanika"))
                course = self.course_index(ya)
                for index, (off, span, kind) in enumerate(bands):
                    opening = next((d for d in doors if d[0] == face), None) if kind == "raha" else None
                    niche = next((n for n in niches if n[0] == face and ya >= n[2] - 1e-6 and yb <= n[3] + 1e-6), None)
                    niche = niche if kind == "raha" else None
                    nw = niche[1] if niche and niche[1] > 1 else (niche[1] * span if niche else 0.0)
                    edges = (([-opening[1] / 2, opening[1] / 2] if opening and ya <= opening[3] + 1e-6 else [])
                             + ([nw / 2, -nw / 2] if nw else []))
                    cuts = sorted({-span / 2, span / 2, *edges})
                    pieces = [(lo, hi) for lo, hi in zip(cuts, cuts[1:]) if hi - lo >= .04
                              and not (opening and lo == -opening[1] / 2 and yb <= opening[3] + 1e-6)]   # not the doorway
                    if not pieces:
                        continue                      # a band too narrow for a stone leaves no host behind
                    host = self.paga_host(role, (cz, face, index, bool(niche)))   # a course cut by a niche breaks joint
                    phase = self.phases.get(host, 0) % 2          # with the niche's own courses, never with its neighbours
                    self.phases[host] = phase + 1
                    unit = self.units.setdefault((cz, face, index), span / max(1, math.ceil(span / 1.4)))
                    for lo, hi in pieces:
                        sunk = bool(nw) and lo == -nw / 2   # the course lies in a niche: set its stones back
                        joints = [lo]                                   # a band keeps one stone length all the way up and
                        if unit >= .75 or hi - lo > 1.5:                # lays its joints from the same corner, a half stone
                            marks = [lo + unit * (k + phase / 2) for k in range(int((hi - lo) / unit) + 2)]   # along every
                            joints += [mark for mark in marks if lo + .12 < mark < hi - .12]      # other course
                        joints.append(hi)
                        while len(joints) > 2 and joints[-1] - joints[-2] < .12:      # no sliver at the far end
                            joints.pop(-2)
                        for j, (a, b) in enumerate(zip(joints, joints[1:])):
                            if b - a < .04:
                                continue
                            t, tw = off + (a + b) / 2, b - a
                            pj = project(kind, ym, ya)
                            outer, inner = hf + pj - (niche[4] if sunk else 0.0), hf - skin
                            if axis == "x":
                                position, dims = (cx + own * t, ym, cz + sign * (outer + inner) / 2), (tw, yb - ya, outer - inner)
                            else:
                                position, dims = (cx + sign * (outer + inner) / 2, ym, cz + own * t), (outer - inner, yb - ya, tw)
                            lintel = bool(opening) and lo == -opening[1] / 2 and abs(ya - opening[3]) < 1e-6
                            jamb = any(abs(lo - edge) < 1e-6 or abs(hi - edge) < 1e-6 for edge in edges)
                            self.add(role, position, dims, construction="ashlar running bond",
                                     unit="lintel" if lintel else "jamb" if jamb else "ashlar",
                                     face=face, paga=kind, band=index, axis=axis, course=course, stone_index=j, niche=sunk,
                                     host_id=host, **(tag or {}))
                            if sunk:
                                self.placements[-1].material = DEEP

    def cella(self, cx, cz, hx, hz, y0, top, inner_x, inner_z, door=None, back_door=None, role="cella", ceiling=True):
        """Line a hollow room inside a part: dressed inner walls, a rubble core out to its pagas, a ceiling.

        ``hx`` and ``hz`` are the inner faces of the part's pagas. ``door`` and ``back_door`` are
        (width, top) through the west and east walls.
        """
        t = self.T
        y_top = top - .35 if ceiling else top
        west, east = Lights(y0), Lights(y0)
        if door:
            west.rect(0, door[0], y0, door[1] - y0, f"{role}.door")
        if back_door:
            east.rect(0, back_door[0], y0, back_door[1] - y0, f"{role}.back_door")
        self.wall(role, "x", cx, cz - inner_z - t / 2, 2 * (inner_x + t), y0, y_top, west)
        self.wall(role, "x", cx, cz + inner_z + t / 2, 2 * (inner_x + t), y0, y_top, east)
        self.wall(role, "z", cz, cx - inner_x - t / 2, 2 * inner_z, y0, y_top)
        self.wall(role, "z", cz, cx + inner_x + t / 2, 2 * inner_z, y0, y_top)
        slot = [(cx - door[0] / 2 - .05, cx + door[0] / 2 + .05, y0, door[1], "x")] if door else []
        rear = [(cx - back_door[0] / 2 - .05, cx + back_door[0] / 2 + .05, y0, back_door[1], "x")] if back_door else []
        strips = [
            ((cx - hx + self.skin, cx + hx - self.skin, y0, top, cz - hz + self.skin, cz - inner_z - t), ()),
            ((cx - hx + self.skin, cx + hx - self.skin, y0, top, cz + inner_z + t, cz + hz - self.skin), ()),
            ((cx - hx + self.skin, cx - inner_x - t, y0, top, cz - inner_z - t, cz + inner_z + t), slot),
            ((cx + inner_x + t, cx + hx - self.skin, y0, top, cz - inner_z - t, cz + inner_z + t), rear),
        ]
        for (x0, x1, a, b, z0, z1), voids in strips:
            if x1 - x0 > .05 and z1 - z0 > .05:
                self.core(x0, x1, a, b, z0, z1, voids=voids)
        if ceiling:
            self.slab("ceiling", cx - inner_x - t, cx + inner_x + t, cz - inner_z - t, cz + inner_z + t,
                      y_top, top, 1.3, construction="stone ceiling")

    def at(self, role, face, cx, cz, radial, along, y, along_size, height, radial_size, **params):
        """A member set on a face: ``radial`` is its centre's distance from the part's axis, ``along`` its place along the face."""
        axis, sign, own = FACES[face]
        if axis == "x":
            position, dims = (cx + own * along, y, cz + sign * radial), (along_size, height, radial_size)
        else:
            position, dims = (cx + sign * radial, y, cz + own * along), (radial_size, height, along_size)
        return self.add(role, position, dims, **params)

    def point(self, face, cx, cz, radial, along):
        """A place on a face as plan coordinates, for a turned member."""
        axis, sign, own = FACES[face]
        return (cx + own * along, cz + sign * radial) if axis == "x" else (cx + sign * radial, cz + own * along)

    def mouldings(self, kind, y, ya, foot, height):
        """How far a paga of a bada stands proud at this height: the foot mouldings, the band, the cornice."""
        course, share = round((ya - self.y_f) / self.pitch), (y - foot) / height
        if share < .12:                               # pabhaga, three stepped mouldings
            proud = (.13, .04, .10)[course % 3]
        elif share < .46:
            proud = 0.0                               # tala jangha, the field of the great niches
        elif share < .54:
            proud = .08 if course % 2 else 0.0        # bandhana, three thin bands
        elif share < .82:
            proud = 0.0                               # upara jangha
        else:
            proud = .20 if share > .94 else .15       # barandi, the cornice
        return self.lift.get(kind, 0.0) + proud

    # ------------------------------------------------------------- the deul
    def deul(self):
        """The sanctuary: its bada in ratha bands with two rows of niches, its curvilinear tower, and its head."""
        half, y0 = self.side / 2, self.y_f
        top, height = y0 + self.bada, self.bada
        project = lambda kind, y, ya: self.mouldings(kind, y, ya, y0, height)
        door = (clamp(self.raha - 1.0, 1.2, 2.4), y0, self.line(y0 + clamp(.6 * height, 1.9, 3.2)))
        niches = [(face, .5, y0 + share * height, y0 + (share + .28) * height, recess)
                  for share, recess in ((.15, .32), (.57, .26)) for face in "blr"]
        self.pagas("bada", 0, self.z_d, half, y0, top, project, doors=[("f", *door, 0)], niches=niches, tag={"part": "deul"})
        for niche in niches:
            self.niche(niche[0], 0, self.z_d, half, self.raha, niche, y0, top, self.lift["raha"])
        self.doorway("f", 0, self.z_d, half, door, self.lift["raha"], planets=False)
        self.cella(0, self.z_d, half, half, y0, top, self.inner, self.inner, door=(door[0], door[2]))
        self.gandi()
        self.mastaka()

    def niche(self, face, cx, cz, reach, raha, niche, y0, top, proud):
        """The frame of a niche on a raha, and the figure standing in it.

        ``reach``, ``raha`` and ``proud`` may be functions of height, for a face that curves.
        """
        _, width, bottom, upper, recess = niche
        inside = [edge for edge in self.lines(y0, top)[0] if bottom - 1e-6 <= edge <= upper + 1e-6]
        if len(inside) < 2:
            return
        low, high = inside[0], inside[-1]
        middle = (low + high) / 2
        call = lambda value: value(middle) if callable(value) else value
        reach = reach(face, middle) if callable(reach) else reach
        wide, proud = width * call(raha), call(proud)
        if wide < .3:                                            # no room for a figure on a band this narrow
            return
        outer, inner = reach + proud + .1, reach + proud - recess
        for side in (-1, 1):                           # pilasters either side, flush with the band they stand in
            self.at("niche", face, cx, cz, (outer + inner) / 2, side * (wide / 2 + .1), (low - .1 + high + .25) / 2,
                    .2, high + .25 - (low - .1), outer - inner, construction="niche pilaster")
        peak = min(wide * .6, (high - low) * .5)
        polygon = [(-(wide / 2 + .2), high + .25), (wide / 2 + .2, high + .25), (wide * .3, high + .55),
                   (0.0, high + .25 + peak), (-wide * .3, high + .55)]
        axis, sign, _ = FACES[face]
        cross = cz + sign * (reach + proud - .02) if axis == "x" else cx + sign * (reach + proud - .02)
        self.mesh("niche", oriented_profile(polygon, .26, axis, cx if axis == "x" else cz, cross), construction="niche crown")
        tall = (high - low) * .82
        self.figure(face, cx, cz, reach + proud - recess, 0.0, low + .04, tall, min(wide * .3, tall * .24))

    def figure(self, face, cx, cz, plane, along, bottom, height, radius, **params):
        """A figure carved in the round: an eight-sided body under a head, its back set a little into the stone."""
        radius = max(radius, .09)
        x, z = self.point(face, cx, cz, plane + radius * .45, along)
        self.drum("figure", x, z, bottom, bottom + height * .8, radius, radius * .72, sides=8, construction="carved figure", **params)
        self.drum("figure", x, z, bottom + height * .8, bottom + height, radius * .5, radius * .36, sides=8,
                  construction="carved head", **params)

    def gandi(self):
        """The curvilinear tower: bhumis of ratha bands that curve inward as they rise.

        Each bhumi opens on a course that projects as its moulding, carries a niche on every
        raha and a lesser figure on every anuratha, and closes under a bhumi-amla on each corner.
        Its courses are filled to a rubble core behind the bands.
        """
        half, y0, height = self.side / 2, self.y_f + self.bada, self.tower
        foot, top = half * .97, half * self.neck       # the tower sets back a little from the cornice below it

        def reach(face, y):                            # a curve that starts almost upright and steepens as it rises
            u = (math.exp(self.curve * (y - y0) / height) - 1) / (math.exp(self.curve) - 1)
            return top + (foot - top) * (1 - u)

        marks = [y0 + height * k / self.bhumi for k in range(self.bhumi + 1)]

        def project(kind, y, ya):
            share = reach(None, y) / foot
            return self.lift.get(kind, 0.0) * share + (.07 * share if any(abs(ya - m) < 1e-6 for m in marks[1:-1]) else 0.0)

        for k in range(self.bhumi):
            ya, yb, rise = marks[k], marks[k + 1], marks[k + 1] - marks[k]
            niches = [(face, .5, ya + .22 * rise, yb - .2 * rise, .28) for face in "fblr"]
            self.pagas("gandi", 0, self.z_d, reach, ya, yb, project, niches=niches, tag={"part": "deul", "bhumi": k + 1},
                       foot=foot)
            def raha_at(y):                                      # the raha's width where the tower stands at ``y``
                return self.bands_at(reach(None, y), foot, min(self.skin, .4 * reach(None, y)))[0]

            for face, niche in zip("fblr", niches):
                self.niche(face, 0, self.z_d, reach, raha_at, niche, ya, yb,
                           lambda y: self.lift["raha"] * reach(None, y) / foot)
                mid = reach(face, ya + rise * .48)                # the tower's width where a lesser figure stands
                anuratha = self.bands_at(mid, foot, min(self.skin, .4 * mid))[1]
                if anuratha < .3:                                # too narrow to carve
                    continue
                for index in range((self.ratha - 3) // 2):         # a lesser figure on every anuratha of the bhumi
                    off = raha_at(ya + rise * .48) / 2 + (index + .5) * anuratha
                    for side in (-1, 1):
                        self.figure(face, 0, self.z_d, mid + self.lift["anuratha"] * mid / foot, side * off,
                                    ya + rise * .3, rise * .36, min(anuratha * .3, rise * .1))
            edges = self.lines(ya, yb)[0]
            self.crown_half = reach(None, (edges[-2] + edges[-1]) / 2)     # the half-width of the tower's top course
            for a, b in zip(edges, edges[1:]):
                fill = reach(None, a) - min(self.skin, .4 * reach(None, a)) - .02
                if fill > .25:
                    self.core(-fill, fill, a, b, self.z_d - fill, self.z_d + fill)
            if k:
                self.corners(marks[k], reach(None, marks[k]), k)
        self.corners(marks[-1], reach(None, marks[-1]), self.bhumi)     # the last bhumi is marked too

    def corners(self, y, reach, bhumi):
        """The bhumi-amla: a small disc, ribbed by a hub, on each corner of the tower at the head of a storey."""
        radius = clamp(.04 * self.side, .24, .5)
        for sx in (-1, 1):
            for sz in (-1, 1):
                direction = np.array([sx, 0.0, sz]) / math.sqrt(2)
                base = np.array([sx * (reach - .02), y, self.z_d + sz * (reach - .02)])
                for size, thick, out in ((radius, .18, 0.0), (radius * .5, .1, .13)):
                    mesh = trimesh.creation.cylinder(radius=size, height=thick, sections=16)
                    mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], direction))
                    mesh.apply_translation(base + direction * out)
                    self.mesh("bhumi_amla", mesh, construction="ribbed bhumi-amla", bhumi=bhumi, corner=f"{sx:+d}{sz:+d}", hub=bool(out))

    def mastaka(self):
        """The head of the deul: a neck, the ribbed amalaka, and a pot, or in the early temples a weapon."""
        head, y = self.head, self.y_f + self.bada + self.tower
        self.stack("beki", 0, y, self.z_d, 1.4 * self.crown_half, 1.4 * self.crown_half, clamp(.14 * head, .3, 1.0))
        y += clamp(.14 * head, .3, 1.0)
        radius = max(1.25 * self.crown_half, .9)
        thick = clamp(.6 * radius, .35, 1.2)              # a disc wider than it is thick
        disc = trimesh.creation.cylinder(radius=radius, height=thick, sections=32)
        disc.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))   # lying flat
        disc.apply_translation([0, y + thick / 2, self.z_d])
        self.mesh("amalaka", disc, construction="ribbed amalaka")
        for index in range(self.ribs):                  # the disc is ridged on its rim
            points = [(r * math.cos(q), yy, self.z_d + r * math.sin(q))
                      for q in (TAU * (index + .18) / self.ribs, TAU * (index + .82) / self.ribs)
                      for r in (radius - .05, radius + .1) for yy in (y + .04, y + thick - .04)]
            self.mesh("amalaka", hull(points), construction="amalaka rib", rib=index)
        y += thick
        if self.flat:
            self.trident(y)
        else:
            crown = y + .42 * (self.h - y)
            self.turned("khapuri", 0, self.z_d, y, crown, radius * .62, KHAPURI, "rounded cap")
            self.pot(0, self.z_d, crown - .05, self.h, radius * .5)

    def turned(self, role, x, z, bottom, top, radius, shape, construction):
        """A solid of revolution in short segments, each a frustum of sixteen sides."""
        for (a, ra), (b, rb) in zip(shape, shape[1:]):
            self.drum(role, x, z, bottom + (top - bottom) * a, bottom + (top - bottom) * b, radius * ra, radius * rb,
                      sides=16, construction=construction)

    def pot(self, x, z, bottom, top, radius):
        """A kalasa, the pot that finishes a tower, turned in segments with its mouth at ``top``."""
        self.turned("kalasa", x, z, bottom, top, radius, KALASA, "stone pot")

    def trident(self, y):
        """An ayudha, the weapon that crowned the early deuls: a trishula on a shaft."""
        rise, x, z = self.h - y, 0.0, self.z_d
        self.member("ayudha", x - .16, x + .16, y - .02, y + .22, z - .16, z + .16, construction="ayudha socket")
        self.member("ayudha", x - .07, x + .07, y + .2, y + rise * .7, z - .07, z + .07, construction="trishula shaft")
        bar = y + rise * .68
        self.member("ayudha", x - .5, x + .5, bar, bar + .1, z - .06, z + .06, construction="trishula crossbar")
        for side, reach in ((0, 1.0), (-1, .78), (1, .78)):
            cx = x + side * .45
            self.member("ayudha", cx - .05, cx + .05, bar + .1, y + rise * reach, z - .05, z + .05, construction="trishula prong")
            self.drum("ayudha", cx, z, y + rise * reach - .22, y + rise * reach, .09, .0, sides=8, construction="trishula tip")

    # ------------------------------------------------------------ the porch
    def porch(self):
        """The jagamohana: a wider hall in the same ratha bands, under a low roof or a pyramid of pidha tiers."""
        hx, hz = self.porch_w / 2, self.porch_d / 2
        y0, height = self.y_f, self.porch_bada
        top = y0 + height
        project = lambda kind, y, ya: self.mouldings(kind, y, ya, y0, height)
        front = (clamp(.2 * self.porch_w, 1.8, 3.2), y0, self.line(y0 + clamp(.58 * height, 2.1, 3.6)))
        back = (front[0] * .8, y0, self.line(y0 + clamp(.5 * height, 1.9, 3.0)))
        niches = [(face, .5, y0 + share * height, y0 + (share + .28) * height, recess)
                  for share, recess in ((.15, .3), (.57, .24)) for face in "lr"]
        self.pagas("bada", 0, self.z_pc, lambda face, y: hz if face in "fb" else hx, y0, top, project,
                   doors=[("f", *front, 0), ("b", *back, 0)], niches=niches, tag={"part": "porch"},
                   extent=lambda face, y: hx if face in "fb" else hz)
        for niche in niches:
            self.niche(niche[0], 0, self.z_pc, hx, self.raha, niche, y0, top, self.lift["raha"])
        self.doorway("f", 0, self.z_pc, hz, front, self.lift["raha"], planets=True)
        self.doorway("b", 0, self.z_pc, hz, back, self.lift["raha"], planets=False)
        inner_x = min(clamp(.62 * hx, 1.5, 5.5), hx - self.skin - self.T - .35)
        inner_z = max(1.2, hz - self.skin - self.T - .6)
        self.cella(0, self.z_pc, hx, hz, y0, top, inner_x, inner_z, door=(front[0], front[2]), back_door=(back[0], back[2]))
        finial = clamp(.16 * self.porch_h, 1.0, 3.4)
        roof_top = self.porch_h - finial
        y = top
        if self.flat:
            room = roof_top - y
            self.tier(0, self.z_pc, hx - .05, hz - .05, y, y + room * .34, .45, 1, share=1.0)
            y += room * .34
            y = self.clerestory(0, self.z_pc, hx - .05 + .1, hz - .05 + .1, y, room * .26)
            self.tier(0, self.z_pc, hx - .25, hz - .25, y, y + room * .4, .4, 2, share=.86)
            y += room * .4
            cap = (hx - .25) * .86 + .4
            self.slab("pidha", -cap, cap, self.z_pc - cap, self.z_pc + cap, y - .01, y + .2, 1.3, construction="pidha cap", tier=3)
        else:
            self.pidha(0, self.z_pc, hx - .05, hz - .05, y, roof_top, self.tiers, .42 * self.vary("porch_top", .06))
            y = roof_top
        self.crown(0, self.z_pc, y, self.porch_h, hx * .5 + .4)

    def row(self, role, axis, along, cross, length, thick, y0, y1, **params):
        """A straight wall in one lift, cut into stones no longer than a stretcher."""
        count, step = max(1, math.ceil(length / 1.45)), length / max(1, math.ceil(length / 1.45))
        lifts = max(1, math.ceil((y1 - y0) / .75))
        for lift in range(lifts):
            a, b = y0 + (y1 - y0) * lift / lifts, y0 + (y1 - y0) * (lift + 1) / lifts
            for index in range(count):
                t = along - length / 2 + step * (index + .5)
                if axis == "x":
                    position, dims = (t, (a + b) / 2, cross), (step, b - a, thick)
                else:
                    position, dims = (cross, (a + b) / 2, t), (thick, b - a, step)
                self.add(role, position, dims, construction="ashlar stack", stone_index=index, course=lift, **params)

    def ring_boxes(self, role, cx, cz, hx, hz, thick, y0, y1, **params):
        """Four walls of a rectangular ring in one lift."""
        for sign in (-1, 1):
            self.row(role, "x", cx, cz + sign * (hz - thick / 2), 2 * hx, thick, y0, y1, **params)
            self.row(role, "z", cz, cx + sign * (hx - thick / 2), 2 * (hz - thick), thick, y0, y1, **params)

    def cushion(self, cx, cz, hx, hz, y0, y1, over, **params):
        """A tier's overhanging course: four slopes that flare out from a riser up to a flat ledge,
        over a solid core that carries whatever is built on the ledge."""
        self.slab("pidha", cx - hx + self.skin, cx + hx - self.skin, cz - hz + self.skin, cz + hz - self.skin,
                  y0, y1, 1.3, **params)
        count = max(2, math.ceil(2 * (hx + over) / 1.45))
        marks = [-hx - over + 2 * (hx + over) * k / count for k in range(count + 1)]
        for a, b in zip(marks, marks[1:]):
            for sign in (-1, 1):
                self.mesh("pidha", hull([(cx + t, y, cz + sign * r) for t in (a, b) for y, r in ((y0, hz - self.skin), (y0, hz), (y1, hz - self.skin), (y1, hz + over))]),
                          construction="pidha cushion", **params)
        count = max(2, math.ceil(2 * hz / 1.45))
        marks = [-hz + 2 * hz * k / count for k in range(count + 1)]
        for a, b in zip(marks, marks[1:]):
            for sign in (-1, 1):
                self.mesh("pidha", hull([(cx + sign * r, y, cz + t) for t in (a, b) for y, r in ((y0, hx - self.skin), (y0, hx), (y1, hx - self.skin), (y1, hx + over))]),
                          construction="pidha cushion", **params)

    def tier(self, cx, cz, hx, hz, y0, y1, over, number, share):
        """One pidha: a riser, then a cushion that overhangs it and carries the next tier."""
        rise = (y1 - y0) * .62
        self.ring_boxes("pidha", cx, cz, hx, hz, self.skin, y0, y0 + rise, tier=number, lift="riser")
        self.cushion(cx, cz, hx, hz, y0 + rise, y1, over, tier=number, lift="cushion")

    def pidha(self, cx, cz, hx, hz, y0, y1, count, top):
        """A pidha deul: a pyramid of diminishing tiers, each a riser under a cushion."""
        rise = (y1 - y0) / count
        for k in range(count):
            share = 1 - (1 - top) * k / count
            self.tier(cx, cz, hx * share, hz * share, y0 + rise * k, y0 + rise * (k + 1), .18 + .1 * share, k + 1, share)
        self.slab("pidha", cx - hx * top - .55, cx + hx * top + .55, cz - hz * top - .55, cz + hz * top + .55, y1 - .3, y1 + .2, 1.3,
                  construction="pidha cap", tier=count)

    def clerestory(self, cx, cz, hx, hz, y0, height):
        """The band of windows between the two slopes of an early porch roof."""
        top = y0 + height
        for axis, along, cross, length, count in (("x", cx, cz - hz + self.T / 2, 2 * hx, 3), ("x", cx, cz + hz - self.T / 2, 2 * hx, 3),
                                                  ("z", cz, cx - hx + self.T / 2, 2 * (hz - self.T), 2), ("z", cz, cx + hx - self.T / 2, 2 * (hz - self.T), 2)):
            voids = Lights(y0)
            for index in range(count):                   # a small square light between each pair of pilasters
                voids.rect(-length / 2 + length * (index + 1) / (count + 1), clamp(length / (count + 1) * .45, .3, .8),
                           y0 + height * .24, height * .5, f"clerestory.{axis}.{cross:.0f}.{index}")
            self.wall("clerestory", axis, along, cross, length, y0, top, voids)
        return top

    def crown(self, cx, cz, y, top, radius):
        """An inverted bell under a pot, the finish of a porch or a hall."""
        bell = y + .45 * (top - y)
        self.turned("bell", cx, cz, y - .02, bell, radius, BELL, "inverted bell")
        self.pot(cx, cz, bell - .05, top, radius * .62)

    # -------------------------------------------------------------- the hall
    def hall(self):
        """The nata-mandira: an open hall of two rows of columns under a low pidha roof."""
        hx, hz = (self.w - 2 * self.margin) / 2, self.hall_d / 2
        cz, y0 = self.z_h + hz, self.y_f
        radius = clamp(.035 * hx, .2, .4)
        storey = clamp(.5 * self.porch_h, 2.6, 7.5)
        xs, zs = (-hx + radius * 3.2, hx - radius * 3.2), [cz - hz + .9 + (2 * hz - 1.8) * k / 3 for k in range(4)]
        for x in xs:
            for z in zs:
                self.add("column_base", (x, y0 + .12, z), (radius * 2.8, .24, radius * 2.8), construction="column plinth", part="hall")
                self.lathe("column_shaft", x, z, [(y0 + .24, radius * 1.08), (y0 + .24 + storey * .5, radius), (y0 + .24 + storey, radius * .86)], sides=8)
                self.drum("capital", x, z, y0 + .24 + storey, y0 + .6 + storey, radius * .95, radius * 1.9, sides=8, construction="lotus bud")
                self.add("capital", (x, y0 + .69 + storey, z), (radius * 3.9, .18, radius * 3.9), construction="abacus", part="hall")
        beam = y0 + .78 + storey
        for x in xs:                                   # the architrave runs along the hall, stone by stone
            a0, a1 = zs[0] - .9, zs[-1] + .9
            pieces = max(1, math.ceil((a1 - a0) / 3.0))
            for piece in range(pieces):
                self.member("beam", x - .22, x + .22, beam, beam + .4,
                            a0 + (a1 - a0) * piece / pieces, a0 + (a1 - a0) * (piece + 1) / pieces,
                            construction="stone architrave", part="hall")
        for k, z in enumerate(zs):                     # cross beams, laid stone by stone along the hall
            a0, a1 = xs[0] - .9, xs[1] + .9
            pieces = max(1, math.ceil((a1 - a0) / 3.0))
            for piece in range(pieces):
                self.member("beam", a0 + (a1 - a0) * piece / pieces, a0 + (a1 - a0) * (piece + 1) / pieces,
                            beam + .4, beam + .7, z - .18, z + .18, construction="cross beam", part="hall")
        deck = beam + .7
        self.slab("ceiling", -hx + .25, hx - .25, cz - hz + .25, cz + hz - .25, deck, deck + .3, 1.3, construction="hall roof")
        self.ring_boxes("parapet", 0, cz, hx - .25, hz - .25, self.T, deck + .3, deck + 1.05, part="hall")
        finial = clamp(.15 * storey, .6, 1.4)
        self.pidha(0, cz, hx - .45, hz - .45, deck + 1.05, deck + 1.05 + storey * .7, 2, .5)
        self.crown(0, cz, deck + 1.05 + storey * .7, deck + 1.05 + storey * .7 + finial, hx * .5)

    # ------------------------------------------------------------- doorways
    def doorway(self, face, cx, cz, reach, door, proud, planets):
        """A door's frame in three raised bands, a lintel over it, and over the porch door the nine planets."""
        width, bottom, top = door
        for k in range(3):
            band = .13
            rise = top - bottom + band * (k + .5)
            cuts = max(1, math.ceil(rise / 2.3))         # a jamb taller than a stone is laid in two
            for side in (-1, 1):
                for piece in range(cuts):
                    lo = bottom - band * (k + .5) / 2 + rise * piece / cuts
                    self.at("door_frame", face, cx, cz, reach + proud + .04 + .05 * k,
                            side * (width / 2 + band * (k + .5)), lo + rise / cuts / 2, band, rise / cuts, .08 + .05 * k,
                            construction="door jamb band", door=face)
            span = width + 2 * band * (k + 1)
            pieces = max(1, math.ceil(span / 3.0))
            for piece in range(pieces):
                self.at("door_frame", face, cx, cz, reach + proud + .04 + .05 * k,
                        -span / 2 + span * (piece + .5) / pieces, top + band * (k + .5), span / pieces, band, .08 + .05 * k,
                        construction="door lintel band", door=face)
        if planets:
            pitch = clamp(min(width, self.raha - .5) / 7, .3, .7)
            seat = top + self.pitch - .35                  # seated on the lintel course over the door
            for index in range(9):
                x, z = self.point(face, cx, cz, reach + proud + .1, (index - 4) * pitch)
                self.drum("navagraha", x, z, seat, seat + .43, pitch * .36, pitch * .28, sides=8,
                          construction="seated planet", planet=index + 1)
                self.drum("navagraha", x, z, seat + .43, seat + .63, pitch * .19, pitch * .14, sides=8, construction="planet head", planet=index + 1)


Temple.module = sys.modules[__name__]


def build_document(request):
    return Temple(request).compose()


def random_controls(product, rng):
    """Sample valid dimensions and controls for randomized temples."""
    width = round(rng.uniform(10, 24), 1)
    variant = rng.choice(FORMS[product].variants)
    return {"variant": variant, "width": width, "height": round(width * rng.uniform(1.25, 2.3), 1),
            "depth": round(width * rng.uniform(1.34, 1.7) if variant != "pidha-hall" else width * rng.uniform(1.68, 2.0), 1),
            "bays": rng.choice((3, 5, 7, 9)), "levels": rng.randint(3, 11), "detail": rng.choice(DETAILS)}


# ----------------------------------------------------------------- rule checks
def _lo(p):
    return np.asarray(p.position, dtype=float) - np.asarray(p.dimensions, dtype=float) / 2


def _hi(p):
    return np.asarray(p.position, dtype=float) + np.asarray(p.dimensions, dtype=float) / 2


def _points(p):
    """The corners of a member in the world: a mesh's own vertices, or a box's."""
    if p.block_type == "MESH":
        return np.asarray(p.parameters["vertices"], dtype=float) * p.dimensions + p.position
    return np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * p.dimensions + _lo(p)


def _select(placements, role, **tags):
    return [p for p in placements if p.role == role and all(p.parameters.get(k) == v for k, v in tags.items())]


def _hosts(members):
    return {p.parameters.get("host_id") for p in members}


def _openings(band):
    """Windows counted from a ring of walls: the gaps in each face where no stone crosses its middle course."""
    middle = (min(float(_lo(p)[1]) for p in band) + max(float(_hi(p)[1]) for p in band)) / 2
    course = [p for p in band if float(_lo(p)[1]) < middle < float(_hi(p)[1])]
    windows = 0
    for cross, along, edge in ((2, 0, "min"), (2, 0, "max"), (0, 2, "min"), (0, 2, "max")):
        faces = [float(_lo(p)[cross]) for p in course] if edge == "min" else [float(_hi(p)[cross]) for p in course]
        wall = [p for p, value in zip(course, faces) if abs(value - (min(faces) if edge == "min" else max(faces))) < .02]
        if len(wall) < 2:
            continue
        spans = sorted((float(_lo(p)[along]), float(_hi(p)[along])) for p in wall)
        windows += sum(1 for (_, a), (b, _) in zip(spans, spans[1:]) if b - a > .15)
    return windows


def rule_checks(document, form):
    """Rules of the Kalinga temple, measured from the members after any metadata is stripped."""
    placements = document.placements
    wanted = document.request.bays if document.request.bays is not None else form.controls["bays"]
    storeys = document.request.levels if document.request.levels is not None else form.controls["levels"]
    tower = _select(placements, "gandi")
    axis = float(np.mean([p.position[2] for p in tower])) if tower else 0.0     # the sanctuary's own axis
    plan = next((str(p.parameters.get("style")) for p in placements if p.parameters.get("style")), "")   # the plan built

    # 1. Each face is cut into the ratha bands asked for: a kanika at each corner, anurathas either side of the raha.
    face = _select(placements, "bada", part="deul", face="r")
    low = min((float(_lo(p)[1]) for p in face), default=0.0)
    high = max((float(_hi(p)[1]) for p in face), default=0.0)
    level = min(({round(p.position[1], 6) for p in face} or {0.0}), key=lambda y: abs(y - (low + high) / 2))
    laid = [p for p in placements if p.role == "bada" and p.parameters.get("part") == "deul"
            and abs(p.position[1] - level) < 1e-6]
    course = [p for p in laid if p.parameters.get("face") == "r" and not p.parameters.get("niche")]
    base = min((float(_hi(p)[0]) for p in course), default=0.0)
    bands = defaultdict(list)
    for p in course:
        bands[p.parameters.get("band")].append(p)
    numbers = sorted(bands)
    sides, centre = (wanted - 3) // 2, (wanted - 1) // 2
    lesser = [k for k in numbers if k != centre and abs(k - centre) <= sides]      # the anurathas
    measure = lambda k: (min(float(_lo(p)[2]) for p in bands[k]), max(float(_hi(p)[2]) for p in bands[k]),
                         max(float(_hi(p)[0]) for p in bands[k]) - base)
    spans = {k: measure(k) for k in numbers}
    chief = spans.get(centre)
    corners = [p for p in laid if p.parameters.get("face") == "f" and p.parameters.get("paga") == "kanika"]
    half = max((float(_hi(p)[0]) for p in corners), default=0.0)       # the sanctuary's half-width, as the front face's
    front = min((float(_lo(p)[2]) for p in corners), default=0.0)      # own corner band shows it at this course's moulding
    cover = sorted((float(_lo(p)[2]), float(_hi(p)[2])) for p in laid if float(_hi(p)[0]) > half - .005)
    sealed = (bool(cover) and cover[0][0] < front + .02 and cover[-1][1] > axis + half - .02   # the face is covered corner
              and all(b <= a + .02 for (_, a), (b, _) in zip(cover, cover[1:])))            # to corner, without a gap
    ok = (chief is not None and all(0 <= k < wanted for k in numbers)
          and {centre + step for step in range(-sides, sides + 1)} <= set(numbers)
          and sealed
          and abs((chief[0] + chief[1]) / 2 - axis) < .04 * form.defaults[0]
          and all(chief[2] > spans[k][2] + .02 and chief[1] - chief[0] > spans[k][1] - spans[k][0] for k in lesser)
          and all(abs(spans[centre - step][2] - spans[centre + step][2]) < .02 for step in range(1, sides + 1))
          and all(abs(spans[a][2] - spans[b][2]) < .02 for a, b in zip(lesser, lesser[1:])))
    yield ("ratha_bands", ok, f"Each face is cut into {wanted} ratha bands, the raha widest and proudest at its centre.",
           f"Each face should show {wanted} ratha bands, stepping out from the corners to the raha, with no gap at a corner.",
           [p.id for k in numbers for p in bands[k]] * (not ok))

    # 2. The tower curves inward as it rises, and faster as it goes up.
    corners = defaultdict(list)
    for p in _select(placements, "gandi", paga="kanika"):
        corners[p.parameters.get("bhumi")].append(p)
    widths = []
    for k in sorted(corners):
        top = max(p.position[1] for p in corners[k])
        widths.append(max(float(_hi(p)[0]) for p in corners[k] if abs(p.position[1] - top) < 1e-6))
    drops = [a - b for a, b in zip(widths, widths[1:])]
    ok = len(drops) >= 2 and all(d > 1e-4 for d in drops) and drops[-1] > 1.25 * drops[0]
    yield ("gandi_curves_inward", ok, "The tower narrows with every bhumi, and faster as it rises.",
           "The tower no longer curves inward as it rises.", [p.id for group in corners.values() for p in group] * (not ok))

    # 3. Every bhumi is marked on the four corners by a bhumi-amla, at even heights.
    large = [p for p in placements if p.role == "bhumi_amla" and not p.parameters.get("hub")]
    lines = defaultdict(list)
    for p in large:
        lines[round(p.position[1], 3)].append(p)
    heights = sorted(lines)
    gaps = [b - a for a, b in zip(heights, heights[1:])]
    loose = (unmirrored(placements, {"bhumi_amla"}, axis=0)
             + unmirrored(placements, {"bhumi_amla"}, axis=2, centre=axis))
    gandi_low = min((float(_lo(p)[1]) for p in tower), default=0.0)
    gandi_high = max((float(_hi(p)[1]) for p in tower), default=0.0)
    ok = (len(heights) == storeys and all(len(lines[y]) == 4 for y in heights) and not loose
          and (len(gaps) < 2 or max(gaps) - min(gaps) < .06)
          and all(gandi_low - .01 <= y <= gandi_high + .01 for y in heights))
    yield ("bhumis_marked", ok, f"Each of the {storeys} bhumis carries a bhumi-amla on every corner, at even heights.",
           f"The tower's {storeys} bhumis should each carry four corner discs.",
           [p.id for p in placements if p.role == "bhumi_amla"] * (not ok))

    # 4. A ribbed amalaka crowns the tower, wider than the tower's top, with the finial above it.
    ribs = [p for p in placements if p.role == "amalaka" and "rib" in p.parameters]
    angles = sorted(math.atan2(float(_points(p)[:, 2].mean()) - axis, float(_points(p)[:, 0].mean())) % TAU for p in ribs)
    gaps = [b - a for a, b in zip(angles, angles[1:])] + ([angles[0] + TAU - angles[-1]] if angles else [])
    disc = [p for p in placements if p.role == "amalaka" and "rib" not in p.parameters]
    crown = [p for p in placements if p.role in {"kalasa", "ayudha", "khapuri"} and abs(p.position[2] - axis) < 1.0]
    disc_top = max((float(_hi(p)[1]) for p in disc), default=0.0)
    apex = max((float(_hi(p)[1]) for p in placements), default=0.0)
    ok = (len(ribs) >= 8 and len(ribs) % 2 == 0 and gaps and max(gaps) - min(gaps) < .03
          and bool(disc) and max(p.dimensions[0] for p in disc) / 2 > (widths[-1] if widths else 1e9) * 1.1
          and bool(crown) and min(float(_lo(p)[1]) for p in crown) > disc_top - .05
          and abs(max(float(_hi(p)[1]) for p in crown) - apex) < 1e-3
          and all(abs(p.position[2] - axis) < .05 for p in disc + crown))
    yield ("amalaka_crowns_the_tower", ok, "A ribbed amalaka, wider than the tower's top, carries the finial on the axis.",
           "The amalaka is missing from the tower's head, or its ribs or finial are out of place.",
           [p.id for p in ribs + disc + crown] * (not ok))

    # 5. The porch stands before the sanctuary, wider than it and lower than its tower.
    porch = _select(placements, "bada", part="porch")
    deul = _select(placements, "bada", part="deul")
    wide = lambda members: max(float(_hi(p)[0]) for p in members) - min(float(_lo(p)[0]) for p in members)
    west = min((float(_lo(p)[2]) for p in deul), default=0.0)
    front = [p for p in placements if float(_hi(p)[2]) < west + .1]      # everything west of the sanctuary
    ok = (porch and deul and wide(porch) > wide(deul) + .4
          and max(float(_hi(p)[2]) for p in porch) <= max(float(_hi(p)[2]) for p in deul) - .5 * form.defaults[0] / 3
          and min(float(_lo(p)[2]) for p in porch) < min(float(_lo(p)[2]) for p in deul) - 1.0
          and float(np.mean([p.position[2] for p in porch])) < axis
          and max(float(_hi(p)[1]) for p in front) < gandi_high - .05 * form.defaults[1])
    yield ("porch_wider_and_lower", ok, "The porch stands west of the sanctuary, wider than it and lower than its tower.",
           "The porch is no longer wider than the sanctuary, or rises above its tower.",
           [p.id for p in porch] * (not ok))

    # 6. The porch roof diminishes: each pidha is a riser under a cushion that overhangs it.
    tiers = defaultdict(lambda: defaultdict(list))
    for p in placements:
        if p.role == "pidha" and "tier" in p.parameters and "lift" in p.parameters:
            tiers[p.parameters["tier"]][p.parameters["lift"]].append(p)
    reach = lambda members: max(max(abs(float(_lo(p)[0])), abs(float(_hi(p)[0]))) for p in members)
    numbers = sorted(tiers)
    bad = [p.id for k in numbers if "riser" in tiers[k] and "cushion" in tiers[k] and reach(tiers[k]["cushion"]) <= reach(tiers[k]["riser"]) + .05
           for p in tiers[k]["cushion"] + tiers[k]["riser"]]
    shrinking = [reach(tiers[k]["cushion"]) for k in numbers if "cushion" in tiers[k]]
    ok = len(numbers) >= 2 and not bad and all(a > b + .05 for a, b in zip(shrinking, shrinking[1:]))
    yield ("pidha_tiers_diminish", ok, "The porch roof rises in tiers, each a riser under a cushion, each smaller than the last.",
           "The porch roof's tiers no longer diminish.", bad + [p.id for k in numbers for p in tiers[k]["cushion"]] * (not ok))

    # 7. Over the porch door sit the nine planets in a row.
    planets = [p for p in placements if p.role == "navagraha" and p.parameters.get("construction") == "seated planet"]
    xs = sorted(p.position[0] for p in planets)
    gaps = [b - a for a, b in zip(xs, xs[1:])]
    lintels = [p for p in porch if p.parameters.get("face") == "f" and p.parameters.get("unit") == "lintel"]
    lintel_top = max((float(_hi(p)[1]) for p in lintels), default=0.0)
    ok = (len(planets) == 9 and gaps and max(gaps) - min(gaps) < .02 and not unmirrored(placements, {"navagraha"}, axis=0)
          and max(abs(p.position[2] - planets[0].position[2]) for p in planets) < .02
          and lintels and lintel_top - .7 < min(float(_lo(p)[1]) for p in planets) < lintel_top - .05)
    yield ("nine_planets_over_the_door", ok, "Nine planets are carved in a row on the lintel of the porch door.",
           "The nine planets are missing from the porch door, or no longer sit in an even row on its lintel.",
           [p.id for p in placements if p.role == "navagraha"] * (not ok))

    # 8. The early porch keeps a clerestory of windows between its two slopes.
    if plan == "flat-porch":
        band = [p for p in placements if p.role == "clerestory"]
        lower = [p for p in placements if p.role == "pidha" and p.parameters.get("tier") == 1]
        upper = [p for p in placements if p.role == "pidha" and p.parameters.get("tier") == 2]
        windows = _openings(band) if band else 0
        ok = (windows >= 6 and bool(band and lower and upper)
              and min(float(_lo(p)[1]) for p in band) >= max(float(_hi(p)[1]) for p in lower) - .06
              and max(float(_hi(p)[1]) for p in band) <= min(float(_lo(p)[1]) for p in upper) + .06)
        yield ("clerestory_between_slopes", ok, "A clerestory of windows lights the porch between its two slopes.",
               "The porch's clerestory is missing from between its slopes, or has lost its windows.",
               [p.id for p in band] * (not ok))

    # 9. The dancing hall is open: two rows of four columns, each carrying a beam.
    if plan == "pidha-hall":
        shafts = _select(placements, "column_shaft")
        beams = _select(placements, "beam")
        caps = [p for p in placements if p.role == "capital"]
        columns = defaultdict(list)
        for p in shafts:
            columns[p.parameters.get("host_id")].append(p)
        bare = []
        for column in columns.values():
            x, z = column[0].position[0], column[0].position[2]
            top = max(float(_hi(p)[1]) for p in column + [c for c in caps if abs(c.position[0] - x) < .1 and abs(c.position[2] - z) < .1])
            span = (min(float(_lo(p)[0]) for p in column), max(float(_hi(p)[0]) for p in column),
                    min(float(_lo(p)[2]) for p in column), max(float(_hi(p)[2]) for p in column))
            if not any(abs(float(_lo(b)[1]) - top) < .08 and min(span[1], float(_hi(b)[0])) > max(span[0], float(_lo(b)[0]))
                       and min(span[3], float(_hi(b)[2])) > max(span[2], float(_lo(b)[2])) for b in beams):
                bare += [p.id for p in column]
        rows = {round(float(np.mean([p.position[0] for p in c])), 3) for c in columns.values()}
        ok = len(columns) == 8 and len(rows) == 2 and not bare and not _select(placements, "bada", part="hall")
        yield ("pillared_hall", ok, "The dancing hall stands open on two rows of four columns, each carrying a beam.",
               "The dancing hall's columns no longer stand in two rows under their beams.", bare + [p.id for p in shafts] * (not ok))
