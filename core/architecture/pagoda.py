"""Timber pagoda architect: the Japanese multi-storey tower (tō).

A pagoda is a frame, not a wall. Each storey is a ring of twelve posts tied by
beams; bracket arms step outward from every post to carry eaves far deeper
than the body is wide. Storeys shrink as they rise, each standing on beams
laid across the frame below. Through the middle runs the central pillar
(shinbashira): it stands on its own foundation stone, passes every storey
without bearing on them, and carries the bronze finial (sōrin).

Timber members are long pieces, as timber is. Only the podium is coursed stone.
"""
from __future__ import annotations

import math
import sys

from .historic import Composer, Form, clamp, extent, hull
from .schema import ArchitectInfo
from . import precinct

ARCHITECT = ArchitectInfo("pagoda", "1.0.0", "Pagoda Architect")
STYLE = "japanese"
KINDS = {
    "core_fill": "core",
    "podium": "foundation", "podium_paving": "slab", "step": "circulation", "foundation_stone": "foundation",
    "post": "column", "inner_post": "column", "central_pillar": "column", "strut": "column",
    "sill_beam": "beam", "tie_beam": "beam", "head_plate": "beam", "wall_seat": "beam", "collar": "beam", "eave_purlin": "beam", "cross_beam": "beam",
    "rafter": "beam", "bracket_block": "bracket", "bracket_arm": "bracket",
    "panel": "infill", "door": "infill", "lattice": "infill",
    "eave_roof": "roof", "balcony": "platform", "railing": "ornament", "sorin": "ornament",
}
KINDS.update(precinct.KINDS_GATE)
KINDS.update(precinct.KINDS)
FORMS = {form.name: form for form in (
    Form("japanese-pagoda", "Timber pagoda: diminishing storeys, bracketed deep eaves, free central pillar and finial",
         (15, 33, 15), ("five-storey", "three-storey"),
         frozenset({"podium", "post", "tie_beam", "bracket_arm", "eave_roof", "central_pillar", "cross_beam", "sorin"}),
         parameters=("precinct", "screens"),
         rules={"height_to_width": [1.3, 2.6], "depth_to_width": [0.95, 1.05],
                "width_meaning": "span of the lowest eaves", "plan": "three bays square",
                "structure": "post-and-beam timber frame with bracket sets; central pillar bears only the finial"}),
)}
TIMBER, PLASTER, TILE, BRONZE = (150, 62, 44, 255), (236, 228, 208, 255), (72, 78, 86, 255), (120, 150, 120, 255)
PALETTE = {"column": TIMBER, "beam": TIMBER, "bracket": TIMBER, "infill": PLASTER, "door": (110, 48, 36, 255),
           "lattice": (64, 104, 72, 255), "roof": TILE, "platform": TIMBER, "railing": TIMBER, "sorin": BRONZE,
           "central_pillar": (132, 96, 62, 255)}
# A pagoda is a cedar frame (hinoki posts, beams, brackets and doors) with
# lime-plaster infill panels, clay tiles on the eaves, a granite step and
# foundation stone on a coursed stone podium, and a bronze finial -- a copper
# alloy, so the substance registry records it as copper sheet.
SUBSTANCES = {
    "core_fill": "mud-brick",
    "podium": "limestone", "podium_paving": "limestone",
    "step": "granite", "foundation_stone": "granite",
    "post": "cedar", "inner_post": "cedar", "central_pillar": "cedar", "strut": "cedar",
    "sill_beam": "cedar", "tie_beam": "cedar", "head_plate": "cedar", "wall_seat": "cedar", "collar": "cedar",
    "eave_purlin": "cedar", "cross_beam": "cedar", "rafter": "cedar",
    "bracket_block": "cedar", "bracket_arm": "cedar",
    "panel": "lime-plaster", "door": "cedar", "lattice": "cedar",
    "eave_roof": "clay-roof-tile",
    "balcony": "cedar", "railing": "cedar", "sorin": "copper-sheet",
}
DEFAULT_SUBSTANCE = "cedar"
PALETTE.update(bonsho=(80,122,105,255), sling=(58,80,72,255))
SUBSTANCES.update(bonsho="bell-bronze", sling="wrought-iron", bellroof="clay-roof-tile")
SUBSTANCES.update(pad="granite", path="granite", pantile="clay-roof-tile", crest="clay-roof-tile")
PALETTE.update(latticebar=(91,48,29,255), stile=(115,54,29,255), washi=(250,237,198,255))
PALETTE.update(engawa=(182,127,79,255), kumiko=(87,48,32,255), common=(113,55,31,255), crest=(48,50,56,255))


class Pagoda(Composer):
    PALETTE = PALETTE

    def compose(self):
        self.ratio(self.h / self.w, "height/width", 1.3, 2.6)
        self.ratio(self.d / self.w, "depth/width", .95, 1.05)
        storeys = 5 if self.variant == "five-storey" else 3
        span = min(self.w, self.d)
        body = .44 * span                                   # first-storey frame, post to post
        body *= self.vary("body", .06)
        shrink = (.52 if storeys == 5 else .64) * self.vary("taper", .08)   # top storey as a share of the first
        hang = (span - body) / 2
        podium = clamp(.04 * self.h, .8, 1.6)
        finial = (.3 if storeys == 5 else .27) * self.h * self.vary("finial", .08)
        weights = [1.35 * self.vary("first_storey", .1)] + [1.0] * (storeys - 1)
        self.curve, self.lift = 1.55 * self.vary("roof_curve", .12), .16 * self.vary("corner_lift", .35)
        zone = self.h - podium - finial
        bases = [podium + zone * sum(weights[:k]) / sum(weights) for k in range(storeys + 1)]
        widths = [body * (1 - (1 - shrink) * k / (storeys - 1)) for k in range(storeys)]
        hangs = [hang * (1 - .22 * self.vary("eave_taper", .3) * k / (storeys - 1)) for k in range(storeys)]
        self.post_r = clamp(.03 * body, .14, .32)

        self.base(body / 2 + 1.7, podium)
        for k in range(storeys):
            above = widths[k + 1] / 2 if k + 1 < storeys else None
            self.storey(k, widths[k] / 2, hangs[k], bases[k], bases[k + 1], above)
        top = bases[-1]
        # The central pillar: spliced lengths, clear of every floor.
        joints = [podium + .3] + [bases[k] + .6 for k in sorted({storeys // 2, storeys - 1})] + [top + finial * .55]
        for index, (y0, y1) in enumerate(zip(joints, joints[1:])):
            self.add("central_pillar", (0, (y0 + y1) / 2, 0), (.7, y1 - y0, .7), "CYLINDER",
                     radius=.35 - .05 * index, height=y1 - y0, sections=12, splice=index,
                     construction="hinoki cypress log")
        self.sorin(top, finial)
        if not isinstance(self.request.parameters.get("precinct", False), bool):
            raise ValueError("precinct must be boolean")
        if self.request.parameters.get("precinct"):
            precinct.attach(self)
        return self.document({"typology": f"{storeys}-storey pagoda", "storeys": storeys,
                              "body_widths": [round(v, 3) for v in widths],
                              "eave_overhangs": [round(v, 3) for v in hangs],
                              "eave_to_body": round(span / body, 2), "taper": shrink,
                              "finial_share": round(finial / self.h, 2), "bays": 3,
                              "structure": "post-and-beam frame; storeys stand on cross beams; "
                                           "central pillar is independent and carries the finial"})

    def base(self, half, top):
        self.shell("podium", -half, half, -half, half, 0, top, .5)
        self.core(-half + .5, half - .5, 0, top - .2, -half + .5, half - .5, construction_note="rammed earth and rubble")
        self.slab("podium_paving", -half + .5, half - .5, -half + .5, half - .5, top - .2, top, 1.2)
        steps = int(math.ceil(top / .2))
        for j in range(steps):
            self.member("step", -1.6, 1.6, 0, (j + 1) * top / steps, -half - (steps - j) * .32, -half - (steps - j - 1) * .32,
                        construction="granite step")
        self.member("foundation_stone", -.8, .8, top - .2, top + .3, -.8, .8, construction="shinso foundation stone")

    def ring(self, role, half, y0, y1, section, **params):
        """Four beams around a square, lapped at the corners."""
        s = section / 2
        for sign in (-1, 1):
            self.member(role, -half - s, half + s, y0, y1, sign * half - s, sign * half + s, **params)
            self.member(role, sign * half - s, sign * half + s, y0, y1, -half + s, half - s, **params)

    def storey(self, k, c, hang, y0, y1, above):
        r = self.post_r
        height = y1 - y0
        sill = y0 + .22
        head = sill + .52 * height                         # top of the posts
        plate = head + .62                                 # top of the bracket zone
        marks = [-c, -c / 3, c / 3, c]
        edge = [(x, z) for x in marks for z in marks if abs(x) == c or abs(z) == c]
        self.ring("sill_beam", c, y0, sill, 2 * r, storey=k)
        for x, z in edge:
            self.add("post", (x, (sill + head) / 2, z), (2 * r, head - sill, 2 * r), "CYLINDER",
                     radius=r, height=head - sill, sections=12, storey=k, construction="hinoki post")
        self.ring("tie_beam", c, head - .34, head - .04, r * 1.2, storey=k, construction="head tie through the posts")
        if k == 0:
            for x in (-c / 3, c / 3):
                for z in (-c / 3, c / 3):
                    self.add("inner_post", (x, (y0 + plate) / 2, z), (2.4 * r, plate - y0, 2.4 * r), "CYLINDER",
                             radius=1.2 * r, height=plate - y0, sections=12, storey=k)
        # Infill between posts: doors on the axes, plaster and lattice beside them.
        start = len(self.placements)
        for bay, (a, b) in enumerate(zip(marks, marks[1:])):
            x0, x1 = a + r, b - r
            role = "door" if bay == 1 else "panel"
            # A doorway is closed by hinged board leaves (itakarado), not by one sheet across the bay.
            leaves = max(2, 2 * math.ceil((x1 - x0) / 2.4 - 1e-9)) if role == "door" else 1
            for leaf in range(leaves):
                self.member(role, x0 + (x1 - x0) * leaf / leaves, x0 + (x1 - x0) * (leaf + 1) / leaves,
                            sill, head - .34, -c - .04, -c + .04, storey=k, leaf=leaf)
            if bay != 1 and k == 0:
                bars = 7
                for j in range(bars):
                    x = x0 + (x1 - x0) * (j + .5) / bars
                    self.member("lattice", x - .035, x + .035, sill + .9, head - .9, -c - .07, -c - .04, storey=k)
        reach = hang * .36
        self.kumimono(k, marks, head, plate, reach)
        self.eaves(k, c, hang, above + .12 if above else .55, plate, y1, reach)
        self.spin(start)
        self.ring("head_plate", c, plate - .16, plate, 1.6 * r, storey=k)
        # Two through girders on tie-beam blocks, crossed by two headers.
        # Keep the wall plate clear above for the cambered rafter seats.
        axis = above or .62
        end = c - .8*r
        half = min(.12, (end-axis)*.75)
        for sign in (-1, 1):
            for side in (-1, 1):
                x = side*(c-.65*r)
                self.member("bracket_block", x-.65*r, x+.65*r, head-.04, plate-.42,
                            sign*axis-half, sign*axis+half, storey=k, joint="hari seat")
            self.member("cross_beam", -c, c, plate-.42, plate-.18,
                        sign*axis-half, sign*axis+half, storey=k, joint="hari")
            self.member("cross_beam", sign*axis-half, sign*axis+half, plate-.18, plate,
                        -axis-half, axis+half, storey=k, joint="header")
        if not above:
            # The terminal frame surrounds, but never bears on, the mast.
            crown = y1-.26
            self.ring("collar", axis, crown-.14, crown, .22, storey=k)
            for x in (-axis, axis):
                for z in (-axis, axis):
                    self.member("strut", x-half, x+half, plate, crown-.14,
                                z-half, z+half, storey=k)
        else:
            upper = [-above, -above / 3, above / 3, above]
            for x in upper:
                for z in upper:
                    if abs(x) == above or abs(z) == above:
                        self.member("strut", x - .8 * r, x + .8 * r, plate if abs(x) == above else plate-.18, y1, z - .8 * r, z + .8 * r, storey=k)
        if k:
            deck = c + .75
            for sign in (-1, 1):
                self.member("balcony", -deck, deck, y0 + .12, y0 + .2, *sorted((sign * (c + r), sign * deck)), storey=k)
                self.member("balcony", *sorted((sign * (c + r), sign * deck)), y0 + .12, y0 + .2, -c - r, c + r, storey=k)
            self.ring("railing", deck - .06, y0 + .82, y0 + .9, .08, storey=k)
            for x in (-deck + .06, 0, deck - .06):
                for z in (-deck + .06, 0, deck - .06):
                    if abs(x) > 1 or abs(z) > 1:
                        self.member("railing", x - .04, x + .04, y0 + .2, y0 + .82, z - .04, z + .04, storey=k)

    def kumimono(self, k, marks, head, plate, reach):
        """Three outward steps. Each makito sits on the previous hijiki's nose."""
        c, r = marks[-1], self.post_r
        step = reach / 3
        lift = (plate - .16 - head) / 3
        for x in marks:
            if x != c:  # adjacent faces share the daito and inner seat
                self.member("bracket_block", x-r, x+r, head, head+.48*lift, -c-r, -c+r,
                            storey=k, joint="daito")
                self.member("bracket_block", x-.58*r, x+.58*r, head+lift, plate-.16,
                            -c-.58*r, -c+.58*r, storey=k, joint="plate seat")
            for tier in range(3):
                y, z = head + tier*lift, -c - tier*step
                if tier:
                    self.member("bracket_block", x-.75*r, x+.75*r, y, y+.48*lift,
                                z-.68*r, z+.68*r, storey=k, joint="makito", tier=tier)
                # Split the corner's first arm into two tails at a common hub.
                back = z+.65*r
                if not tier and abs(x) == c:
                    back = z-.58*r if x == c else z+.58*r
                self.member("bracket_arm", x-.58*r, x+.58*r, y+.48*lift, y+lift,
                            z-step-.75*r, back, storey=k, joint="hijiki", tier=tier)

    def eaves(self, k, c, hang, inner, plate, top, reach):
        """Set out tiles, flying rafters and the cambered kayaoi on common rays."""
        edge, seat = c + hang, c + reach
        bearing = (edge-seat)/(edge-inner)
        wall = (edge-c)/(edge-inner)
        # Solve for the lip instead of letting a fixed roof intersect the brackets.
        lip = top - (top-plate-.26)/(1-bearing**self.curve)

        def surface(u, s):
            return self.roof_y(u, s, lip, top-lip, hang)

        pitch = {"concept": .95, "standard": .55}.get(self.detail, .38)
        n = 2 * math.ceil(edge / pitch)
        rays = [j/n for j in range(-n+1, n, 2)]
        # Mitred purlin ends meet on the hips; top arris follows the rafter feet.
        stations = [-1, *rays, 1]
        for a, b in zip(stations, stations[1:]):
            pts = [(s*d, y, -d) for s in (a, b) for d in (seat-.1, seat+.1)
                   for y in (plate-.16, surface(bearing, s)-.26)]
            self.mesh("eave_purlin", hull(pts), storey=k)
            pts = [(s*d, y, -d) for s in (a, b) for d in (c-.09, c+.09)
                   for y in (plate, surface(wall, s)-.26)]
            self.mesh("wall_seat", hull(pts), storey=k)
        knots = sorted({0, bearing, wall, *(i/5 for i in range(1, 5) if i/5 < wall)})
        for s in rays:
            for a, b in zip(knots, knots[1:]):
                if b-a < 1e-6:
                    continue
                pts = []
                for u in (a, b):
                    d = edge + (inner-edge)*u
                    pts.extend((s*d+dx, surface(u, s)-dy, -d)
                               for dx in (-.055, .055) for dy in (.14, .26))
                self.mesh("rafter", hull(pts), storey=k,
                          construction="hien-daruki" if a < bearing else "ji-daruki")
        self.roof_side(k, edge, inner, lip, top-lip, hang)

    def roof_y(self, u, s, eave_y, rise, hang):
        """Concave slope from eave (u=0) to body (u=1); corners (|s|=1) lift."""
        return eave_y + rise * u ** self.curve + self.lift * hang * abs(s) ** 3 * (1 - u) ** 2

    def roof_side(self, k, eave, inner, eave_y, rise, hang):
        """One of four roof slopes, facing -Z, as courses of tile."""
        rings = 5
        cuts = max(6, int(math.ceil(2 * eave / 1.3)) // 2 * 2)
        for i in range(rings):
            for j in range(cuts):
                pts = []
                for u in (i / rings, (i + 1) / rings):
                    half = eave + (inner - eave) * u
                    for s in (-1 + 2 * j / cuts, -1 + 2 * (j + 1) / cuts):
                        y = self.roof_y(u, s, eave_y, rise, hang)
                        pts += [(s * half, y, -half), (s * half, y - .14, -half)]
                self.mesh("eave_roof", hull(pts), storey=k, course=i, construction="tile on boarded rafters")

    def sorin(self, base, height):
        """Bronze finial: dew basin, bowl, nine rings, water-flame and jewel."""
        self.member("sorin", -.75, .75, base - .05, base + .3, -.75, .75, part="roban")
        y = base + .3
        self.lathe("sorin", 0, 0, [(y, .62), (y + .25, .5), (y + .42, .2)], sides=12, part="fukubachi")
        self.lathe("sorin", 0, 0, [(y + .42, .2), (y + .5, .5), (y + .58, .2)], sides=12, part="ukebana")
        mast_top = base + height
        self.add("sorin", (0, (y + .58 + mast_top - .5) / 2, 0), (.2, mast_top - .5 - y - .58, .2), "CYLINDER",
                 radius=.1, height=mast_top - .5 - y - .58, sections=8, part="mast")
        rings0, rings1 = y + .8, base + height * .68
        for n in range(9):
            centre = rings0 + (rings1 - rings0) * n / 8
            radius = .56 - .03 * n
            self.drum("sorin", 0, 0, centre - .05, centre + .05, radius, radius, 12, part="kurin", ring=n)
        flame = base + height * .72
        for sign in (-1, 1):
            pts = [(sign * a, flame + b, c) for a, b in ((.1, 0), (.5, height * .06), (.1, height * .15))
                   for c in (-.02, .02)] + [(sign * .1, flame + height * .15, 0)]
            self.mesh("sorin", hull(pts), part="suien")
        self.lathe("sorin", 0, 0, [(mast_top - .5, .1), (mast_top - .3, .24), (mast_top, .03)], sides=10, part="hoju")


Pagoda.module = sys.modules[__name__]
Pagoda.TIMBER_KINDS = frozenset({"beam", "bracket", "column", "infill", "platform"})


def build_document(request):
    return Pagoda(request).compose()


def random_controls(product, rng):
    width = rng.randint(12, 18)
    return {"width": width, "height": round(width * rng.uniform(1.9, 2.4)), "depth": width,
            "bays": None, "levels": None, "detail": rng.choice(("concept", "standard"))}


def rule_checks(document, form):
    placements = [p for p in document.placements if not p.id.startswith(("gate.", "hall."))]
    tiers, frames = {}, {}
    for p in placements:
        if p.role == "eave_roof":
            tiers.setdefault(int(p.parameters.get("storey", -1)), []).append(p)
        if p.role == "post":
            frames.setdefault(int(p.parameters.get("storey", -1)), []).append(p)
    spans = [extent(tiers[k])[1][0] - extent(tiers[k])[0][0] for k in sorted(tiers)]
    shrinking = len(spans) in (3, 5) and all(a > b + .05 for a, b in zip(spans, spans[1:]))
    checks = [("diminishing_storeys", shrinking, "An odd number of roofs, each narrower than the one below.",
               "The roofs no longer diminish in an odd-numbered series.", [])]
    if spans and 0 in frames:
        body = extent(frames[0])[1][0] - extent(frames[0])[0][0]
        checks.append(("deep_eaves", spans[0] >= 1.8 * body, "The lowest eaves span nearly twice the body.",
                       "The eaves are too shallow for a bracketed pagoda.", []))
    pillar = sorted((p for p in placements if p.role == "central_pillar"), key=lambda p: p.position[1])
    roofs = [p for p in placements if p.role == "eave_roof"]
    whole = bool(pillar) and all(abs((a.position[1] + a.dimensions[1] / 2) - (b.position[1] - b.dimensions[1] / 2)) < 1e-3
                                 for a, b in zip(pillar, pillar[1:]))
    if pillar and roofs:
        whole = whole and pillar[-1].position[1] + pillar[-1].dimensions[1] / 2 > extent(roofs)[1][1] \
            and all(abs(p.position[0]) < 1e-6 and abs(p.position[2]) < 1e-6 for p in pillar)
    stones = [p for p in placements if p.role == "foundation_stone"]
    whole = whole and len(stones) == 1 and abs(extent(stones)[1][1] - extent(pillar)[0][1]) < .001 \
        and all(abs(stones[0].position[i]) < .001 for i in (0, 2))
    free = all(max(abs(p.position[i])-p.dimensions[i]/2 for i in (0, 2)) > .35
               for p in placements if p.role in {"cross_beam", "strut", "collar", "inner_post", "head_plate"})
    checks.append(("free_mast", free, "Framing clears the mast.", "Framing intrudes on the mast.", []))
    checks.append(("continuous_central_pillar", whole, "The central pillar runs unbroken from its stone to the finial.",
                   "The central pillar is broken, off axis, or stops below the top roof.", [p.id for p in pillar] if not whole else []))
    posts = {}
    for k, members in frames.items():
        posts[k] = len(members)
    checks.append(("three_bay_frames", bool(posts) and set(posts.values()) == {12}, "Every storey is a ring of twelve posts.",
                   "A storey has lost a post.", []))
    seated = bool(frames) and all(bracket_bearings([p for p in placements if p.parameters.get("storey") == k])
                                  for k in frames)
    checks.append(("bracket_bearings", seated, "Three steps carry each outer purlin.",
                   "A post-to-purlin bracket chain is incomplete or unseated.", []))
    for k in frames:
        parts = [p for p in placements if p.parameters.get("storey") == k]
        plates = [p for p in parts if p.role == "head_plate"]
        seats = [p for p in parts if p.role == "wall_seat"]
        beams = [p for p in parts if p.role == "cross_beam"]
        blocks = [p for p in parts if p.parameters.get("joint") == "hari seat"]
        ties = [p for p in parts if p.role == "tie_beam"]
        girders = [p for p in beams if p.parameters.get("joint") == "hari"]
        headers = [p for p in beams if p.parameters.get("joint") == "header"]
        supports = [p for p in parts if p.role == "strut"]
        count = sum(p.role == "eave_purlin" for p in parts)
        if not (len(plates) == len(beams) == 4 and len(seats) == count > 0
                and len(blocks) == 4 and len(girders) == len(headers) == 2
                and all(any(rests(b, t) for t in ties) for b in blocks)
                and all(sum(rests(g, b) for b in blocks) == 2 for g in girders)
                and all(rests(h, g) for h in headers for g in girders)
                and len(supports) == (4 if k == max(frames) else 12)
                and all(any(rests(s, p) for p in plates) for s in seats)
                and all(any(rests(s, b) for b in beams) for s in supports)):
            checks.append(("roof_frame", False, "", "Broken wall seats or transverse frame.", []))
            break
    else:
        checks.append(("roof_frame", True, "Wall seats and struts bear on timber.", "", []))
    if document.request.parameters.get("precinct"):
        axis = -min(document.request.width or 15, document.request.depth or 15)/2 - 8
        issues = list(precinct.defects(document.placements, axis, setting=document.request.parameters.get("screens", "open")))
        issues.extend(precinct.gate_defects(document.placements, axis))
        if not precinct.bell_supported(document.placements):
            issues.append("bell suspension or frame")
        checks.append(("precinct", not issues, "Hall supported; screens seated.", ", ".join(issues), []))
    return checks


def rests(upper, lower):
    return (abs(upper.position[1] - lower.position[1]
                - (upper.dimensions[1] + lower.dimensions[1])/2) < .0001
            and all(abs(upper.position[i] - lower.position[i]) <
                    (upper.dimensions[i] + lower.dimensions[i])/2 - .01 for i in (0, 2)))

def bracket_bearings(members):
    """Follow vertical bearing faces from posts to the outer purlin, per storey."""
    def select(role, joint=None, tier=None):
        return [p for p in members if p.role == role
                and (joint is None or p.parameters.get('joint') == joint)
                and (tier is None or p.parameters.get('tier') == tier)]

    posts = select('post')
    supports = select('bracket_block', 'daito')
    if len(supports) != 12 or not all(any(rests(b, p) for b in supports) for p in posts):
        return False
    for tier in range(3):
        arms = select('bracket_arm', 'hijiki', tier)
        if len(arms) != 16 or not all(any(rests(a, b) for b in supports) for a in arms):
            return False
        supports = select('bracket_block', 'makito', tier+1) if tier < 2 else select('eave_purlin')
        if not all(any(rests(b, a) for b in supports) for a in arms):
            return False
    return True
