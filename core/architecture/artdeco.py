"""Art Deco architect: the setback skyscraper.

The form is a law before it is a style. New York's 1916 Zoning Resolution let a
building fill its lot up to a street-wall height. Above that, every part had to
stay under a sky-exposure plane leaning in from the lot line, except a tower
covering no more than a quarter of the lot, which could rise without limit. A
tall building on a full lot therefore steps back in tiers and ends in a slender
shaft. The architects of the 1920s dressed that envelope in unbroken vertical
piers with recessed spandrels and glass between them, and gave it a crown.

``spire-crown`` ends in diminishing metal tiers and a needle. ``stepped-crown``
ends in a ziggurat of clad tiers, a glazed lantern and a mast.

The model is a full-block site: the plane applies on all four lot lines. The
stone piers are cladding one tier high, laid as a stack of stones. Each stack
stands on the podium or on a concealed iron frame column, so no pier carries
the tiers above it. The frame columns are spliced every few storeys. The crown
is a light iron frame clad in sheet or stone slabs, and the needle is sheet
laid in courses on iron rafters.
"""
from __future__ import annotations

from collections import defaultdict
import math
import sys

from .historic import clamp, extent, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo("artdeco", "1.0.0", "Art Deco Skyscraper Architect")
STYLE = "artdeco-setback"
PRODUCT = "artdeco-tower"
REGION = "New York City and the North American cities that copied its zoning"
PERIOD = "Setback skyscrapers under the 1916 Zoning Resolution, about 1923–1940"
VARIANTS = ("spire-crown", "stepped-crown")
KINDS = {
    "plinth": "foundation", "core_fill": "core", "plaza_paving": "slab",
    "pier": "column", "frame_column": "column", "mullion": "column",
    "spandrel": "panel", "glazing": "window", "parapet": "trim", "setback_ornament": "ornament",
    "setback_terrace": "slab", "shaft_cap": "slab",
    "portal_glazing": "window", "portal_surround": "trim", "portal_frame": "trim",
    "crown_tier": "roof", "crown_frame": "beam", "crown_ornament": "ornament",
    "lantern_post": "column", "lantern_glazing": "window",
    "finial": "roof", "finial_rafter": "beam",
}
REQUIRED = {"plinth", "core_fill", "pier", "frame_column", "spandrel", "glazing", "parapet", "setback_terrace",
            "portal_glazing", "crown_tier", "finial"}
FORMS = {PRODUCT: form(
    PRODUCT, "Setback skyscraper under a sky-exposure plane: stepped tiers, a quarter-lot tower, unbroken piers and a crown",
    (36, 120, 36), VARIANTS, REQUIRED,
    lines={"ornament": ("chevron", "sunburst", "ziggurat"), "piers": ("single", "paired", "finned"),
           "setbacks": ("symmetric", "street-stepped"), "portal": ("triple-bay", "stepped-arch")},
    size={"width": (28, 44), "height": (84, 180), "depth": (28, 44)},
    ratios={"depth/width": (.8, 1.25), "height/width": (2.6, 4.6)},
    region=REGION, period=PERIOD,
    sky_exposure="one metre of setback for every four metres of rise above the street wall",
    tower_share="the tower covers at most a quarter of the lot and is exempt from the plane",
    site="a full block: the plane applies on all four lot lines")}
DEFAULT_SUBSTANCE = "limestone"
SUBSTANCES = {"plinth": "granite", "plaza_paving": "granite", "core_fill": "cast-concrete",
              "frame_column": "wrought-iron", "spandrel": "terracotta", "glazing": "window-glass",
              "setback_terrace": "cast-concrete", "shaft_cap": "cast-concrete",
              "portal_glazing": "window-glass", "portal_frame": "copper-sheet",
              "lantern_post": "wrought-iron", "lantern_glazing": "window-glass", "finial": "wrought-iron",
              "crown_frame": "wrought-iron", "finial_rafter": "wrought-iron"}
TOL = 1e-4
SLOPE = 4.0         # metres of rise the plane allows for each metre of setback
PIER = .8           # a pier is square in plan
RECESS = .3         # spandrels and glass stand this far behind the pier face
SKIN = .2
PODIUM = .6
ROOF = .3
STONE = 3.0         # the longest stone in a pier stack, a mullion or a lintel
COLUMN = .6         # a built-up iron column, inside the footprint of the pier it carries
SPLICE = 11.5       # the longest lift of an iron frame column between splices
UNIT = 3.1          # the widest spandrel, parapet stone or pane set in one piece
random_controls = controls_for(sys.modules[__name__])


def _odd(value, low):
    return max(low, 2 * round((value - 1) / 2) + 1)


def _spread(total, steps):
    """Cumulative setbacks, in bays, that reach ``total`` in ``steps`` steps of at least one bay."""
    return [round(total * j / steps) for j in range(steps + 1)]


class Tower(Poem):
    PALETTE = {"plinth": (96, 92, 90, 255), "core_fill": (150, 148, 142, 255), "plaza_paving": (120, 116, 112, 255),
               "pier": (214, 206, 188, 255), "mullion": (204, 196, 178, 255), "frame_column": (70, 72, 78, 255),
               "spandrel": (120, 86, 66, 255), "glazing": (48, 66, 78, 255), "parapet": (206, 198, 180, 255),
               "setback_ornament": (188, 150, 84, 255), "setback_terrace": (150, 146, 138, 255),
               "shaft_cap": (150, 146, 138, 255), "portal_glazing": (40, 54, 64, 255),
               "portal_surround": (220, 212, 194, 255), "portal_frame": (164, 122, 62, 255),
               "crown_ornament": (188, 150, 84, 255), "lantern_post": (70, 72, 78, 255),
               "lantern_glazing": (226, 206, 130, 255), "finial": (176, 180, 186, 255),
               "crown_frame": (70, 72, 78, 255), "finial_rafter": (70, 72, 78, 255)}
    TIMBER_KINDS = frozenset()

    def compose(self):
        w, d, h = self.w, self.d, self.h
        bay = 4.0 * self.vary("bay", .1)
        self.nx, self.nz = _odd((w - PIER) / bay, 7), _odd((d - PIER) / bay, 7)
        self.xs = [-(w - PIER) / 2 + i * (w - PIER) / self.nx for i in range(self.nx + 1)]
        self.zs = [-(d - PIER) / 2 + i * (d - PIER) / self.nz for i in range(self.nz + 1)]
        mx, mz = self.xs[1] - self.xs[0], self.zs[1] - self.zs[0]
        # The tower keeps at most half of each side, so at most a quarter of the lot.
        side, deep = math.ceil(self.nx / 4), math.ceil(self.nz / 4)
        shift = 1 if self.line("setbacks") == "street-stepped" else 0     # the tower stands back from the street
        steps = min(side, deep - shift)
        sides, fronts, backs = _spread(side, steps), _spread(deep + shift, steps), _spread(deep - shift, steps)
        self.plans = list(zip(sides, fronts, backs))                      # bays set back, tier by tier
        self.storey = 3.7 * self.vary("storey", .04)
        self.crest = 2.6 if self.line("piers") == "finned" else 1.4       # what stands above a tier's roof
        crown = clamp(.17 * h * self.vary("crown", .1), 14.0, 34.0)
        top = math.floor((h - crown - PODIUM) / self.storey)
        counts = [max(5, round(.2 * h * self.vary("street-wall", .1) / self.storey))]
        for j, (s, f, b) in enumerate(self.plans[1:-1], 1):
            reach = min(s * mx, f * mz, b * mz) * (.92 + (self.vary(f"tier-{j}", .08) - 1)) - .02
            counts.append(min(counts[0] + math.floor(SLOPE * reach / self.storey), top - 4 * (steps - j)))
        counts.append(top)
        if any(b - a < 2 for a, b in zip(counts, counts[1:])):
            raise ValueError(f"{PRODUCT} is too low for its setbacks on this lot")
        self.levels_at = [PODIUM + n * self.storey for n in counts]       # roof level of each tier
        self.portal_bays = {(self.nx - 1) // 2 + k for k in ((-1, 0, 1) if self.line("portal") == "triple-bay" else (0,))}
        self.portal_storeys = 3 if self.line("portal") == "triple-bay" else 4
        self.podium("plinth", -w / 2, w / 2, -d / 2, d / 2, 0, PODIUM, paving="plaza_paving", thickness=.4)
        base = PODIUM
        for tier, roof in enumerate(self.levels_at):
            self.tier(tier, base, roof, counts[tier - 1] if tier else 0, counts[tier])
            base = roof
        self.portal()
        self.crown(self.levels_at[-1])
        (x0, x1), (z0, z1) = self.footprint(len(self.plans) - 1)
        return self.document({"region": REGION, "period": PERIOD, "tiers": len(self.plans),
                              "storeys": counts[-1], "storey_height": round(self.storey, 3),
                              "street_wall": round(self.levels_at[0] + self.crest, 3),
                              "tower_share_of_lot": round((x1 - x0) * (z1 - z0) / (w * d), 4),
                              "sky_exposure_slope": SLOPE,
                              "construction": "stone piers one tier high on a concealed iron frame; "
                                              "terracotta spandrels and glass between them"})

    # ------------------------------------------------------------ plan
    def lines(self, tier):
        s, f, b = self.plans[tier]
        return self.xs[s:self.nx - s + 1], self.zs[f:self.nz - b + 1]

    def footprint(self, tier):
        xs, zs = self.lines(tier)
        return (xs[0] - PIER / 2, xs[-1] + PIER / 2), (zs[0] - PIER / 2, zs[-1] + PIER / 2)

    def faces(self, tier):
        """(name, axis the face runs along, its pier lines, its outer plane, the way in)."""
        xs, zs = self.lines(tier)
        (x0, x1), (z0, z1) = self.footprint(tier)
        return (("front", "x", xs, z0, 1), ("back", "x", xs, z1, -1), ("left", "z", zs, x0, 1), ("right", "z", zs, x1, -1))

    def cut(self, role, x0, x1, y0, y1, z0, z1, limits=(UNIT, STONE, UNIT), **params):
        """A box laid as pieces no longer than ``limits`` along x, y and z."""
        spans = []
        for low, high, limit in ((x0, x1, limits[0]), (y0, y1, limits[1]), (z0, z1, limits[2])):
            low, high = sorted((low, high))
            count = max(1, math.ceil((high - low) / limit - 1e-9))
            spans.append([(low + (high - low) * k / count, low + (high - low) * (k + 1) / count) for k in range(count)])
        for xa, xb in spans[0]:
            for j, (ya, yb) in enumerate(spans[1]):
                for za, zb in spans[2]:
                    self.member(role, xa, xb, ya, yb, za, zb, lift=j, **params)

    def panel(self, role, axis, a0, a1, y0, y1, plane, inward, depth, thickness, limits=(UNIT, STONE), **params):
        """A member in a face: ``depth`` behind the face plane, ``thickness`` thick, in pieces within ``limits``."""
        c0, c1 = sorted((plane + inward * depth, plane + inward * (depth + thickness)))
        if axis == "x":
            return self.cut(role, a0, a1, y0, y1, c0, c1, (limits[0], limits[1], 9.), **params)
        return self.cut(role, c0, c1, y0, y1, a0, a1, (9., limits[1], limits[0]), **params)

    # ------------------------------------------------------------ tiers
    def tier(self, tier, base, roof, first, last):
        xs, zs = self.lines(tier)
        last_tier = tier == len(self.plans) - 1
        for x in xs:
            for z in zs:
                if x in (xs[0], xs[-1]) or z in (zs[0], zs[-1]):
                    if tier:
                        self.cut("frame_column", x - COLUMN / 2, x + COLUMN / 2, PODIUM, base,
                                 z - COLUMN / 2, z + COLUMN / 2, (9., SPLICE, 9.), tier=tier,
                                 construction="riveted iron frame, spliced")
                    self.cut("pier", x - PIER / 2, x + PIER / 2, base, roof + self.crest,
                             z - PIER / 2, z + PIER / 2, tier=tier, construction="stone cladding pier")
        paired = self.line("piers") == "paired"
        for face, axis, marks, plane, inward in self.faces(tier):
            for bay, (m0, m1) in enumerate(zip(marks, marks[1:])):
                a0, a1 = m0 + PIER / 2, m1 - PIER / 2
                portal = tier == 0 and face == "front" and bay in self.portal_bays
                for n in range(self.portal_storeys if portal else first, last):
                    y = PODIUM + n * self.storey
                    self.panel("spandrel", axis, a0, a1, y, y + 1.3, plane, inward, RECESS, SKIN,
                               tier=tier, face=face, bay=bay, storey=n)
                    self.panel("glazing", axis, a0, a1, y + 1.3, y + self.storey, plane, inward, RECESS, SKIN,
                               tier=tier, face=face, bay=bay, storey=n)
                self.panel("parapet", axis, a0, a1, roof, roof + 1.1, plane, inward, RECESS, SKIN,
                           tier=tier, face=face, bay=bay)
                self.ornament("setback_ornament", axis, (a0 + a1) / 2, (a1 - a0) * .5, roof + 1.1, .3,
                              plane, inward, RECESS, tier=tier, face=face, bay=bay)
                if paired and not portal:
                    mid = (a0 + a1) / 2
                    self.panel("mullion", axis, mid - .2, mid + .2, base, roof + 1.1, plane, inward, 0, RECESS,
                               tier=tier, face=face, bay=bay)
        (x0, x1), (z0, z1) = self.footprint(tier)
        inner = RECESS + SKIN
        if last_tier:
            self.member("shaft_cap", x0 + inner, x1 - inner, roof - ROOF, roof, z0 + inner, z1 - inner,
                        construction="cast concrete")
            return
        (u0, u1), (v0, v1) = self.footprint(tier + 1)       # the open terrace round the foot of the next tier
        for a0, a1, c0, c1 in ((x0 + inner, x1 - inner, z0 + inner, v0), (x0 + inner, x1 - inner, v1, z1 - inner),
                               (x0 + inner, u0, v0, v1), (u1, x1 - inner, v0, v1)):
            self.member("setback_terrace", a0, a1, roof - ROOF, roof, c0, c1, tier=tier, construction="cast concrete")

    def ornament(self, role, axis, centre, width, y, height, plane, inward, depth, piece=2.0, **params):
        """The building's one motif, set on a parapet or a crown tier: chevron, sunburst or ziggurat."""
        motif = self.line("ornament")
        c0, c1 = sorted((plane + inward * depth, plane + inward * (depth + .15)))

        def gablet(a0, a1, rise):
            """A pointed plate, cut by upright joints into pieces no wider than ``piece``."""
            mid, count = (a0 + a1) / 2, 2 * max(1, math.ceil((a1 - a0) / 2 / piece - 1e-9))
            for k in range(count):
                s0, s1 = a0 + (a1 - a0) * k / count, a0 + (a1 - a0) * (k + 1) / count
                tops = [y + rise * (1 - abs(a - mid) / (mid - a0)) for a in (s0, s1)]
                lifts = max(1, math.ceil(rise / 1.8 - 1e-9))        # level joints keep a tall plate in liftable pieces
                for j in range(lifts):
                    ya, yb = y + rise * j / lifts, y + rise * (j + 1) / lifts
                    points = set()
                    for a, top in zip((s0, s1), tops):
                        other = s1 if a == s0 else s0
                        for level in (ya, min(yb, top)):
                            if top > ya + 1e-6:
                                points.add((a, level))
                        if max(tops) > ya + 1e-6 >= top:            # the slope crosses this lift inside the strip
                            points.add((a + (other - a) * (ya - top) / (max(tops) - top), ya))
                        if max(tops) > yb > top > ya:
                            points.add((a + (other - a) * (yb - top) / (max(tops) - top), yb))
                    if len(points) >= 3:
                        self.mesh(role, hull([(a, v, c) if axis == "x" else (c, v, a) for a, v in points for c in (c0, c1)]),
                                  motif=motif, **params)
        if motif == "chevron":
            gablet(centre - width / 2, centre + width / 2, height)
        elif motif == "sunburst":
            for k, rise in enumerate((.55, 1.0, .55)):
                gablet(centre + (k - 1.5) * width / 3, centre + (k - .5) * width / 3, height * rise)
        else:
            for k in range(2):
                half = width / 2 * (1 - .45 * k)
                self.panel(role, axis, centre - half, centre + half, y + height * k / 2, y + height * (k + 1) / 2,
                           plane, inward, depth, .15, (piece, STONE), motif=motif, **params)

    # ------------------------------------------------------------ portal
    def portal(self):
        _, _, marks, plane, inward = self.faces(0)[0]
        head = PODIUM + self.portal_storeys * self.storey
        for bay in sorted(self.portal_bays):
            a0, a1 = marks[bay] + PIER / 2, marks[bay + 1] - PIER / 2
            clear = a1 - a0
            if self.line("portal") == "triple-bay":
                self.lights(a0, a1, PODIUM, head - 1.2, plane, inward, 3, bay)
                self.panel("portal_surround", "x", a0, a1, head - 1.2, head, plane, inward, RECESS, PIER - RECESS + SKIN,
                           bay=bay, member="lintel")
                continue
            # A stepped arch: corbels close the bay in three steps under a deep lintel.
            spring, step = PODIUM + 2.5 * self.storey, .4 * self.storey
            self.lights(a0, a1, PODIUM, head - .3 * self.storey, plane, inward, 2, bay, mullion_head=spring)
            self.panel("portal_surround", "x", a0, a1, head - .3 * self.storey, head, plane, inward, RECESS,
                       PIER - RECESS + SKIN, bay=bay, member="lintel")
            for q in range(3):
                reach = clear * (q + 1) / 9
                for b0, b1 in ((a0, a0 + reach), (a1 - reach, a1)):
                    self.panel("portal_surround", "x", b0, b1, spring + q * step, spring + (q + 1) * step, plane, inward,
                               RECESS, PIER - RECESS, bay=bay, member="corbel", step=q)

    def lights(self, a0, a1, y0, y1, plane, inward, columns, bay, mullion_head=None):
        """The portal's glass wall: panes in a bronze grid of mullions and transoms."""
        rows = max(1, math.ceil((y1 - y0) / 2.5 - 1e-9))
        for i in range(columns):
            for j in range(rows):
                self.panel("portal_glazing", "x", a0 + (a1 - a0) * i / columns, a0 + (a1 - a0) * (i + 1) / columns,
                           y0 + (y1 - y0) * j / rows, y0 + (y1 - y0) * (j + 1) / rows, plane, inward, PIER, SKIN,
                           bay=bay, light=(i, j))
        for i in range(1, columns):
            x = a0 + (a1 - a0) * i / columns
            self.panel("portal_frame", "x", x - .06, x + .06, y0, mullion_head or y1, plane, inward, PIER - .1, .1,
                       (9., 14.), bay=bay, member="mullion")
        for j in range(1, rows):
            y = y0 + (y1 - y0) * j / rows
            for i in range(columns):        # transoms run between the mullions, in front of the pane joints
                b0, b1 = a0 + (a1 - a0) * i / columns + (.06 if i else 0), a0 + (a1 - a0) * (i + 1) / columns - (.06 if i < columns - 1 else 0)
                self.panel("portal_frame", "x", b0, b1, y - .05, y + .05, plane, inward, PIER - .1, .1,
                           bay=bay, member="transom", light=(i, j))

    # ------------------------------------------------------------ crown
    def box_tier(self, role, hx, hz, cz, y0, y1, index, plate=.15, sheet=(1.45, 3.0), open_to=None, **params):
        """A hollow tier: an iron frame of posts and ring beams, clad in sheets or slabs, with a lid.

        ``sheet`` is the widest and tallest piece of cladding. ``open_to`` is
        the half-size of the tier above: the lid is laid only where it shows.
        """
        post = .2
        for sx in (-1, 1):
            for sz in (-1, 1):
                x, z = sx * (hx - plate - post / 2), cz + sz * (hz - plate - post / 2)
                self.cut("crown_frame", x - post / 2, x + post / 2, y0, y1 - plate - post, z - post / 2, z + post / 2,
                         (9., 12., 9.), crown_tier=index, member="post")
        for sz in (-1, 1):
            z = cz + sz * (hz - plate - post / 2)
            self.cut("crown_frame", -hx + plate, hx - plate, y1 - plate - post, y1 - plate, z - post / 2, z + post / 2,
                     (12., 9., 9.), crown_tier=index, member="ring beam")
        joists = max(1, math.ceil(2 * hx / 1.5 - 1e-9))
        for k in range(joists + 1):         # the lid lies on joists spanning between the ring beams
            x = min(max(-hx + 2 * hx * k / joists, -hx + plate + post / 2), hx - plate - post / 2)
            self.cut("crown_frame", x - post / 2, x + post / 2, y1 - plate - post, y1 - plate,
                     cz - hz + plate + post, cz + hz - plate - post, (9., 9., 12.), crown_tier=index, member="joist")
        wide, tall = sheet
        self.cut(role, -hx, hx, y0, y1, cz - hz, cz - hz + plate, (wide, tall, 9.), crown_tier=index, face="front", **params)
        self.cut(role, -hx, hx, y0, y1, cz + hz - plate, cz + hz, (wide, tall, 9.), crown_tier=index, face="back", **params)
        self.cut(role, -hx, -hx + plate, y0, y1, cz - hz + plate, cz + hz - plate, (9., tall, wide),
                 crown_tier=index, face="left", **params)
        self.cut(role, hx - plate, hx, y0, y1, cz - hz + plate, cz + hz - plate, (9., tall, wide),
                 crown_tier=index, face="right", **params)
        ix, iz = hx - plate, hz - plate
        if open_to is None:
            fields = [(-ix, ix, -iz, iz)]
        else:                               # a ring of lid round the foot of the tier above, lapped under it
            ox, oz = max(0., open_to[0] - plate - .3), max(0., open_to[1] - plate - .3)
            fields = [(-ix, ix, -iz, -oz), (-ix, ix, oz, iz), (-ix, -ox, -oz, oz), (ox, ix, -oz, oz)]
        for xa, xb, za, zb in fields:
            self.cut(role, xa, xb, y1 - plate, y1, cz + za, cz + zb, (wide, 9., tall),
                     crown_tier=index, face="lid", **params)

    def crown(self, roof):
        (x0, x1), (z0, z1) = self.footprint(len(self.plans) - 1)
        cz, hx, hz = (z0 + z1) / 2, (x1 - x0) / 2 - 1.0, (z1 - z0) / 2 - 1.0
        rise = self.h - roof
        spire = self.variant == "spire-crown"
        tiers, shrink, share = (4, .78, .42) if spire else (3, .72, .5)
        substance = "copper-sheet" if spire else "limestone"
        sheet = (1.45, 3.0) if spire else (2.4, 2.4)        # a copper sheet; a slab of stone cladding
        y = roof
        for q in range(tiers):
            height = rise * share / tiers
            last = q == tiers - 1
            self.box_tier("crown_tier", hx, hz, cz, y, y + height, q, sheet=sheet,
                          open_to=None if last else (hx * shrink, hz * shrink), construction="clad crown tier")
            for axis, half, plane, inward in (("x", hx, cz - hz, 1), ("x", hx, cz + hz, -1),
                                              ("z", hz, -hx, 1), ("z", hz, hx, -1)):
                self.ornament("crown_ornament", axis, 0 if axis == "x" else cz, half * 1.2, y + height, height * .55,
                              plane, inward, 0, piece=min(sheet[0], 1.2), crown_tier=q, face=(axis, inward))
            hx, hz, y = hx * shrink, hz * shrink, y + height
        for p in self.placements:
            if p.role in ("crown_tier", "crown_ornament"):
                p.substance = substance
                p.material = (112, 170, 150, 255) if spire else (222, 214, 196, 255)
        if spire:
            # The needle: four faces of sheet laid in courses on iron rafters, closing to a point.
            half = min(hx, hz) * .8 * math.cos(math.pi / 4)
            corners = [(-half, y, cz - half), (half, y, cz - half), (half, y, cz + half), (-half, y, cz + half)]
            for k in range(4):
                self.roof_plane("finial", [corners[k], corners[(k + 1) % 4], (0., self.h, cz)], thickness=.05,
                                course=1.4, piece=3.0, rafter="finial_rafter", spacing=.9, section=(.1, .14),
                                crown_tier=tiers, construction="needle", face=k)
            return
        # A glazed lantern on four posts, then the mast.
        top = y + rise * .26
        lx, lz, post = hx * .8, hz * .8, .3
        head = top - .3
        for sx in (-1, 1):
            for sz in (-1, 1):
                x, z = sx * (lx - post / 2), cz + sz * (lz - post / 2)
                self.cut("lantern_post", x - post / 2, x + post / 2, y, head, z - post / 2, z + post / 2,
                         (9., 12., 9.), crown_tier=tiers)
        for axis, a0, a1, centre in (("x", -lx + post, lx - post, cz - (lz - post / 2)),
                                     ("x", -lx + post, lx - post, cz + (lz - post / 2)),
                                     ("z", cz - lz + post, cz + lz - post, -(lx - post / 2)),
                                     ("z", cz - lz + post, cz + lz - post, lx - post / 2)):
            columns = max(1, math.ceil((a1 - a0) / 2.4 - 1e-9))
            rows = max(1, math.ceil((head - y) / 2.4 - 1e-9))
            for i in range(columns):
                for j in range(rows):
                    span = (a0 + (a1 - a0) * i / columns, a0 + (a1 - a0) * (i + 1) / columns)
                    lift = (y + (head - y) * j / rows, y + (head - y) * (j + 1) / rows)
                    box = (span[0], span[1], lift[0], lift[1], centre - .05, centre + .05)
                    if axis == "z":
                        box = (centre - .05, centre + .05, lift[0], lift[1], span[0], span[1])
                    self.member("lantern_glazing", *box, crown_tier=tiers, light=(i, j))
            for i in range(1, columns):         # glazing bars over the upright joints
                a = a0 + (a1 - a0) * i / columns
                box = ((a - .04, a + .04, y, head, centre - .12, centre + .12) if axis == "x" else
                       (centre - .12, centre + .12, y, head, a - .04, a + .04))
                self.cut("lantern_post", *box, limits=(9., 12., 9.), crown_tier=tiers, member="glazing bar")
            for j in range(1, rows):            # and transoms between them
                t = y + (head - y) * j / rows
                for i in range(columns):
                    b0 = a0 + (a1 - a0) * i / columns + (.04 if i else 0)
                    b1 = a0 + (a1 - a0) * (i + 1) / columns - (.04 if i < columns - 1 else 0)
                    box = ((b0, b1, t - .04, t + .04, centre - .12, centre + .12) if axis == "x" else
                           (centre - .12, centre + .12, t - .04, t + .04, b0, b1))
                    self.member("lantern_post", *box, crown_tier=tiers, member="transom", light=(i, j))
        # The lid: copper sheet on iron joists that span between two beams on the posts.
        for sz in (-1, 1):
            z = cz + sz * (lz - post / 2)
            self.cut("lantern_post", -lx, lx, head, head + .15, z - post / 2, z + post / 2, (12., 9., 9.),
                     crown_tier=tiers, member="lid beam")
        joists = max(1, math.ceil(2 * lx / 1.4 - 1e-9))
        for k in range(joists + 1):
            x = min(max(-lx + 2 * lx * k / joists, -lx + .1), lx - .1)
            self.cut("lantern_post", x - .1, x + .1, head, head + .15, cz - lz + post, cz + lz - post, (9., 9., 12.),
                     crown_tier=tiers, member="lid joist")
        before = len(self.placements)
        self.cut("crown_tier", -lx, lx, top - .15, top, cz - lz, cz + lz, (1.45, 9., 3.0), crown_tier=tiers,
                 face="lantern-lid", construction="clad crown tier")
        for p in self.placements[before:]:
            p.substance = "copper-sheet"
        self.member("finial", -.14, .14, top, self.h, cz - .14, cz + .14, crown_tier=tiers + 1, construction="mast")


Tower.module = sys.modules[__name__]


def build_document(request):
    return Tower(request).compose()


# ---------------------------------------------------------------- rules
def _box(p):
    return [(p.position[a] - p.dimensions[a] / 2, p.position[a] + p.dimensions[a] / 2) for a in range(3)]


def _tiers(placements, role="pier"):
    groups = defaultdict(list)
    for p in placements:
        if p.role == role and isinstance(p.parameters.get("tier"), int):
            groups[p.parameters["tier"]].append(p)
    return [groups[k] for k in sorted(groups)]


def rule_checks(document, form):
    placements = document.placements
    tiers = _tiers(placements)
    boxes = [extent(tier) for tier in tiers]
    known = len(tiers) >= 2
    lot = boxes[0] if known else None
    tower = boxes[-1] if known else None
    wall = float(lot[1][1]) if known else 0.

    # 1. Above the street wall: under the plane, or inside the tower.
    over = []
    if known:
        for p in placements:
            (x0, x1), (_, y1), (z0, z1) = _box(p)
            if y1 <= wall + TOL:
                continue
            if x0 >= tower[0][0] - TOL and x1 <= tower[1][0] + TOL and z0 >= tower[0][2] - TOL and z1 <= tower[1][2] + TOL:
                continue
            setback = min(x0 - lot[0][0], lot[1][0] - x1, z0 - lot[0][2], lot[1][2] - z1)
            if y1 > wall + SLOPE * setback + .05:
                over.append(p.id)
    yield ("sky_exposure", known and not over,
           "Everything above the street wall stays under the sky-exposure plane or inside the tower.",
           "A member above the street wall breaks through the sky-exposure plane outside the tower.", over)

    share = 1.
    if known:
        share = float((tower[1][0] - tower[0][0]) * (tower[1][2] - tower[0][2])
                      / ((lot[1][0] - lot[0][0]) * (lot[1][2] - lot[0][2])))
    yield ("quarter_lot_tower", known and share <= .25 + 1e-6, "The tower covers no more than a quarter of the lot.",
           "The tower is missing or covers more than a quarter of the lot.",
           [p.id for p in tiers[-1]] if known and share > .25 + 1e-6 else [])

    # 3. Each tier stands on the roof of the one below, inside its edge.
    terraces = {k: extent(group)[1][1] for k, group in enumerate(_tiers(placements, "setback_terrace"))}
    loose = []
    for k, ((lo, hi), (lo2, hi2)) in enumerate(zip(boxes, boxes[1:]), 1):
        inside = all(lo2[a] > lo[a] + .5 and hi2[a] < hi[a] - .5 for a in (0, 2))
        seated = k - 1 in terraces and abs(lo2[1] - terraces[k - 1]) < .05 and hi2[1] > hi[1] + 1.
        if not (inside and seated):
            loose += [p.id for p in tiers[k]]
    yield ("receding_tiers", known and not loose, "Each tier stands on the roof of the tier below and inside its edge.",
           "A tier overhangs the tier below, does not rise above it, or does not start at its roof.", loose)

    # 4. One pier stack per bay line per tier, unbroken base to crest, on a support, on the tier below's bay lines.
    broken = []
    supports = [p for p in placements if p.role in ("frame_column", "plaza_paving")]
    for k, tier in enumerate(tiers):
        lo, hi = boxes[k]
        below = None
        if k:
            lines = [{round(p.position[a], 3) for p in tiers[k - 1]} for a in (0, 2)]
            below = lines
        stacks = defaultdict(list)          # a pier is a stack of stones on one spot
        for p in tier:
            stacks[(round(p.position[0], 3), round(p.position[2], 3))].append(p)
        for spot, stones in stacks.items():
            stones.sort(key=lambda p: p.position[1])
            levels = [_box(p)[1] for p in stones]
            whole = (abs(levels[0][0] - lo[1]) < .02 and abs(levels[-1][1] - hi[1]) < .02
                     and all(abs(a[1] - b[0]) < .02 for a, b in zip(levels, levels[1:])))
            p = stones[0]
            seated = any(abs(_box(s)[1][1] - levels[0][0]) < .02
                         and abs(s.position[0] - p.position[0]) < s.dimensions[0] / 2 + TOL
                         and abs(s.position[2] - p.position[2]) < s.dimensions[2] / 2 + TOL for s in supports)
            aligned = below is None or (spot[0] in below[0] and spot[1] in below[1])
            if not (whole and seated and aligned):
                broken += [stone.id for stone in stones]
    yield ("unbroken_piers", known and not broken,
           "Every pier runs unbroken through its tier, stands on a support, and keeps the bay lines of the tier below.",
           "A pier is cut short, unsupported, or off the bay lines of the tier below.", broken)

    # 5. The crown narrows tier by tier to a finial at the very top.
    crown = defaultdict(list)
    for p in placements:
        if isinstance(p.parameters.get("crown_tier"), int):
            crown[p.parameters["crown_tier"]].append(p)
    spans = [extent(crown[k]) for k in sorted(crown)]
    widths = [float(hi[0] - lo[0]) for lo, hi in spans]
    feet = [float(lo[1]) for lo, _ in spans]
    finials = [p for p in placements if p.role == "finial"]
    summit = max((_box(p)[1][1] for p in placements), default=0.)
    tapers = (len(spans) >= 3 and all(b < a - .05 for a, b in zip(widths, widths[1:]))
              and all(b > a for a, b in zip(feet, feet[1:])) and bool(finials)
              and abs(max(_box(p)[1][1] for p in finials) - summit) < TOL
              and all(p.parameters.get("crown_tier") == max(crown) for p in finials)
              and all(float(lo[a]) >= tower[0][a] - TOL and float(hi[a]) <= tower[1][a] + TOL
                      for lo, hi in spans for a in (0, 2)) if known else False)
    yield ("tapering_crown", bool(tapers), "The crown narrows tier by tier to a finial at the very top.",
           "The crown widens as it rises, leaves the tower, or does not end in a finial at the top.",
           [p.id for p in finials] if not tapers else [])
