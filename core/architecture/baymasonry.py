"""Cut and lay the stones of a solved bay elevation. Nothing is boolean-cut.

An arch and both its neighbours use the very same sampled extrados. Even
where the horseshoe turns back in, the spandrel fits the ring exactly.
"""
from __future__ import annotations

import math

from core.architectural_geometry import extrude_profile, mesh_parameters
from .baywork import ORDERS, layout
from .masonry import course_profile_tiles, course_target, iter_ashlar, stretcher_target


def _ring(bay, spring, radii, detail):
    """Concentric profiles with common radial cuts except at bed and apex.

    Return each right-hand arc as a list of stone edges, running from the
    bed to the centre of the key. Half a stone is reserved at the crown.
    """
    head = bay.head
    angles = [head.angles(r) for r in radii]
    start, stop = max(a for a, b in angles), min(b for a, b in angles)
    target = {"concept": .41, "standard": .30, "presentation": .22}[detail]
    count = max(3, math.ceil(head.outer * (stop - start) / target))
    cuts = [start + (stop - start) * i / (count + .5) for i in range(1, count + 1)]
    profiles = []
    for r, (a, b) in zip(radii, angles):
        def point(t):
            return (bay.centre + head.cx + r * math.cos(t), spring + head.cy + r * math.sin(t))
        edges = [a, *cuts, b]
        profiles.append([[point(lo), point((lo + hi) / 2), point(hi)] for lo, hi in zip(edges, edges[1:])])
    return profiles


def _shaft(x, y0, y1, width, depth, taper, lobes, sides):
    """A tapered drum, with a continuous quatrefoil section for a clustered pier."""
    profile = []
    for i in range(sides):
        angle = i * math.tau / sides
        r = .5 * (1 - lobes * math.sin(2 * angle)**2)
        profile.append((width * r * math.cos(angle), depth * r * math.sin(angle)))
    mesh = extrude_profile(profile, y1 - y0)
    mesh.vertices[mesh.vertices[:, 2] > 0, :2] *= taper
    # XY section -> XZ; the extrusion axis becomes Y.
    mesh.vertices = mesh.vertices[:, [0, 2, 1]] * [1., 1., -1.]
    mesh.apply_translation((x, (y0 + y1) / 2, 0.))
    return mesh


class Mason:
    def __init__(self, ctx, plan):
        self.ctx, self.plan = ctx, plan
        self.order = ORDERS[plan.variant]
        self.root = f"{ctx.product}.000"
        self.w, self.h, self.d = (ctx.params[k] for k in ("width", "height", "depth"))
        self.field = .54 * self.d
        self.detail = ctx.detail
        self.course = course_target(ctx.detail)
        self.module = stretcher_target(ctx.detail)

    def put(self, group, label, kind, tone, *, box=None, mesh=None, unit="profile_course", course=0,
            index=0, **extra):
        host = f"{self.root}.{group}"
        if mesh is not None:
            pos, dims, data = mesh_parameters(mesh)
        else:
            pos, dims = box
            data = {}
        self.ctx.add(f"{host}.{label}.{course:03d}.{index:03d}", kind, "MESH" if mesh is not None else "CUBE",
                     pos, dims, tone, f"bay.{label}", parent_id=host, parameters={
                         **data, "construction": "ashlar stack", "unit": unit, "course": course,
                         "stone_index": index, "host_id": host, "tradition": f"baywork-{self.plan.variant}", **extra})

    def lift(self, group, label, kind, tone, x, y0, y1, width, depth, *, z=0., **kw):
        self.put(group, label, kind, tone, box=((x, (y0 + y1) / 2, z), (width, y1 - y0, depth)), **kw)

    def run(self, group, label, kind, tone, x, y0, y1, width, depth):
        for stone in iter_ashlar(length=width, height=y1 - y0, thickness=depth, base_y=y0,
                                 along_offset=x, axis="x", detail=self.detail):
            self.put(group, label, kind, tone, box=(stone.position, stone.dimensions), unit="ashlar",
                     course=stone.course, index=stone.index, axis="x")

    def support(self, i, x, dado):
        plan, d = self.plan, self.d
        p, s = plan.pier, plan.spring
        style = self.order.support
        group = f"pier.{i:03d}"
        foot = max(dado, .20)
        self.lift(group, "plinth", "foundation", "trim", x, 0, .20, p, d)
        if dado:
            n = math.ceil((foot - .32) / self.course)
            for k in range(n):
                self.lift(group, "pedestal", "pier", "field", x, .20 + (foot - .32) * k / n,
                          .20 + (foot - .32) * (k + 1) / n, p, .78 * d, course=k)
            self.lift(group, "table", "pier", "trim", x, foot - .12, foot, p, .91 * d)
        cap = min(.57, .21 * (s - foot))
        bottom, top = foot + .12, s - cap
        self.lift(group, "base", "pier", "trim", x, foot, bottom, .88 * p, .86 * d)
        banded = style == "banded"
        n = math.ceil((top - bottom) / (self.course * (.49 if banded else 1.)))
        sides = {"concept": 16, "standard": 24, "presentation": 32}[self.detail]
        # Each course meets its neighbours at an identical section.
        shaft_width = {"bell": .74, "turned": .50, "cluster": .84, "cushion": .75, "banded": .88}[style]
        for k in range(n):
            a, b = k / n, (k + 1) / n
            lo, hi = bottom + a * (top - bottom), bottom + b * (top - bottom)
            if banded or style == "cushion":
                band = banded and k % 5 == 0
                self.lift(group, "shaft", "pier", "accent" if band else "field", x, lo, hi,
                          p * (.96 if band else shaft_width), d * (.90 if band else .74), course=k)
            else:
                taper = .16 if style == "bell" else .06
                start, end = 1 - a * taper, 1 - b * taper
                mesh = _shaft(x, lo, hi, p * shaft_width * start, d * shaft_width * start,
                              end / start, .38 if style == "cluster" else 0., sides)
                self.put(group, "shaft", "column", "trim" if style == "turned" else "field",
                         mesh=mesh, unit="drum", course=k)
        self.lift(group, "neck", "pier", "accent" if style in ("bell", "banded") else "trim", x,
                  top, top + cap * .17, .81 * p, .75 * d)
        if banded:
            self.lift(group, "capital", "pier", "field", x, top + cap * .17, top + cap * .70,
                      .94 * p, .84 * d)
        else:
            sections = {"bell": (.62, .68, .79, 1.), "turned": (.59, .87, .90),
                        "cluster": (.78, .88, .98), "cushion": (.78, .96)}[style]
            for k, (r, t) in enumerate(zip(sections, sections[1:])):
                delta = cap * .53 / (len(sections) - 1)
                lo = top + cap * .17 + k * delta
                mesh = _shaft(x, lo, lo + delta, r * p, r * .90 * d, t / r, 0.,
                              8 if style == "cushion" else sides)
                self.put(group, "capital", "pier", "trim", mesh=mesh, course=k)
        self.lift(group, "impost", "pier", "trim", x, top + cap * .70, s, p, .96 * d)

    def opening(self, i, bay):
        """Return left and right outer profiles, both ordered bottom to top."""
        group = f"span.{i:03d}"
        x, w, s = bay.centre, bay.width, self.plan.spring
        if bay.sill:
            self.run(group, "dado", "wall", "field", x, 0., bay.sill - .12, w, self.field)
            self.run(group, "sill", "wall", "trim", x, bay.sill - .12, bay.sill, w, .84 * self.d)
        elif self.ctx.player is not None:
            self.ctx.ports.append({"id": f"{self.root}.{group}", "kind": "arch" if bay.head else "door",
                                   "source": "declared", "host": self.root, "position": [round(x, 6), 0., 0.],
                                   "wall_axis": "x", "normal_axis": "z", "width": round(w, 6), "height": round(s, 6)})
        if not bay.head:
            reach = w / 2 + self.plan.bearing
            self.lift(group, "lintel", "entablature", "field", x, s, s + .4, 2 * reach, .8 * self.d, unit="lintel")
            return [[(x + sign * reach, s), (x + sign * reach, s + .4), (x, s + .4)] for sign in (-1, 1)]

        def reflect(points):
            return [(2 * x - px, y) for px, y in points]

        radii = [bay.head.inner, bay.head.outer]
        if self.order.rings == 2:
            radii.insert(1, radii[0] + .64 * (radii[1] - radii[0]))
        profiles = _ring(bay, s, radii, self.detail)
        for j, (inside, outside) in enumerate(zip(profiles, profiles[1:])):
            n = len(inside) - 1
            depth = self.d * (.89 if j else .74)
            for k, (inner, outer) in enumerate(zip(inside, outside)):
                if k < n:
                    wedge = inner + outer[::-1]
                    blocks = [(k, reflect(wedge)), (2 * n - k, wedge)]
                else:
                    # One key over the centre, including the arris of a pointed head.
                    key = reflect(inner) + inner[-2::-1] + outer + reflect(outer)[-2::-1]
                    blocks = [(n, key)]
                tone = "trim"
                if self.order.head == "horseshoe" and (n - k) % 2:
                    tone = "accent"
                elif self.order.head == "segmental" and k != n:
                    tone = "accent" if j else "field"
                elif self.order.head == "round" and not j and k % 2:
                    tone = "field"
                for index, points in blocks:
                    key = k == n
                    self.put(group, "keystone" if key else "voussoir", "arch", tone,
                             mesh=extrude_profile(points, depth + (.055 * self.d if key else 0.)),
                             unit="voussoir", course=j, index=index)
        edge = [v for segment in profiles[-1] for v in segment[:-1]] + [profiles[-1][-1][-1]]
        return reflect(edge), edge

    def spandrels(self, edges):
        s, top = self.plan.spring, self.plan.cornice
        # One continuous haunch over each support; never a seam down the pier.
        for i, x in enumerate(self.plan.axes):
            group = f"haunch.{i:03d}"
            left = edges[i - 1][1] if i else [(-self.w / 2, s)]
            right = edges[i][0] if i < len(edges) else [(self.w / 2, s)]
            outline = left + [(left[-1][0], top), (right[-1][0], top)] + right[::-1]
            for mesh, course, index in course_profile_tiles(outline, self.field, self.detail):
                self.put(group, "spandrel", "wall", "field", mesh=mesh, course=course, index=index)
            if self.order.cornice == "alfiz":
                n = math.ceil((top - s) / self.course)
                for k in range(n):
                    for sign in (-1, 1):
                        self.lift(group, "alfiz", "pilaster", "trim", x, s + (top - s) * k / n,
                                  s + (top - s) * (k + 1) / n, self.plan.pier * .13,
                                  .12 * self.d, z=sign * .33 * self.d, course=k, index=int(sign > 0))

    def crown(self):
        d, w, h = self.d, self.w, self.h
        y = self.plan.cornice
        style = self.order.cornice
        height = (h - y) * (.55 if style == "gables" else 1.)
        base, cap = y + height * .21, y + height * .79
        self.run("bed", "bed", "cornice", "trim", 0., y, base, w, .84 * d)
        if style == "cavetto":
            # A concave swept moulding, jointed across the frontage.
            n = math.ceil(w / self.module)
            lip = [(d * (.31 + .17 * (k / 6)**2), base + (cap - base) * k / 6) for k in range(7)]
            for i in range(n):
                mesh = extrude_profile(lip + [(-z, v) for z, v in reversed(lip)], w / n)
                mesh.vertices = mesh.vertices[:, [2, 1, 0]] * [1., 1., -1.]
                mesh.apply_translation(((i + .5) * w / n - w / 2, 0., 0.))
                self.put("crown", "cavetto", "cornice", "field", mesh=mesh, index=i)
        else:
            self.run("frieze", "frieze", "cornice", "accent" if style == "dentils" else "field",
                     0., base, cap, w, self.field)
            if style != "gables":
                pitch = {"alfiz": .28, "corbels": .58, "dentils": .35}[style]
                n = round(w / pitch)
                for k in range(n):
                    for sign in (-1, 1):
                        self.lift("crown", "corbel" if style == "corbels" else "dentil", "bracket",
                                  "accent" if style == "alfiz" and k % 2 else "trim", (k + .5) * w / n - w / 2,
                                  base, cap, .52 * w / n, d * .14, z=sign * .34 * d, index=2 * k + int(sign > 0))
        self.run("coping", "coping", "cornice", "trim", 0., cap, y + height, w, d)
        if style == "gables":
            for i, x in enumerate(self.plan.axes):
                half = self.plan.pier * .46
                mesh = extrude_profile([(x - half, y + height), (x, h), (x + half, y + height)], d * .79)
                self.put("crown", "gable", "cornice", "field", mesh=mesh, index=i)

    def build(self):
        dado = max(b.sill for b in self.plan.bays)
        for i, x in enumerate(self.plan.axes):
            self.support(i, x, dado)
        self.spandrels([self.opening(i, b) for i, b in enumerate(self.plan.bays)])
        self.crown()


def compose(ctx, automatic):
    plan = layout(ctx.params, ctx.seed, automatic, ctx.clear)
    ctx.params["bays"] = len(plan.bays)
    ctx.baywork = plan.describe()
    ctx.palette, ctx.substances = {}, {}
    for label, (substance, colour) in zip(("field", "trim", "accent"), ORDERS[plan.variant].materials):
        ctx.palette[label] = (*bytes.fromhex(colour), 255)
        ctx.substances[label] = substance
    Mason(ctx, plan).build()
