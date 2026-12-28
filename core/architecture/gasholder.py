"""Victorian column-guided gasholder silhouette, modeled as a heritage structure."""
from collections import Counter
from math import ceil, cos, hypot, sin, tau
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('gasholder', '1.0.0', 'Victorian Column-Guided Gasholder Architect')
PRODUCT = STYLE = 'victorian-column-gasholder'
VARIANTS = ('verdigris-and-buff-brick', 'oxide-and-red-brick')
LIFTS = ('low-bell', 'raised-bell')
KINDS = dict(plinth='foundation', column='column', girder='beam', tie='beam',
             curb='wall', plate='wall', cap='roof', rail='trim', shoe='trim')
DEFAULT_SUBSTANCE = 'wrought-iron'
SUBSTANCES = dict(plinth='fired-clay-brick', curb='fired-clay-brick', column='cast-iron')
FORMS = {PRODUCT: form(PRODUCT, 'A circular sheet-metal bell inside a ring of braced iron guide columns.',
                       (18., 12., 18.), VARIANTS, KINDS, lines={'lift': LIFTS},
                       size=dict(width=(12., 28.), height=(8., 16.), depth=(12., 28.)),
                       ratios={'depth/width': (.85, 1.18)})}
random_controls = controls_for(sys.modules[__name__])


def bay_count(width, depth):
    return 4*ceil(tau*(max(width, depth)/2-.49)/16)


class Gasholder(Poem):
    module = sys.modules[__name__]
    SIZE = (8., 28.)

    def compose(self):
        red = self.variant == VARIANTS[1]
        frame = (121, 57, 39, 255) if red else (47, 95, 82, 255)
        brick = (130, 73, 57, 255) if red else (165, 135, 98, 255)
        self.PALETTE = dict.fromkeys(KINDS, frame)
        self.PALETTE.update(plinth=brick, curb=brick, rail=(40, 44, 42, 255),
                            plate=(74, 77, 74, 255), cap=(99, 103, 97, 255))
        x, z = self.w/2-.49, self.d/2-.49
        radius = min(x, z)-.68
        bays = bay_count(self.w, self.d)
        tiers = ceil((self.h-.68)/4.4)
        levels = [.62+(self.h-.68)*j/tiers for j in range(tiers+1)]
        top = self.h*(.80 if self.line('lift') == LIFTS[1] else .47)
        rise = .52*self.vary('cap-rise', .18)

        def bar(role, a, b, gauge, **params):
            dx, dy, dz = (q-p for p, q in zip(a, b))
            run = hypot(dx, dz)
            length = hypot(run, dy)
            u = (-dz/run, 0, dx/run)
            v = (-dx*dy/(run*length), run/length, -dz*dy/(run*length))
            self.mesh(role, hull([tuple(p[i]+gauge/2*(s*u[i]+t*v[i]) for i in range(3))
                                  for p in (a, b) for s in (-1, 1) for t in (-1, 1)]), **params)

        for bay in range(bays):
            angle, next_angle = (tau*j/bays for j in (bay, bay+1))
            c, s = cos(angle), sin(angle)
            px, pz = x*c, z*s
            qx, qz = x*cos(next_angle), z*sin(next_angle)
            self.member('plinth', px-.49, px+.49, 0, .62, pz-.49, pz+.49, bay=bay)
            for tier, (lo, hi) in enumerate(zip(levels, levels[1:])):
                for bottom, upper, half in ((lo, lo+.15, .22), (lo+.15, hi-.15, .14),
                                            (hi-.15, hi+.06 if tier == tiers-1 else hi, .22)):
                    self.member('column', px-half, px+half, bottom, upper, pz-half, pz+half, bay=bay)
                bar('girder', (px, hi-.14, pz), (qx, hi-.14, qz), .23, bay=bay, tier=tier)
                # The paired tension rods sit on opposite sides of each girder web.
                run = hypot(qx-px, qz-pz)
                for rod, offset in enumerate((-.043, .043)):
                    ox, oz = -(qz-pz)*offset/run, (qx-px)*offset/run
                    ya, yb = (lo+.14, hi-.18) if rod == 0 else (hi-.18, lo+.14)
                    bar('tie', (px+ox, ya, pz+oz), (qx+ox, yb, qz+oz), .057,
                        bay=bay, tier=tier, rod=rod)
            inner = radius+.18
            # Guide rails project inward to follow the circular bell even on oval sites.
            ix, iz = inner*c, inner*s
            rail_levels = [.37, *levels[1:]]
            for tier, (lo, hi) in enumerate(zip(rail_levels, rail_levels[1:])):
                self.member('rail', ix-.048, ix+.048, lo, hi, iz-.048, iz+.048, bay=bay, tier=tier)
            for tier, y in enumerate(levels):
                bar('girder', (ix, y-.16, iz), (px, y-.16, pz), .17, guide_bracket=True,
                    bay=bay, tier=tier)
            bar('shoe', (radius*c, top-.19, radius*s), (ix, top-.19, iz), .15, bay=bay)

        panels = bays*ceil(tau*radius/(1.25*bays))

        def sector(role, i, count, profile, **params):
            self.mesh(role, hull([(r*cos(tau*j/count), y, r*sin(tau*j/count))
                                  for r, y in profile for j in (i, i+1)]), **params)

        rows = ceil((top-.50)/1.13)
        rings = ceil(radius/1.35)
        for i in range(panels):
            sector('curb', i, panels, [(r, y) for r in (radius-.20, radius+.14) for y in (0, .51)])
            for row in range(rows):
                lo, hi = (.50+(top-.50)*j/rows for j in (row, row+1))
                sector('plate', i, panels, [(r, y) for r in (radius-.055, radius) for y in (lo, hi)], course=row)
            for y in (.55, top-.04):
                sector('plate', i, panels, [(r, a) for r in (radius-.01, radius+.06)
                                            for a in (y-.036, y+.036)], rim=True)
            for ring in range(rings):
                a, b = 1-ring/rings, 1-(ring+1)/rings
                sector('cap', i, panels, [(radius*f, top+rise*(1-f*f)+dy)
                                          for f in (a, b) for dy in (-.065, 0)], ring=ring)
        return self.document(dict(guide_bays=bays, frame_tiers=tiers, bell_eave=top, bell_panels=panels))


def build_document(request):
    return Gasholder(request).compose()


def rule_checks(document, _form):
    model = Gasholder(document.request)
    bays = bay_count(model.w, model.d)
    tiers = ceil((model.h-.68)/4.4)
    ties = [p for p in document.placements if p.role == 'tie']
    actual = Counter(tuple(p.parameters.get(k) for k in ('bay', 'tier', 'rod')) for p in ties)
    expected = Counter((bay, tier, rod) for bay in range(bays) for tier in range(tiers) for rod in (0, 1))
    yield ('complete_guide_frame', actual == expected, 'Every frame bay has paired cross ties.',
           'A frame bay has missing or duplicate ties.', [])
    guides = {role: Counter(p.parameters.get('bay') for p in document.placements if p.role == role)
              for role in ('rail', 'shoe')}
    ok = (guides['shoe'] == Counter(range(bays)) and
          guides['rail'] == Counter({bay: tiers for bay in range(bays)}))
    yield ('paired_guides', ok, 'Each column has a guide rail and a bell shoe.',
           'Guide rails and bell shoes are not paired at every column.', [])
