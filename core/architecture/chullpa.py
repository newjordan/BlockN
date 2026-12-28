"""An Altiplano chullpa with a raised east portal and bonded stone corners."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('chullpa', '1.0.0', 'Altiplano Chullpa Architect')
PRODUCT = STYLE = 'altiplano-stone-chullpa'
SIZE = dict(width=(3., 4.8), height=(3.6, 6.4), depth=(3., 4.8))
PROFILES = ('flush-cap', 'projecting-cornice')
VARIANTS = ('warm-rhyolite', 'grey-andesite')
KINDS = dict(plinth='foundation', wall='wall', lintel='beam', corbel='roof', cornice='roof', cap='roof')
DEFAULT_SUBSTANCE = 'granite'  # Library proxy for dressed volcanic stone.
FORMS = {PRODUCT: form(PRODUCT, 'Coursed Altiplano tower with an open raised east portal.',
                      (3.8, 4.9, 4.), VARIANTS, KINDS.keys()-{'cornice', 'corbel'}, size=SIZE,
                      lines={'crown': PROFILES})}
SILL, HEAD, HALF = .48, 1.36, .31


class Chullpa(Composer):
    module = sys.modules[__name__]
    SIZE = 3., 6.4

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        profile = verse(self.request)['crown']
        projecting = profile == PROFILES[1]
        batter = .15*self.vary('wall-batter', .35)
        x, z = w/2-.18-batter, d/2-.18-batter
        rim = .14 if projecting else 0
        inset = max(0, min(x, z)+rim-1.58)
        steps = ceil(inset/.12)
        crown_base = h - (.48 if projecting else .21) - .15*steps
        pitch = .76*self.vary('joint-pitch', .15)
        base = (157, 126, 102) if self.variant == VARIANTS[0] else (122, 132, 134)
        self.PALETTE = {}

        def stone(role, x0, x1, z0, z1, y0, y1, row, face):
            tone = self.pick(f'{role}-{self.counts[role]}', (0, -10, 9, -16, 5))
            self.PALETTE[role] = tuple(c+tone for c in base)+(255,)
            self.add(role, ((x0+x1)/2, (y0+y1)/2, (z0+z1)/2),
                     (x1-x0, y1-y0, z1-z0), course=row, face=face,
                     construction='dressed stone running bond')

        def run(role, axis, lo, hi, a, b, y0, y1, row, face):
            for l, r in _bond(lo, hi, ceil((hi-lo)/pitch), bool(row%2)):
                footprint = (l,r,a,b) if axis == 'x' else (a,b,l,r)
                stone(role, *footprint, y0, y1, row, face)

        def ring(role, x, z, t, y0, y1, row, portal=False):
            # Alternate the through-stones at the corners; side runs only abut.
            dx, dz = (t, 0) if row%2 else (0, t)
            for side, a, b in (('south',-z,-z+t), ('north',z-t,z)):
                run(role,'x',-x+dx,x-dx,a,b,y0,y1,row,side)
            run(role,'z',-z+dz,z-dz,-x,-x+t,y0,y1,row,'west')
            east = [(-z+dz,z-dz)]
            if portal:
                # Reserve the entire opening; the first course above it has a single lintel.
                jamb = HALF if y0 < HEAD else HALF+.15
                east = [(-z+dz,-jamb),(jamb,z-dz)]
                if y0 >= HEAD:
                    stone('lintel',x-t,x,-jamb,jamb,y0,y1,row,'east')
            for l,r in east:
                run(role,'z',l,r,x-t,x,y0,y1,row,'east')

        def deck(role, x, z, lo, hi):
            for row,(a,b) in enumerate(_bond(-z,z,ceil(2*z/.54),False)):
                run(role,'x',-x,x,a,b,lo,hi,row,'deck')

        deck('plinth',w/2,d/2,0,.24)
        deck('plinth',w/2-.10,d/2-.10,.24,SILL)
        row = 0
        for lo,hi in ((SILL,HEAD),(HEAD,HEAD+.27),(HEAD+.27,crown_base)):
            n = ceil((hi-lo)/.29)
            for i in range(n):
                y = lo+(hi-lo)*i/n
                setback = .18+batter*(y-SILL)/(crown_base-SILL)
                ring('wall',w/2-setback,d/2-setback,.46,y,lo+(hi-lo)*(i+1)/n,row,
                     portal=lo <= HEAD)
                row += 1
        for i in range(steps):
            step = inset*(i+1)/steps
            ring('corbel', x-step, z-step, .49, crown_base+.15*i,
                 crown_base+.15*(i+1), row+i)
        x, z = x-inset, z-inset
        if projecting:
            ring('cornice', x+.12, z+.12, .52, h-.48, h-.20, row+steps)
            x, z = x+rim, z+rim
        # Use the shorter span, with stepped bearing on wider plans.
        axis = 'x' if x <= z else 'z'
        span, across = sorted((x, z))
        for i, (a, b) in enumerate(_bond(-across, across, ceil(2*across/.54), False)):
            footprint = (-span, span, a, b) if axis == 'x' else (a, b, -span, span)
            stone('cap', *footprint, h-(.20 if projecting else .21), h, i, 'spanning slab')
        return self.document(dict(crown=profile, entrance='east (+X)', chamber='hollow'))


def build_document(request):
    return Chullpa(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    blocked = [p.id for p in document.placements
               if p.position[0]+p.dimensions[0]/2 > 0
               and abs(p.position[2])-p.dimensions[2]/2 < HALF-1e-7
               and p.position[1]+p.dimensions[1]/2 > SILL+1e-7
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    yield ('east_portal_clear', not blocked, 'East portal opens into the chamber.',
           'East portal is blocked.', blocked)
    lintels = [p for p in document.placements if p.role == 'lintel']
    yield ('portal_lintel', len(lintels) == 1 and lintels[0].dimensions[2] >= 2*(HALF+.14),
           'A single lintel bears beyond both jambs.', 'Incorrect portal lintel.', [])
    projecting = verse(document.request)['crown'] == PROFILES[1]
    yield ('crown_profile', any(p.role == 'cornice' for p in document.placements) == projecting,
           'The crown matches the selected profile.', 'Incorrect crown profile.', [])
