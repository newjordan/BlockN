"""Lombard Romanesque campanile with progressively opened bell stages."""
import math
import sys
from collections import Counter

import trimesh

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('campanile', '1.0.0', 'Lombard Romanesque Campanile Architect')
PRODUCT = STYLE = 'lombard-romanesque-campanile'
SIZE = {'width': (5, 8), 'height': (14, 30), 'depth': (5, 8)}
VARIANTS = ('red-brick-and-terracotta', 'limestone-and-slate')
KINDS = dict(wall='wall', arch='wall', belt='trim', tile='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(belt='limestone', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Lombard bell tower with single, paired and triple round-headed lights.',
                      (6, 20, 6), VARIANTS, KINDS, lines={}, size=SIZE)}
ARCH_STONES = 7


class Campanile(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 30)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        roof_rise = min(self.w, self.d) * .32 * self.vary('hip-rise', .15)
        eave = self.h - roof_rise
        stage = min(3.65, eave * .23) * self.vary('bell-stage-height', .05)
        return eave, stage

    def openings(self, span):
        eave, stage = self.layout()
        yield -span, span, 0, eave - 3 * stage, [(0, .58, 0, 2.05)]
        for count in (1, 2, 3):
            low = eave - (4-count) * stage
            half = min(.74, span / count - .30, stage * .42 - .38)
            lights = [(-span + (2*j+1)*span/count, half, low+.46, low+stage*.58)
                      for j in range(count)]
            yield -span, span, low, low+stage, lights

    def substance(self, role, kind):
        if self.variant == VARIANTS[1]:
            return 'slate' if role == 'tile' else 'limestone'
        return super().substance(role, kind)

    def compose(self):
        eave, _ = self.layout()
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict(wall=(181,172,151,255) if pale else (161,87,62,255),
                            arch=(199,186,160,255) if pale else (186,106,72,255),
                            belt=(208,196,169,255),
                            tile=(70,79,87,255) if pale else (153,70,46,255))
        x, z = self.w/2, self.d/2
        wall = .40

        def box(role, a, b, lo, hi, cross, thick, axis):
            c, d = cross-thick/2, cross+thick/2
            self.member(role, *((a,b,lo,hi,c,d) if axis == 'x' else (c,d,lo,hi,a,b)))

        for axis, span, reach in [('x', x-.16, z-.16), ('z', z-.16-wall, x-.16)]:
            for side in (-1, 1):
                cross = side*(reach-wall/2)

                def courses(a, b, lo, hi):
                    if min(b-a, hi-lo) < 1e-8:
                        return
                    rows = math.ceil((hi-lo)/.35)
                    for j in range(rows):
                        for l,r in _bond(a,b,math.ceil((b-a)/.72),j%2):
                            box('wall',l,r,lo+(hi-lo)*j/rows,lo+(hi-lo)*(j+1)/rows,cross,wall,axis)

                for level, (a,b,lo,hi,lights) in enumerate(self.openings(span)):
                    if level == 0 and (axis,side) != ('x',-1):
                        lights = []
                    cursor = a
                    for bay,(mid,half,sill,spring) in enumerate(lights):
                        outer = half+.17
                        l,r = mid-outer, mid+outer
                        courses(cursor,l,lo,hi-.15)
                        courses(l,r,lo,sill)
                        courses(l,mid-half,sill,spring)
                        courses(mid+half,r,sill,spring)
                        for j in range(ARCH_STONES):
                            angles = [math.pi*(j+k/2)/ARCH_STONES for k in range(3)]
                            rim = [(outer*math.cos(t), spring+outer*math.sin(t)) for t in angles]
                            inner = [(half*math.cos(t), spring+half*math.sin(t)) for t in reversed(angles)]
                            self.mesh('arch', oriented_profile(rim+inner,wall,axis,mid,cross),
                                      axis=axis, side=side, level=level, bay=bay, stone=j)
                            for (u,y),(v,h) in zip(rim,rim[1:]):
                                # Course from the arch extrados to the continuous stringcourse.
                                rows = math.ceil((hi-.15-min(y,h))/.35)
                                for k in range(rows):
                                    p,q = k/rows,(k+1)/rows
                                    top = hi-.15
                                    profile = [(v,h+(top-h)*p),(u,y+(top-y)*p),
                                               (u,y+(top-y)*q),(v,h+(top-h)*q)]
                                    self.mesh('wall', oriented_profile(profile,wall,axis,mid,cross))
                        cursor = r
                    courses(cursor,b,lo,hi-.15)
                    end = x if axis == 'x' else z-.62
                    for l,r in _bond(-end,end,math.ceil(2*end/.72),False):
                        box('belt',l,r,hi-.15,hi,side*(reach-.15),.62,axis)

        # Four tiled hip planes, with broken joints on successive courses.
        for axis, span, reach in [('x',x,z), ('z',z,x)]:
            for side in (-1,1):
                def point(t, u, drop):
                    along, normal = span*(1-t)*u, side*reach*(1-t)
                    y = eave+(self.h-eave)*t-drop
                    return (along,y,normal) if axis == 'x' else (normal,y,along)

                rows = math.ceil(math.hypot(reach,self.h-eave)/.44)
                for j in range(rows):
                    a,b = j/rows,(j+1)/rows
                    for l,r in _bond(-1,1,1 if j == rows-1 else math.ceil(2*span*(1-a)/.48),j%2):
                        corners = [(a,l),(a,r),(b,l),(b,r)]
                        self.mesh('tile', trimesh.convex.convex_hull([
                            point(t,u,drop) for t,u in corners for drop in (0,.08)]))
        return self.document({'bell_stages': 3, 'eave_height': eave})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'slate', *SUBSTANCES.values()}


def build_document(request):
    return Campanile(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    tower = Campanile(document.request)
    arches = [p for p in document.placements if p.role == 'arch']
    expected = Counter()
    probes = []
    for axis, span, reach in [('x',tower.w/2-.16,tower.d/2-.16),
                              ('z',tower.d/2-.56,tower.w/2-.16)]:
        for side in (-1,1):
            for level, (_, _, _, _, lights) in enumerate(tower.openings(span)):
                if level == 0 and (axis,side) != ('x',-1):
                    continue
                for bay, (mid, half, sill, spring) in enumerate(lights):
                    expected.update((axis,side,level,bay,j) for j in range(ARCH_STONES))
                    y = (sill+spring)/2
                    cross = side*(reach-.20)
                    center = (mid,y,cross) if axis == 'x' else (cross,y,mid)
                    radii = (half-.02,y-sill-.02,.20) if axis == 'x' else (.20,y-sill-.02,half-.02)
                    probes.append((center,radii))
    actual = Counter(tuple(p.parameters.get(k) for k in ('axis','side','level','bay','stone')) for p in arches)
    yield ('campanile_arches', actual == expected, 'Every light has its complete stone arch.',
           'A light has missing or duplicate arch stones.', [p.id for p in arches])
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < r+w/2-1e-6 for v,c,r,w in zip(p.position,center,radii,p.dimensions))
        for center,radii in probes)]
    yield ('campanile_openings', not blocked, 'Door and bell lights are open below their springlines.',
           'A member obstructs the doorway or a bell light.', blocked)
