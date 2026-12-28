"""Costa Nova palheiro: striped board cladding over a raised coastal frame."""
from math import ceil
import sys

from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('palheiro', '1.0.0', 'Costa Nova Palheiro Architect')
PRODUCT = STYLE = 'costa-nova-striped-palheiro'
SIZE = dict(width=(5, 9), height=(4.8, 7), depth=(6, 14))
VARIANTS = ('carmine-and-lime', 'atlantic-blue-and-lime')
PROFILES = ('vertical-stripes', 'horizontal-stripes')
KINDS = dict(foot='foundation', pile='column', bearer='beam', floor='floor', stud='column',
             board='wall', sash='window', step='stair', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(foot='granite', tile='clay-roof-tile', sash='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Raised Costa Nova timber house with painted board stripes.',
                       (6, 5.7, 9), VARIANTS, KINDS, size=SIZE, lines={'stripes': PROFILES})}
DECK = .62
DOOR = 1.04


class Palheiro(Poem):
    module = sys.modules[__name__]
    SIZE = (4.8, 14)

    def compose(self):
        accent = (160, 42, 40, 255) if self.variant == VARIANTS[0] else (34, 88, 145, 255)
        self.PALETTE = dict.fromkeys(KINDS, (112, 81, 59, 255)) | dict(
            foot=(122, 119, 116, 255), tile=(145, 74, 51, 255), sash=(116, 158, 171, 190))
        x, z = self.w/2, self.d/2
        a, b = x-.30, z-.48
        eave = self.h-min(.59*x, self.h-3.58)*self.vary('roof-rise', .045)
        pitch = (self.h-eave)/x
        bays = ceil(2*b/(2.35*self.vary('bay-target', .09)))
        stations = [-b+2*b*j/bays for j in range(bays+1)]
        for zz in stations:
            for xx in (-a+.18, 0, a-.18):
                self.member('foot', xx-.16, xx+.16, 0, .14, zz-.16, zz+.16)
                self.member('pile', xx-.09, xx+.09, .14, .50, zz-.09, zz+.09)
            self.member('bearer', -a, a, .45, .56, zz-.085, zz+.085)
        n = ceil(2*a/.23)
        for i in range(n):
            self.member('floor', -a+2*a*i/n, -a+2*a*(i+1)/n, .55, DECK, -b-.08, b+.08)
        for i in range(4):
            self.member('step', -.68, .68, 0, DECK*(i+1)/4, z-(.56 if i == 3 else .10*(i+1)), z-.10*i)

        def clad(axis, fixed, left, right, openings, gable=False):
            vertical = self.line('stripes') == PROFILES[0]
            cuts = {left, right, *(u for o in openings for u in o[:2])}
            if gable:
                cuts.add(0.)
            n = ceil((right-left)/.17)
            if vertical:
                cuts.update(left+.17*j for j in range(1, n))
            else:
                cuts.update(left+2*j for j in range(1, ceil((right-left)/2)))
            rows = {DECK, eave, *(v for o in openings for v in o[2:])}
            if not vertical:
                rows.update(DECK+.18*j for j in range(1, ceil((eave-DECK)/.18)))
            cuts, rows = sorted(cuts), sorted(rows)

            def board(u, v, low, high, high_right, stripe):
                self.PALETTE['board'] = accent if stripe % 2 else (233, 224, 199, 255)
                if v-u < 1e-8 or max(high, high_right)-low < 1e-8:
                    return
                polygon = [(u, low), (v, low)]
                if high_right-low > 1e-8:
                    polygon.append((v, high_right))
                if high-low > 1e-8:
                    polygon.append((u, high))
                self.mesh('board', oriented_profile(polygon, .045, axis, 0, fixed), stripe=stripe)

            for u, v in zip(cuts, cuts[1:]):
                mid = (u+v)/2
                band = int((mid-left)/.34)
                for low, high in zip(rows, rows[1:]):
                    y = (low+high)/2
                    if not any(l < mid < r and sill < y < head for l, r, sill, head in openings):
                        board(u, v, low, high, high, band if vertical else int((y-DECK)/.18))
                if gable:
                    top = lambda xx: self.h-pitch*abs(xx)-.075
                    if max(top(u), top(v)) > eave:
                        if vertical:
                            cap = (self.h-.075-eave)/pitch
                            l, r = max(u, -cap), min(v, cap)
                            board(l, r, eave, top(l), top(r), band)
                        else:
                            # Courses terminate at the sloping rake instead of stepping it.
                            for row in range(int((eave-DECK)/.18), ceil((max(top(u), top(v))-DECK)/.18)):
                                lo, hi = max(eave, DECK+.18*row), DECK+.18*(row+1)
                                if hi-lo < 1e-8 or max(top(u), top(v)) <= lo+1e-8:
                                    continue
                                cap = (self.h-.075-lo)/pitch
                                l, r = max(u, -cap), min(v, cap)
                                knee = (self.h-.075-hi)/pitch
                                splits = sorted({l, r, *(k for k in (-knee, knee) if l < k < r and knee > 0)})
                                for p, q in zip(splits, splits[1:]):
                                    board(p, q, lo, min(hi, top(p)), min(hi, top(q)), row)

        for sign in (-1, 1):
            openings = []
            for start, end in zip(stations, stations[1:]):
                mid = (start+end)/2
                l, r = mid-.36, mid+.36
                openings.append((l, r, 1.56, 2.42))
                xx = sign*a
                self.member('sash', xx-.014, xx+.014, 1.56, 2.42, l, r)
                for zz in (l-.033, r+.033):
                    self.member('stud', xx-.081, xx+.024, DECK, eave, zz-.04, zz+.04)
            clad('z', sign*a, -b, b, openings)
            clad('x', sign*b, -a, a, [(-DOOR/2, DOOR/2, DECK, DECK+2.02)] if sign > 0 else [], True)
            self.roof_plane('tile', [(sign*x,eave,-z), (sign*x,eave,z),
                                      (0,self.h,z), (0,self.h,-z)],
                            thickness=.045, course=.30, piece=.32, rafter='rafter', face=sign)
        return self.document(dict(bays=bays, entry_width=DOOR))


def build_document(request):
    return Palheiro(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    front = Palheiro(document.request).d/2-.48
    blocks = [p.id for p in document.placements if p.role == 'board'
              and abs(p.position[2]-front) < .024
              and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
              and p.position[1]-p.dimensions[1]/2 < DECK+2.02-1e-7]
    yield ('entry_clear', not blocks, 'The raised front entry is clear.', 'Cladding blocks the entry.', blocks)
