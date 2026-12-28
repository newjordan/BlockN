"""Bahay na bato: masonry ground floor, timber upper floor and capiz windows."""
from math import ceil
import sys

from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('bahaybato', '1.0.0', 'Bahay na Bato Architect')
PRODUCT = STYLE = 'filipino-bahay-na-bato'
SIZE = dict(width=(7, 13), height=(7, 10), depth=(8, 16))
VARIANTS = ('lime-and-red-clay', 'ochre-and-dark-clay')
PROFILES = ('ventanillas-open', 'ventanillas-closed')
KINDS = dict(stone='wall', lintel='beam', sill='beam', joist='beam', floor='floor', soffit='roof', post='column',
             board='wall', lattice='window', shell='window', shutter='window',
             rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(stone='limestone', lintel='limestone', tile='clay-roof-tile')
ENTRY = 1.48
UPPER = 2.75


# Shutters are only required by the closed profile.
FORMS = {PRODUCT: form(PRODUCT, 'Stone lower storey, capiz window ribbons and tiled hip roof.',
                      (9, 8, 11), VARIANTS, set(KINDS)-{'shutter'},
                      size=SIZE, lines={'vents': PROFILES})}


class Bahay(Poem):
    module = sys.modules[__name__]
    SIZE = (7, 16)

    def compose(self):
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (81, 53, 38, 255)) | dict(
            stone=(183, 153, 117, 255) if dark else (213, 207, 185, 255),
            lintel=(149, 130, 105, 255), board=(135, 86, 53, 255),
            shell=(234, 219, 185, 235), tile=(83, 72, 68, 255) if dark else (151, 71, 47, 255))
        x, z = self.w/2, self.d/2
        a, b = x-.48, z-.48
        eave = self.h-min(2.65, (self.h-5.15))*self.vary('hip-rise', .07)
        ridge = z-min(x, z)*.83
        target = 2.15*self.vary('window-bay', .10)
        closed = self.line('vents') == PROFILES[1]

        def facade(axis, sign, span, fixed, entry):
            def part(role, l, r, low, high, thickness, **params):
                t = sign*fixed
                if axis == 'x':
                    self.member(role, l, r, low, high, t-thickness/2, t+thickness/2, **params)
                else:
                    self.member(role, t-thickness/2, t+thickness/2, low, high, l, r, **params)

            for row in range(10):
                y0, y1 = UPPER*row/10, UPPER*(row+1)/10
                spans = [(-span, -ENTRY/2), (ENTRY/2, span)] if entry and row < 8 else [(-span, span)]
                for l, r in spans:
                    cuts = [l] + [l+.62*(j+.5*(row%2)) for j in range(1, ceil((r-l)/.62))
                                   if l+.62*(j+.5*(row%2)) < r-.12] + [r]
                    for u, v in zip(cuts, cuts[1:]):
                        part('stone', u, v, y0, y1, .40, course=row)
            if entry:
                part('lintel', -ENTRY/2-.2, ENTRY/2+.2, 2.20, 2.39, .43)
            n = ceil(2*span/target)
            window_top = eave-.35
            part('sill', -span, span, UPPER-.035, UPPER+.14, .27)
            part('sill', -span, span, eave-.18, eave+.055, .22)
            for i in range(n):
                l, r = [-span+2*span*j/n for j in (i, i+1)]
                middle = (l+r)/2
                l1, r1 = l+.13, r-.13
                part('post', l, l+.13, UPPER+.14, eave-.18, .20)
                part('post', r-.13, r, UPPER+.14, eave-.18, .20)
                part('board', l1, r1, window_top, eave-.18, .11)
                t0, t1 = sorted((sign*(fixed-.04), sign*(fixed+.43)))
                bounds = (l, r, eave-.07, eave+.035, t0, t1) if axis == 'x' else (t0, t1, eave-.07, eave+.035, l, r)
                self.member('soffit', *bounds)
                for j in range(2):
                    lo, hi = (l1, middle) if j == 0 else (middle, r1)
                    part('lattice', lo, hi, UPPER+.63, UPPER+.68, .115)
                    part('lattice', lo, hi, window_top-.045, window_top, .115)
                    for k in range(4):
                        u, v = [lo+(hi-lo)*p/4 for p in (k, k+1)]
                        part('lattice', u, u+.022, UPPER+.68, window_top-.045, .11)
                        for m in range(5):
                            y = UPPER+.68+(window_top-.045-UPPER-.68)*m/5
                            top = UPPER+.68+(window_top-.045-UPPER-.68)*(m+1)/5
                            part('lattice', u+.022, v, y, y+.022, .11)
                            part('shell', u+.022, v-.007, y+.022, top-.007, .036)
                part('lattice', middle-.018, middle+.018, UPPER+.63, window_top, .135)
                if closed:
                    part('shutter', l1, r1, UPPER+.16, UPPER+.60, .085)
                for k in range(ceil((r1-l1)/.13)):
                    u = l1+.13*k
                    part('lattice', u, min(r1, u+.028), UPPER+.14, UPPER+.63, .125)
            return n

        for s in (-1, 1):
            front = facade('x', s, a, b, s == 1)
            sides = facade('z', s, b, a, False)
            self.roof_plane('tile', [(s*x,eave,-z), (s*x,eave,z), (0,self.h,ridge), (0,self.h,-ridge)],
                            thickness=.045, course=.32, piece=.37, rafter='rafter', face=f'side-{s}')
            self.roof_plane('tile', [(-x,eave,s*z), (x,eave,s*z), (0,self.h,s*ridge)],
                            thickness=.045, course=.32, piece=.37, rafter='rafter', face=f'end-{s}')
        count = ceil(2*b/.56)
        for i in range(count):
            zz = -b+2*b*(i+.5)/count
            self.member('joist', -a, a, UPPER-.12, UPPER+.02, zz-.055, zz+.055)
        strips = ceil(2*a/.23)
        for i in range(strips):
            self.member('floor', -a+2*a*i/strips, -a+2*a*(i+1)/strips, UPPER+.02, UPPER+.07, -b, b)
        return self.document(dict(front_bays=front, side_bays=sides, entry_width=ENTRY))




def build_document(request):
    return Bahay(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    front = Bahay(document.request).d/2-.48
    blocked = [p.id for p in document.placements if p.role in {'stone', 'lintel'}
               and abs(p.position[2]-front) < .05
               and abs(p.position[0])-p.dimensions[0]/2 < ENTRY/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < 2.20-1e-7]
    yield ('entry_clear', not blocked, 'The stone entry is clear.', 'Masonry blocks the entry.', blocked)
