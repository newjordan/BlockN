"""Rajasthani cenotaph pavilion with a corbelled transition and stone dome."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('chhatri', '1.0.0', 'Rajasthani Chhatri Architect')
PRODUCT = STYLE = 'rajasthani-domed-chhatri'
VARIANTS = ('rose-sandstone', 'ivory-marble')
PROFILES = ('lotus-bulb', 'rounded-cap')
SIZE = dict(width=(5., 10.), height=(6., 11.), depth=(5., 10.))
KINDS = dict(plinth='foundation', step='stair', pier='column', capital='column',
             lintel='beam', chajja='roof', corbel='beam', drum='wall', voussoir='roof', finial='roof')
DEFAULT_SUBSTANCE = 'sandstone'
STAIR = 1.48
FORMS = {PRODUCT: form(PRODUCT, 'Open stone pavilion with a projecting chajja and coursed dome.',
                       (7., 8., 7.), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': (.85, 1.18)}, lines={'dome-profile': PROFILES})}
random_controls = controls_for(sys.modules[__name__])


class Chhatri(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 11.)

    def substance(self, role, kind):
        return "marble" if self.variant == VARIANTS[1] else DEFAULT_SUBSTANCE

    def compose(self):
        marble = self.variant == VARIANTS[1]
        stone = (222, 216, 198) if marble else (181, 109, 84)

        def shade(delta):
            return tuple(c+delta for c in stone)+(255,)

        self.PALETTE = dict.fromkeys(KINDS, shade(0)) | {
            'plinth': shade(-15), 'capital': shade(9), 'chajja': shade(12),
            'corbel': shade(-8), 'finial': shade(14)}
        a, b = self.w/2, self.d/2
        deck = .60
        beam = .50*self.h*self.vary('column-datum', .045)
        dome_base = beam+.76
        dome_top = self.h-.62
        radius = .61*min(a, b)
        self.slab('plinth', -a+.22, a-.22, -b+.93, b-.22, 0, deck, module=1.1)
        for i in range(4):
            self.member('step', -STAIR/2, STAIR/2, 0, deck*(i+1)/4,
                        -b+.05+i*.22, -b+.27+i*.22, step=i)

        # Four corner piers and three intermediate piers. The front side
        # omits its mid-pier to leave the axial stair unobstructed.
        x, z = a-.60, b-1.13
        posts = [(u*x, v*z) for u in (-1, 1) for v in (-1, 1)]
        posts += [(-x, 0), (x, 0), (0, z)]

        def octagon(role, px, pz, bands, **tags):
            self.mesh(role, hull([(px+r*cos(k*pi/4), y, pz+r*sin(k*pi/4))
                                  for y, r in bands for k in range(8)]), **tags)

        for i, (px, pz) in enumerate(posts):
            octagon('capital', px, pz, ((deck, .29), (deck+.16, .29)), pier=i)
            octagon('capital', px, pz, ((deck+.16, .25), (deck+.29, .19)), pier=i)
            shaft = beam-.38-(deck+.29)
            drums = ceil(shaft/.72)
            for row in range(drums):
                t, u = row/drums, (row+1)/drums
                octagon('pier', px, pz, ((deck+.29+t*shaft, .175-.03*t),
                                         (deck+.29+u*shaft, .175-.03*u)),
                        pier=i, row=row, unit='drum')
            octagon('capital', px, pz, ((beam-.38, .16), (beam-.24, .22)), pier=i)
            octagon('capital', px, pz, ((beam-.24, .25), (beam, .30)), pier=i)

        # Rectangular eave ring; corner strips butt together. Keep the
        # center empty so the masonry dome is visible from below.
        def ring(role, ox, oz, ix, iz, y0, y1):
            for l, r, f, k in ((-ox, ox, -oz, -iz), (-ox, ox, iz, oz),
                                (-ox, -ix, -iz, iz), (ix, ox, -iz, iz)):
                if r-l >= k-f:
                    for u, v in _bond(l, r, ceil((r-l)/1.35), False):
                        self.member(role, u, v, y0, y1, f, k)
                else:
                    for u, v in _bond(f, k, ceil((k-f)/1.35), False):
                        self.member(role, l, r, y0, y1, u, v)

        ring('lintel', x+.18, z+.18, x-.22, z-.22, beam, beam+.22)
        ring('chajja', a, b, x-.27, z-.27, beam+.22, beam+.34)
        # Stepped, overlapping square courses close the corners to the drum.
        ox, oz = x+.20, z+.20
        ix, iz = x-.27, z-.27
        for i in range(3):
            t = (i+1)/3
            nx, nz = ix*(1-t)+radius*.61*t, iz*(1-t)+radius*.61*t
            ring('corbel', ox, oz, nx, nz, beam+.34+i*.10, beam+.44+i*.10)
            ox, oz = max(radius+.04, nx+.36), max(radius+.04, nz+.36)

        segments = 8*ceil(2*pi*radius/(8*.46))

        def course(role, row, y0, r0, y1, r1):
            thickness = .16
            for k in range(segments):
                offset = .5*(row % 2)
                angles = [(k+offset+j)*2*pi/segments for j in (0, 1)]
                self.PALETTE[role] = shade(self.pick(f'{role}:{row}:{k}', (-5, -2, 0, 3, 6)))
                self.mesh(role, hull([(r*cos(t), y, r*sin(t))
                                      for y, outer in ((y0, r0), (y1, r1))
                                      for r in (max(.035, outer-thickness), outer)
                                      for t in angles]), row=row, sector=k, unit=role)

        drum_top = dome_base
        course('drum', 0, beam+.64, radius, drum_top, radius)
        rows = ceil((dome_top-drum_top)/.27)
        bulb = self.line('dome-profile') == PROFILES[0]

        def profile(t):
            base = cos(t*pi/2)**(.83 if bulb else .57)
            return .15+(radius-.15)*base*(1+.32*sin(pi*t) if bulb else 1)

        for i in range(rows):
            t, u = i/rows, (i+1)/rows
            course('voussoir', i+1, drum_top+(dome_top-drum_top)*t, profile(t),
                   drum_top+(dome_top-drum_top)*u, profile(u))
        octagon('finial', 0, 0, ((dome_top-.02, .25), (dome_top+.11, .25)))
        octagon('finial', 0, 0, ((dome_top+.11, .11), (dome_top+.34, .18)))
        self.mesh('finial', hull([(.18*cos(i*pi/4), dome_top+.34, .18*sin(i*pi/4))
                                  for i in range(8)]+[(0, self.h, 0)]))
        return self.document(dict(stair_width=STAIR, dome_rows=rows, dome_sectors=segments))


def build_document(request):
    return Chhatri(request).compose()


def rule_checks(document, form):
    pieces = document.placements
    capitals = Counter(p.parameters['pier'] for p in pieces if p.role == 'capital')
    piers = Counter(p.parameters['pier'] for p in pieces if p.role == 'pier')
    yield ('pier_layout', capitals == Counter({i: 4 for i in range(7)}) and
           set(piers) == set(range(7)) and len(set(piers.values())) == 1, 'Seven piers leave the entry open.',
           'A pavilion pier is missing or misplaced.', [])
    sectors = {p.parameters['sector'] for p in pieces if p.role == 'drum'}
    rows = {}
    for p in pieces:
        if p.role == 'voussoir':
            rows.setdefault(p.parameters['row'], Counter())[p.parameters['sector']] += 1
    yield ('closed_courses', bool(sectors and rows) and all(c == Counter(sectors) for c in rows.values()),
           'Every dome course has a complete ring of stones.', 'An incomplete dome course was found.', [])
