"""Takada-inspired merchant frontage with a continuous covered snow walk."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('ganki', '1.0.0', 'Takada Gangi Snow Arcade Architect')
PRODUCT = STYLE = 'takada-gangi-merchant-arcade'
SIZE = dict(width=(5.8, 10.), height=(5.6, 8.), depth=(6., 20.))
VARIANTS = ('cedar-and-black-tile', 'dark-cedar-and-smoked-tile')
PROFILES = ('compact-walk', 'deep-walk')
KINDS = dict(footing='foundation', paving='floor', sill='foundation', siding='wall',
             post='column', ledger='beam', plate='beam', lattice='trim', door='door',
             gable='wall', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(footing='granite', paving='granite', sill='granite', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Timber shops behind an open-ended, lean-to snow arcade.',
                       (7.6, 6.4, 12.), VARIANTS, KINDS, size=SIZE, lines={'walk': PROFILES})}


class Gangi(Composer):
    module = sys.modules[__name__]
    SIZE = (5.6, 20.)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        walk = 1.85 if verse(self.request)['walk'] == PROFILES[0] else 2.45
        outer_post = w/2-.32
        front = outer_post-walk
        back = -w/2+.26
        count = ceil((d-.52)/(2.64*self.vary('bay-pitch', .08)))
        grid = [-d/2+.26+(d-.52)*i/count for i in range(count+1)]
        return w, h, d, back, front, outer_post, grid

    def compose(self):
        w, h, d, back, front, post, grid = self.layout()
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (91, 62, 49, 255) if dark else (148, 101, 65, 255))
        self.PALETTE.update(dict.fromkeys(('post', 'lattice', 'plate', 'ledger'), (65, 43, 33, 255)))
        self.PALETTE.update(tile=(78, 80, 85, 255) if dark else (42, 48, 55, 255),
                            paving=(133, 134, 128, 255), footing=(113, 111, 105, 255),
                            sill=(113, 111, 105, 255), door=(119, 85, 51, 255))
        box = self.member
        eave = h-min(2.1, (front-back)*.38)*self.vary('main-rise', .08)
        peak = (front+back)/2
        porch_low, porch_high = 2.64, 3.35
        # The paving reaches both ends: no steps, returns or rails close the walk.
        self.slab('paving', front, w/2, -d/2, d/2, 0, .14, module=.66)
        for i, z in enumerate(grid):
            box('footing', post-.14, post+.14, .14, .32, z-.14, z+.14, bent=i)
            box('post', post-.085, post+.085, .32, porch_low-.12, z-.085, z+.085, bent=i)

        for i, (a, b) in enumerate(zip(grid, grid[1:])):
            box('plate', post-.09, post+.09, porch_low-.12, porch_low+.04, a, b, bay=i)
            box('ledger', front-.11, front+.06, porch_high-.24, porch_high-.09, a, b, bay=i)
            self.slab('sill', back, front, a,b, 0,.29, module=.72, bay=i)
            for j in range(ceil((eave-.29)/.22)):
                box('siding', back, back+.12, .29+j*.22, min(eave,.29+(j+1)*.22), a,b,bay=i)
            # Fixed-height lattice shopfronts; the center bay carries a sliding door.
            mid = (a+b)/2
            opening = min(1.48, b-a-.32)
            left, right = mid-opening/2, mid+opening/2
            entry = i == (len(grid)-2)//2
            low, high = (.29 if entry else .93), 2.35
            for z0, z1, y0, y1 in ((a,left,.29,eave), (right,b,.29,eave),
                                   (left,right,high,eave), (left,right,.29,low)):
                for j in range(ceil((y1-y0)/.22)):
                    box('siding', front-.105, front, y0+j*.22, min(y1,y0+(j+1)*.22), z0,z1, bay=i)
            box('door' if entry else 'siding', front-.14, front-.09, low, high, left,right, bay=i)
            for j in range(1, ceil(opening/.105)):
                z = left+j*.10
                if z < right-.03:
                    box('lattice', front-.075, front+.012, low, high, z-.015,z+.015, bay=i)
            for y in (low, (high+low)/2, high-.043):
                box('lattice', front-.075, front+.019, y,y+.043,left,right,bay=i)

        for z in (grid[0]+.06, grid[-1]-.06):
            for a, b in ((back, peak), (peak, front)):
                n = ceil((b-a)/.21)
                for i in range(n):
                    l, r = a+(b-a)*i/n, a+(b-a)*(i+1)/n
                    def top(x):
                        return eave+(h-.07-eave)*(1-abs(x-peak)/(peak-back))
                    box('siding', l,r,.29,eave,z-.056,z+.056)
                    poly = [(l,eave), (r,eave)] + [(x, top(x)) for x in (r,l) if top(x)>eave+1e-7]
                    self.mesh('gable', oriented_profile(poly,.11,'x',0,z))

        def roof(x0, x1, y0, y1, roof_id):
            a, b = -d/2, d/2
            self.roof_plane('tile', [(x0,y0,a), (x0,y0,b), (x1,y1,b), (x1,y1,a)],
                            thickness=.046, course=.29, piece=.38, rafter='rafter',
                            spacing=.65, section=(.085,.14), roof_id=roof_id)

        roof(back-.26, peak, eave-.13, h, 'rear')
        roof(front+.12, peak, eave-.06, h, 'front')
        roof(w/2, front-.06, porch_low-.04, porch_high, 'walk')
        return self.document(dict(walk=verse(self.request)['walk'], bays=len(grid)-1,
                                  nominal_walk_width=post-front))


def build_document(request):
    return Gangi(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = Gangi(document.request)
    _, _, d, _, front, post, grid = model.layout()
    parts = document.placements
    counts = Counter((p.role, p.parameters.get('bent', p.parameters.get('bay'))) for p in parts)
    frame_ok = all(counts[role, i] == 1 for role, n in
                   (('post', len(grid)), ('footing', len(grid)), ('plate', len(grid)-1),
                    ('ledger', len(grid)-1)) for i in range(n))
    yield ('gangi_bents', frame_ok, 'Every arcade bay has its timber supports.',
           'A timber support is missing or duplicated.', [])
    lo, hi = (front+.03, .145, -d/2), (post-.15, 2.28, d/2)
    blocked = [p.id for p in parts if all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
               for c,s,a,b in zip(p.position,p.dimensions,lo,hi))]
    yield ('gangi_through_walk', not blocked, 'The snow walk is clear end to end.',
           'A member interrupts the snow walk.', blocked)
