"""Venetian Gothic canal frontage: stone arcades in front of recessed rooms."""
import math
import sys
from collections import Counter

from .historic import Composer, Voids, number, oriented_profile
from .masonry import _clip_horizontal_band
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('venetian', '1.0.0', 'Venetian Gothic Palazzo Architect')
STYLE = 'venetian-gothic'
PRODUCT = 'venetian-gothic-palazzo'
VARIANTS = ('open-loggia', 'balustraded-loggia')
SIZE = {'width': (9, 36), 'height': (9, 16), 'depth': (7, 20)}
MAX_BAY = 3.0
DEFAULT_SUBSTANCE = 'limestone'
KINDS = {'plinth': 'foundation', 'brick': 'wall', 'shaft': 'column',
         'capital': 'column', 'voussoir': 'wall', 'spandrel': 'wall',
         'stringcourse': 'beam', 'deck': 'floor', 'tile': 'roof',
         'glazing': 'window', 'mullion': 'beam', 'baluster': 'column', 'rail': 'beam'}
SUBSTANCES = {'brick': 'fired-clay-brick', 'tile': 'clay-roof-tile', 'glazing': 'window-glass',
              'deck': 'softwood', 'mullion': 'softwood'}
FORMS = {PRODUCT: form(PRODUCT, 'Canal palace with stacked pointed arcades and a recessed piano nobile.',
                       (15, 11, 10), VARIANTS, KINDS.keys()-{'baluster', 'rail'}, lines={},
                       size=SIZE, max_arcade_bay=MAX_BAY, canal_axis='-Z')}


def stations(width):
    # Odd count puts an opening (the water gate) rather than a pier on center.
    count = math.ceil((width-.64)/MAX_BAY) | 1
    return [-width/2+.32+(width-.64)*i/count for i in range(count+1)]


def pointed(u, half, offset):
    """Two circular arcs with centers on opposite sides of the opening."""
    return half * math.sqrt(max(0., (1+offset)**2 - (abs(u)+offset)**2))


class Palazzo(Composer):
    module = sys.modules[__name__]
    SIZE = (7, 36)
    PALETTE = {'brick': (171, 110, 91, 255), 'wall': (224, 210, 183, 255),
               'column': (232, 219, 195, 255), 'beam': (224, 210, 183, 255),
               'plinth': (175, 168, 152, 255), 'tile': (146, 69, 49, 255),
               'glazing': (53, 84, 90, 255), 'deck': (111, 82, 61, 255)}

    def arcade(self, xs, front, base, top, offset, tier):
        bay = xs[1]-xs[0]
        outer, inner = bay/2-.21, bay/2-.36
        spring = top - .22 - pointed(0, outer, offset)
        for i, x in enumerate(xs):
            # End piers thicken into the return walls; interior piers carry paired springers.
            half = .32 if i in (0, len(xs)-1) else .16
            self.ashlar('shaft', (x, (base+spring-.19)/2, front+.19),
                        (2*half, spring-.19-base, .38), tier=tier)
            self.member('capital', max(x-.36, xs[0]-.32), min(x+.36, xs[-1]+.32), spring-.19, spring, front, front+.38, tier=tier)
            lo, hi = (x-.21 if i else x-.32), (x+.21 if i < len(xs)-1 else x+.32)
            self.ashlar('spandrel', ((lo+hi)/2, (spring+top)/2, front+.19),
                        (hi-lo, top-spring, .38), tier=tier)
        for i, (a, b) in enumerate(zip(xs, xs[1:])):
            mid = (a+b)/2
            for j in range(10):
                u, v = j/5-1, (j+1)/5-1
                def point(t, half):
                    return (half*t, spring+pointed(t, half, offset))
                o, p = point(u, outer), point(v, outer)
                ring = [point(u, inner), point(v, inner), p, o]
                self.mesh('voussoir', oriented_profile(ring, .38, 'x', mid, front+.19),
                          tier=tier, bay=i, segment=j, unit='voussoir')
                panel = [o, p, (p[0], top), (o[0], top)]
                courses = math.ceil((top-spring)/.4)
                for k in range(courses):
                    lo, hi = (spring+(top-spring)*n/courses for n in (k, k+1))
                    piece = _clip_horizontal_band(panel, lo, hi)
                    if piece:
                        self.mesh('spandrel', oriented_profile(piece, .38, 'x', mid, front+.19), tier=tier)
        return spring

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        xs, x, z = stations(w), w/2, d/2
        floor = h*.42
        eave = h - min(d*.125, h*.17)*self.vary('roof_rise', .12)
        offset = self.pick('arch_centers', (.22, .32, .42))
        pad, setbacks = .38, min(2.2, d*.23)
        self.ashlar('plinth', (0, pad/2, 0), (w, pad, d))
        ground = self.arcade(xs, -z, pad, floor-.22, offset, 0)
        self.arcade(xs, -z, floor, eave-.24, offset, 1)
        self.shell('brick', -x, x, -z, z, pad, eave, .38, faces='blr')
        recess = -z+setbacks
        openings = Voids(pad)
        for i, (a, b) in enumerate(zip(xs, xs[1:])):
            mid = (a+b)/2
            half = (b-a)*.29
            if i == (len(xs)-1)//2:
                openings.rect(mid, half*2, pad, ground-pad-.12, 'water-gate')
            sill, head = floor+.75, eave-.78
            openings.rect(mid, half*2, sill, head-sill, f'piano-{i}')
            panes = math.ceil((head-sill)/2.3)
            for k in range(panes):
                lo, hi = (sill+(head-sill)*n/panes for n in (k, k+1))
                for l, r in ((mid-half, mid-.027), (mid+.027, mid+half)):
                    self.member('glazing', l, r, lo, hi-(.045 if k+1 < panes else 0),
                                recess+.16, recess+.20)
                if k+1 < panes:
                    for l, r in ((mid-half, mid-.027), (mid+.027, mid+half)):
                        self.member('mullion', l, r, hi-.045, hi, recess+.12, recess+.26)
            self.member('mullion', mid-.027, mid+.027, sill, head, recess+.12, recess+.26)
            if self.variant == 'balustraded-loggia':
                for j in range(1, 6):
                    post = a+(b-a)*j/6
                    self.member('baluster', post-.046, post+.046, floor, floor+.76, -z+.14, -z+.26)
                self.member('rail', a+.16, b-.16, floor+.76, floor+.86, -z+.10, -z+.30)
        self.run('brick', 'x', 0, recess+.19, w-.76, pad, eave, .38, openings)
        # Floor boards in bounded strips; the front strip is the walkable loggia.
        cols, rows = math.ceil((w-.76)/.24), math.ceil((d-.76)/3)
        for j in range(cols):
            a, b = (-x+.38+(w-.76)*k/cols for k in (j, j+1))
            for k in range(rows):
                lo, hi = (-z+.38+(d-.76)*n/rows for n in (k, k+1))
                self.member('deck', a, b, floor-.22, floor, lo, hi)
        for y, thickness in ((floor-.22, .22), (eave-.24, .24)):
            self.ashlar('stringcourse', (0, y+thickness/2, -z+.19), (w, thickness, .38))
        # Four hipped slopes, sharing a ridge parallel to the canal.
        hip = min(d*.36, w*.35)
        ring = [(-x, eave, -z), (x, eave, -z), (x, eave, z), (-x, eave, z)]
        left, right = (-x+hip, h, 0), (x-hip, h, 0)
        for i, ridge in enumerate(((right, left), (right,), (left, right), (left,))):
            self.roof_plane('tile', [ring[i], ring[(i+1)%4], *ridge], course=.38, piece=.42)
        return self.document({'arcade_bays': len(xs)-1, 'bay_span': xs[1]-xs[0],
                              'loggia_setback': setbacks, 'arch_offset': offset, 'canal_axis': '-Z'})


def build_document(request):
    return Palazzo(request).compose()


def random_controls(product, rng):
    return {key: rng.randint(*limits) for key, limits in SIZE.items()}


def rule_checks(document, form):
    xs = stations(document.request.width or form.defaults[0])
    expected = {(tier, bay, segment): 1 for tier in range(2)
                for bay in range(len(xs)-1) for segment in range(10)}
    measured = Counter((p.parameters.get('tier'), p.parameters.get('bay'), p.parameters.get('segment'))
                       for p in document.placements if p.role == 'voussoir')
    yield ('stacked_arcades', measured == expected, 'Both floors repeat a complete pointed arch in every bay.',
           'The frontage is missing arch segments or contains extra segments.', [])
