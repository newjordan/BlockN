"""Raised Queensland timber house with a broken-pitch wraparound verandah."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('queenslander', '1.0.0', 'Queenslander Timber House Architect')
PRODUCT = STYLE = 'queenslander-verandah-house'
SIZE = dict(width=(7.6, 12.), height=(6.4, 8.4), depth=(11., 19.))
VARIANTS = ('cream-and-oxide-red', 'sage-and-silver')
PROFILES = ('low-stumps', 'high-stumps')
KINDS = dict(footing='foundation', stump='column', bearer='beam', joist='beam',
             decking='floor', weatherboard='wall', sash='trim', glass='window',
             door='door', post='column', rail='trim', baluster='trim', plate='beam',
             stringer='beam', tread='stair', sheet='roof', rafter='beam')
SUBSTANCES = dict(footing='granite', glass='window-glass', sheet='wrought-iron',
                  decking='softwood', stump='softwood', bearer='softwood', joist='softwood',
                  rafter='softwood', stringer='softwood', tread='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Raised timber house with a shaded four-sided verandah.',
                       (9., 7.2, 13.), VARIANTS, KINDS, size=SIZE,
                       lines={'stumps': PROFILES})}
SETBACK = 1.77
STAIR_RUN = 2.35


class Queenslander(Composer):
    module = sys.modules[__name__]
    SIZE = (6.4, 19.)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        deck = 1.45 if verse(self.request)['stumps'] == PROFILES[1] else .95
        return w/2, -d/2+STAIR_RUN, d/2, deck, deck+2.7, h

    def substance(self, role, kind):
        return SUBSTANCES.get(role, 'painted-timber')

    def compose(self):
        a, f, b, deck, eave, h = self.layout()
        sage = self.variant == VARIANTS[1]
        wall = (144, 167, 137, 255) if sage else (226, 205, 159, 255)
        self.PALETTE = dict.fromkeys(KINDS, (241, 235, 213, 255))
        self.PALETTE.update(weatherboard=wall, sheet=(141, 153, 156, 255) if sage else (137, 64, 47, 255),
                            glass=(49, 79, 88, 255), door=(49, 86, 69, 255), footing=(101, 102, 94, 255))
        self.PALETTE.update(dict.fromkeys(('stump', 'bearer', 'joist', 'decking', 'tread', 'stringer', 'rafter'),
                                         (139, 106, 74, 255)))
        x, front, back = a-SETBACK, f+SETBACK, b-SETBACK
        outer = a-.22
        start, end = f+.22, b-.22
        target = 2.35*self.vary('bay-length', .09)
        long_bays = _bond(start, end, ceil((end-start)/target), False)
        zs = [start, *(q for _, q in long_bays)]
        for z in zs:
            for c in (-outer, -x+.2, x-.2, outer):
                self.member('footing', c-.15, c+.15, 0, .17, z-.15, z+.15)
                self.member('stump', c-.09, c+.09, .17, deck-.36, z-.09, z+.09)
        for c in (-outer, -x+.2, x-.2, outer):
            for l, r in long_bays:
                self.member('bearer', c-.08, c+.08, deck-.36, deck-.20, l-(.08 if l == start else 0),
                            r+(.08 if r == end else 0))
        joist_bays = _bond(start, end, ceil((end-start)/.48), False)
        joists = [start, *(r for _, r in joist_bays)]
        for z in joists:
            self.member('joist', -outer-.08, outer+.08, deck-.20, deck-.045, z-.042, z+.042)
        for i, (l, r) in enumerate(_bond(-a+.10, a-.10, ceil((2*a-.20)/.14), False)):
            cuts = [f+.10, *joists[2+i%2::5], b-.10]
            for z0, z1 in zip(cuts, cuts[1:]):
                self.member('decking', l, r, deck-.045, deck, z0, z1)

        def stick(role, axis, l, r, c, y0, y1, t, **tags):
            if axis == 'x':
                self.member(role, l, r, y0, y1, c-t/2, c+t/2, **tags)
            else:
                self.member(role, c-t/2, c+t/2, y0, y1, l, r, **tags)

        def verandah(axis, face, stations, cross):
            for i, p in enumerate(stations):
                if axis == 'x' and i in (0, len(stations)-1):
                    continue  # the long elevations own the shared corner posts
                stick('post', axis, p-.065, p+.065, cross, deck, eave, .13, face=face, station=i)
            for l, r in zip(stations, stations[1:]):
                stick('plate', axis, l-.065, r+.065, cross, eave-.12, eave+.04, .15, face=face)
                if face == 'front' and abs(l+r) < 1e-6:
                    continue
                for y in (deck+.10, deck+.88):
                    stick('rail', axis, l+.06, r-.06, cross, y, y+.055, .075, face=face)
                for m,n in _bond(l+.06, r-.06, ceil((r-l)/.14), False):
                    c = (m+n)/2
                    stick('baluster', axis, c-.015, c+.015, cross, deck+.155, deck+.88, .036, face=face)

        for face, cross in (('left', -outer), ('right', outer)):
            verandah('z', face, zs, cross)
        wings = _bond(.62, outer, ceil((outer-.62)/target), False)
        wing_posts = [.62, *(r for _,r in wings)]
        cross_posts = [-p for p in reversed(wing_posts)] + wing_posts
        verandah('x', 'front', cross_posts, start)
        verandah('x', 'rear', cross_posts, end)
        steps = ceil(deck/.185)
        run = start+self.d/2
        for i in range(steps):
            z = -self.d/2+i*run/steps
            y = (i+1)*deck/steps
            self.member('tread', -.60, .60, y-.065, y, z, z+run/steps+.028, index=i)
        for c in (-.48, .48):
            ring = [(-self.d/2, 0), (-self.d/2, deck/steps-.06),
                    (start, deck-.06), (start, deck-.27)]
            self.mesh('stringer', hull([(p, y, z) for p in (c-.045, c+.045) for z,y in ring]),
                      side='left' if c < 0 else 'right')

        head = eave+.49

        def wall_face(axis, face, lo, hi, cross):
            count = max(1, ceil((hi-lo)/target))
            if face == 'front' and count % 2 == 0:
                count += 1

            def boards(l,r,y0,y1):
                for p,q in _bond(y0,y1,ceil((y1-y0)/.17),False):
                    stick('weatherboard', axis, l,r,cross,p,q,.105,face=face)

            for i,(l,r) in enumerate(_bond(lo,hi,count,False)):
                c = (l+r)/2
                entry = face == 'front' and i == count//2
                half = .49 if entry else .40
                low, high = (deck, deck+2.06) if entry else (deck+.79, deck+1.95)
                boards(l,c-half,deck,head)
                boards(c+half,r,deck,head)
                boards(c-half,c+half,high,head)
                if not entry:
                    boards(c-half,c+half,deck,low)
                stick('door' if entry else 'glass', axis, c-half,c+half,cross,low,high,.045,face=face)
                for p in (c-half,c+half-.044):
                    stick('sash',axis,p,p+.044,cross,low,high,.14,face=face)
                for y in ([low, high-.045] if entry else [low,(low+high)/2,high-.045]):
                    stick('sash',axis,c-half,c+half,cross,y,y+.045,.14,face=face)

        wall_face('x','front',-x,x,front+.04)
        wall_face('x','rear',-x,x,back-.04)
        wall_face('z','left',front,back,-x+.04)
        wall_face('z','right',front,back,x-.04)
        outer_ring = [(-a,eave,f),(a,eave,f),(a,eave,b),(-a,eave,b)]
        inner_ring = [(-x,head+.055,front),(x,head+.055,front),
                      (x,head+.055,back),(-x,head+.055,back)]
        hip = min(x, (back-front)*.43)*self.vary('hip-length', .08)
        ridge = [(0,h,front+hip),(0,h,back-hip)]
        opts = dict(thickness=.025, course=2.2, piece=.59, rafter='rafter', spacing=.62, section=(.067,.155))
        for i, face in enumerate(('front','right','rear','left')):
            j = (i+1)%4
            self.roof_plane('sheet',[outer_ring[i],outer_ring[j],inner_ring[j],inner_ring[i]],
                            face=face,tier='verandah',**opts)
            self.roof_plane('sheet',[inner_ring[i],inner_ring[j]] +
                            ([ridge[0]],ridge[::-1],[ridge[1]],ridge)[i],face=face,tier='hip',**opts)
        return self.document(dict(deck_height=deck, verandah_setback=SETBACK, longitudinal_bays=len(long_bays),
                                  stair_treads=steps, ridge_length=ridge[1][2]-ridge[0][2]))


def build_document(request):
    return Queenslander(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return set(SUBSTANCES.values()) | {'painted-timber'}


def rule_checks(document, form):
    model = Queenslander(document.request)
    _, f, _, deck, _, _ = model.layout()
    counts = Counter((p.parameters.get('tier'),p.parameters.get('face'))
                     for p in document.placements if p.role == 'sheet')
    yield ('broken_pitch_roof', all(counts[t,k] for t in ('hip','verandah')
                                    for k in ('front','rear','left','right')),
           'Both roof pitches cover all four elevations.', 'A roof face is missing.', [])
    flight = [p for p in document.placements if p.role == 'tread']
    n = ceil(deck/.185)
    yield ('entry_flight', Counter(p.parameters.get('index') for p in flight) == Counter(range(n)),
           'The entry flight has all its treads.', 'The entry flight has missing or duplicate treads.', [p.id for p in flight])
    blocked = [p.id for p in document.placements if p.role in ('rail','baluster','post')
               and abs(p.position[2]-(f+.22)) < .11 and abs(p.position[0])-p.dimensions[0]/2 < .54]
    yield ('front_verandah_access', not blocked, 'The front stair opens onto the verandah.',
           'The stair landing is obstructed.', blocked)
