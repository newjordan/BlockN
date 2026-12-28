"""Inca-inspired longitudinal assembly hall with battered ashlar and trapezoid doors."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('kallanka', '1.0.0', 'Andean Kallanka Architect')
PRODUCT = STYLE = 'andean-kallanka-hall'
SIZE = dict(width=(5.8, 9.), height=(5.5, 8.), depth=(12., 28.))
VARIANTS = ('grey-granite-and-ichu', 'rose-sandstone-and-ichu')
PROFILES = ('restrained-batter', 'pronounced-batter')
KINDS = dict(stone='wall', lintel='beam', rafter='beam', tie='beam', batten='beam', thatch='roof', ridge='roof')
SUBSTANCES = dict(rafter='softwood', tie='softwood', batten='softwood', roof='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed hall with battered walls, trapezoid doors and an ichu roof.',
                       (7., 6.6, 18.), VARIANTS, KINDS, size=SIZE, lines={'wall-batter': PROFILES})}


class Hall(Composer):
    module = sys.modules[__name__]
    SIZE = (5.5, 28.)

    def substance(self, role, kind):
        if role in ('stone', 'lintel'):
            return 'granite' if self.variant == VARIANTS[0] else 'sandstone'
        return super().substance(role, kind)

    def compose(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        masonry = (130, 131, 125) if self.variant == VARIANTS[0] else (158, 118, 101)
        self.PALETTE = dict(lintel=masonry+(255,), beam=(87, 64, 43, 255), ridge=(128, 103, 59, 255))
        profile = verse(self.request)['wall-batter']
        rake = .052 if profile == PROFILES[0] else .103
        x, z = self.w/2, self.d/2
        wall, ends = x-.48, z-.63
        eave = min(4., .61*self.h)
        peak = self.h-.10
        spring = wall-rake*eave
        pitch = (peak-eave-.25)/spring
        roof = lambda u: peak-pitch*abs(u)
        half = .78*self.vary('door-width', .07)
        head, bearing = 2.10, .24
        bays = ceil(2*ends/4.7)
        spacing = 2*ends/bays
        doors = [-ends+(i+.5)*spacing for i in range(bays)]

        def section(role, poly, a, b, **tags):
            self.mesh(role, oriented_profile(poly, b-a, 'x', 0, (a+b)/2), **tags)

        def stone_color(i, row):
            offset = (i*17+row*11)%23-11
            self.PALETTE['stone'] = tuple(v+offset for v in masonry)+(255,)

        # Each course is divided into stones after interpolating the true jamb line.
        def side_unit(role, a, b, c, d, lo, hi, side, **tags):
            mesh = oriented_profile([(a,lo),(b,lo),(d,hi),(c,hi)], .58, 'z', 0, side*(wall-.29))
            mesh.vertices[:, 0] -= side*rake*mesh.vertices[:, 1]
            self.mesh(role, mesh, elevation=side, **tags)

        for side in (-1, 1):
            row = 0
            for base, cap in ((0,head),(head,head+.29),(head+.29,eave)):
                n = ceil((cap-base)/.34)
                for j in range(n):
                    lo, hi = base+(cap-base)*j/n, base+(cap-base)*(j+1)/n
                    spans = [(-ends, -ends)]
                    if side == -1 and base <= head:
                        opening = lambda y: half-.13*y if base < head else half-.13*head+bearing
                        for k, mid in enumerate(doors):
                            spans.extend(((mid-opening(lo),mid-opening(hi)), (mid+opening(lo),mid+opening(hi))))
                            if base == head:
                                side_unit('lintel', mid-opening(lo), mid+opening(lo),
                                          mid-opening(hi), mid+opening(hi), lo, hi, side, bay=k)
                    spans.append((ends, ends))
                    for (a,c),(b,d) in zip(spans[::2],spans[1::2]):
                        for i,(p,q) in enumerate(_bond(0,1,ceil(max(b-a,d-c)/.74),row%2)):
                            stone_color(i,row)
                            side_unit('stone', a+p*(b-a), a+q*(b-a), c+p*(d-c), c+q*(d-c),
                                      lo, hi, side, course=row)
                    row += 1

        # The gable stones are cut to fit the roof line, not scaled with the hall.
        for side in (-1, 1):
            a,b = sorted((side*ends,side*(ends-.48)))
            cap = peak-.21
            n = ceil(cap/.34)
            for row in range(n):
                lo,hi = cap*row/n, cap*(row+1)/n
                span = min(spring, (cap-lo)/pitch)
                shoulder = (cap-hi)/pitch
                for i,(p,q) in enumerate(_bond(-span,span,ceil(2*span/.74),row%2)):
                    stone_color(i,row)
                    cuts = [p]+[u for u in (-shoulder, shoulder) if p+1e-8<u<q-1e-8 and shoulder>1e-8]+[q]
                    if shoulder <= 1e-8 and p < -1e-8 and q > 1e-8:
                        cuts.insert(1,0)
                    poly = [(p,lo),(q,lo)]+[(u,min(hi,cap-pitch*abs(u))) for u in reversed(cuts)
                                              if cap-pitch*abs(u)>lo+1e-8]
                    section('stone', poly, a,b, gable=side, course=row)

        frames = ceil(2*ends/1.35)
        for i in range(frames+1):
            mid = -ends+2*ends*i/frames
            self.member('tie', -spring,spring,eave-.16,eave,mid-.11,mid+.11, frame=i)
            for side in (-1,1):
                section('rafter', [(side*u,roof(u)+dy) for u,dy in
                                    ((0,-.27),(x-.09,-.27),(x-.09,-.12),(0,-.12))], mid-.08,mid+.08,frame=i)

        rows, strips = ceil(x/.40), ceil(2*z/.62)
        for i in range(frames):
            a, b = (-ends+2*ends*k/frames for k in (i,i+1))
            for j in range(rows):
                p, q = x*(j+.55)/rows-.035, x*(j+.55)/rows+.035
                for side in (-1,1):
                    section('batten', [(side*u,roof(u)+dy) for u,dy in
                                       ((p,-.20),(q,-.20),(q,-.12),(p,-.12))], a,b,frame=i)
        for j in range(rows):
            p,q = max(0,x*(j-.21)/rows), x*(j+1)/rows
            for k in range(strips):
                a,b = -z+2*z*k/strips,-z+2*z*(k+1)/strips
                shade = (j*7+k*13)%19-9
                self.PALETTE['thatch'] = (159+shade,133+shade,78+shade,255)
                for side in (-1,1):
                    section('thatch', [(side*u,roof(u)+dy) for u,dy in
                                       ((p,-.13),(q,-.13),(q,0),(p,0))], a,b,course=j)
                if j == 0:
                    section('ridge', [(-.19,roof(.19)-.02),(0,peak-.04),(.19,roof(.19)-.02),
                                      (.19,roof(.19)+.06),(0,self.h),(-.19,roof(.19)+.06)], a,b)
        return self.document(dict(wall_batter=rake, door_centers=doors, door_half_width=half,
                                  door_head=head, frame_count=frames+1, eave_height=eave))


def build_document(request):
    return Hall(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'granite', 'sandstone', 'softwood', 'thatch'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('kallanka_members', not bad and len(actual) == len(document.placements),
           'Battered stones, fitted lintels and thatch roof match the hall grammar.',
           'A hall member is missing, duplicated or altered.', bad)
