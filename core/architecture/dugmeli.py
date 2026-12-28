"""Akseki-style dry-stone house with timber lacing and projecting tie ends."""
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('dugmeli', '1.0.0', 'Akseki Buttoned House Architect')
PRODUCT = STYLE = 'akseki-dugmeli-house'
SIZE = dict(width=(5.4, 9.), height=(6.3, 9.5), depth=(6., 16.))
VARIANTS = ('pale-limestone-and-red-clay', 'warm-limestone-and-aged-clay')
PROFILES = ('regular-lacing', 'close-lacing')
KINDS = dict(stone='wall', rail='beam', button='beam', lintel='beam', threshold='foundation',
             joist='beam', board='floor', gable='wall', leaf='door',
             shutter='trim', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(stone='limestone', threshold='limestone', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Akseki stone dwelling with through-wall timber ties.',
                       (7.2, 7.6, 10.), VARIANTS, KINDS, size=SIZE, lines={'lacing': PROFILES})}


class ButtonedHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5.4, 16.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2-.34, self.d/2-.34
        eave = self.h - min(self.w*.23*self.vary('pitch', .14), self.h-5.03)
        close = verse(self.request)['lacing'] == PROFILES[1]
        return x, z, eave, (0.52 if close else 0.74)*self.vary('tie-pitch', .07)

    def wall_rows(self):
        _, _, eave, _ = self.layout()
        # The two wide gaps are fitted to the door and upper openings, not scaled.
        levels = [0., .65, 1.37, 2.23, 2.64, 3.24, 4.43]
        count = ceil((eave-4.43)/.66)
        return levels + [4.43+(eave-4.43)*i/count for i in range(1, count+1)]

    def faces(self):
        x, z, _, _ = self.layout()
        return [('x', s*(z-.23), x, s) for s in (-1, 1)] + [
                ('z', s*(x-.23), z-.46, s) for s in (-1, 1)]

    @staticmethod
    def wall_runs(axis, side, half, base):
        if axis == 'x' and side == -1 and base < 2.23:
            cuts = [(-.56,.56)]
        elif base == 3.24:
            n = max(2, ceil(2*half/3.2))
            centers = [-half+2*half*(j+.5)/n for j in range(n)]
            cuts = [(p-.36,p+.36) for p in centers]
        else:
            cuts = []
        edges = [-half, *(v for gap in cuts for v in gap), half]
        return list(zip(edges[::2], edges[1::2])), cuts

    def compose(self):
        w,h,d = self.w,self.h,self.d
        x,z,eave,pitch = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict(stone=(168,146,118,255) if warm else (190,187,171,255),
                            beam=(94,68,46,255), gable=(120,88,58,255),
                            tile=(123,83,68,255) if warm else (165,77,52,255),
                            shutter=(95,107,86,255), leaf=(94,68,46,255))

        for axis, cross, half, side in self.faces():
            def member(role, a,b,y0,y1,c0,c1, **tags):
                dims = (a,b,y0,y1,c0,c1) if axis == 'x' else (c0,c1,y0,y1,a,b)
                self.member(role, *dims, **tags)

            rows = self.wall_rows()
            # The entrance is a single tall opening through multiple lacing lifts.
            door = axis == 'x' and side == -1
            for y0,y1 in zip(rows, rows[1:]):
                runs, cuts = self.wall_runs(axis, side, half, y0)
                for a,b in runs:
                    length = b-a
                    self.run('stone', axis, (a+b)/2, cross, length,
                             y0, y1-.09, .46)
                    for face_sign in (-1,1):
                        c = cross + face_sign*.175
                        member('rail', a,b,y1-.09,y1,c-.055,c+.055)
                    n = ceil(length/pitch)
                    for j in range(n):
                        at = a + length*(j+.5)/n
                        c0,c1 = sorted((cross-side*.24,cross+side*.36))
                        member('button', at-.057,at+.057,y1-.09,y1,c0,c1)
                if y0 == 3.24:
                    for a,b in cuts:
                        member('lintel',a-.12,b+.12,y1-.28,y1-.09,cross-.24,cross+.24)
                        for l,r in ((a-.025,a+.35),(b-.35,b+.025)):
                            member('shutter',l,r,y0+.035,y1-.28,cross-.16,cross-.115)
            if door:
                member('threshold',-.63,.63,0,.035,cross-.29,cross+.23)
                member('lintel',-.7,.7,2.14,2.23,cross-.24,cross+.24)
                for j in range(7):
                    a = -.55+j*.157
                    member('leaf',a,a+.154,.035,2.135,cross-.07,cross+.015)

        # Upper floor bears across the shorter span on the laced long walls.
        n = ceil(2*z/.48)
        bearings = [-z+2*z*i/n for i in range(n+1)]
        for at in bearings:
            self.member('joist',-x,x,2.44,2.64,at-.065,at+.065)
        for i in range(ceil((2*x-.6)/.23)):
            a = -x+.3+i*.23
            ends = [bearings[0], *bearings[3+i%2:-2:4], bearings[-1]]
            for lo,hi in zip(ends, ends[1:]):
                self.member('board',a,min(a+.23,x-.3),2.64,2.68,lo,hi)

        for end in (-1,1):
            for side in (-1,1):
                n = ceil(x/.22)
                for j in range(n):
                    a,b = sorted((side*x*j/n,side*x*(j+1)/n))
                    def top(u):
                        return h-.05-(h-eave)*abs(u)/(w/2)
                    self.mesh('gable', oriented_profile(
                        [(a,eave),(b,eave),(b,top(b)),(a,top(a))],.11,'x',0,end*(z-.07)))
        for side in (-1,1):
            self.roof_plane('tile',[(side*w/2,eave,-d/2),(side*w/2,eave,d/2),
                                    (0,h,d/2),(0,h,-d/2)], thickness=.047, course=.28,
                            piece=.4, rafter='rafter', spacing=.58, section=(.09,.16))
        return self.document(dict(lacing=verse(self.request)['lacing'], tie_pitch=pitch))


def build_document(request):
    return ButtonedHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = ButtonedHouse(document.request)
    _, _, _, pitch = model.layout()
    buttons = [p for p in document.placements if p.role == 'button']
    missing = False
    used = set()
    for axis, cross, half, side in model.faces():
        along, across = (0,2) if axis == 'x' else (2,0)
        for y0,y1 in zip(model.wall_rows(), model.wall_rows()[1:]):
            runs, _ = model.wall_runs(axis, side, half, y0)
            row = [p for p in buttons if abs(p.position[1]-(y1-.045)) < 1e-6
                   and abs(p.position[across]-(cross+side*.06)) < 1e-6
                   and abs(p.dimensions[across]-.60) < 1e-6]
            for a,b in runs:
                n = ceil((b-a)/pitch)
                expected = [a+(b-a)*(j+.5)/n for j in range(n)]
                candidates = sorted((p for p in row if a < p.position[along] < b),
                                    key=lambda p: p.position[along])
                missing |= len(candidates) != n or any(abs(p.position[along]-v) > 1e-6
                                                        for p,v in zip(candidates,expected))
                used.update(p.id for p in candidates)
    excess = [p.id for p in buttons if p.id not in used]
    yield ('through_ties', not missing and not excess, 'Both rails are crossed by projecting ties.',
           'A projecting tie is absent, misplaced, or duplicated.', excess)
