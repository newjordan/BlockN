"""Pennsylvania bank barn: separate working entrances at two grade levels."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('bankbarn', '1.0.0', 'Pennsylvania Bank Barn Architect')
PRODUCT = STYLE = 'pennsylvania-forebay-bank-barn'
SIZE = dict(width=(12., 22.), height=(8., 12.), depth=(8., 12.))
PROFILES = ('short-forebay', 'deep-forebay')
VARIANTS = ('red-oak-grey-limestone', 'silver-oak-warm-limestone')
KINDS = dict(basement='wall', lintel='beam', sill='beam', pier='column', joist='beam',
             deck='floor', post='column', plate='beam', tie='beam', siding='wall',
             door_head='beam', rafter='beam', shake='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(basement='limestone', pier='limestone', lintel='limestone', shake='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Split-grade barn with a cantilevered forebay over stable doors.',
                       (16., 9., 10.), VARIANTS, KINDS, size=SIZE, lines={'forebay': PROFILES})}


class BankBarn(Composer):
    module = sys.modules[__name__]
    SIZE = (8., 22.)
    TIMBER_KINDS = frozenset({'column', 'beam', 'floor'})

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        deep = verse(self.request)['forebay'] == PROFILES[1]
        forebay = (1.75 if deep else 1.05) * self.vary('overhang', .06)
        red = self.variant == VARIANTS[0]
        stone = (149, 147, 137, 255) if red else (182, 156, 123, 255)
        timber = (91, 65, 43, 255) if red else (105, 96, 82, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(basement=stone, lintel=stone, pier=stone,
                            siding=(134, 52, 38, 255) if red else (155, 147, 128, 255),
                            shake=(82, 77, 69, 255))
        x = w/2-.28
        front, rear = -d/2+.38, d/2-.38
        stable = front + forebay
        floor = 2.68
        pitch = min(.66*self.vary('pitch', .09), (h-floor-3.30)/(d/2))
        plate = h-pitch*d/2-.16
        count = ceil(2*x/(3.55*self.vary('bent-spacing', .07)))
        if count % 2 == 0:  # A centered threshing bay, not a post in the wagon door.
            count += 1
        bays = _bond(-x, x, count, False)
        mid = (stable+rear)/2
        lower_openings = []

        def stone_run(x0, x1, z0, z1, top, axis):
            self.ashlar('basement', ((x0+x1)/2, top/2, (z0+z1)/2),
                        (x1-x0, top, z1-z0), axis=axis)

        stone_run(-x,x,rear-.42,rear,floor-.31,'x')
        for a,b in ((-x,-x+.42),(x-.42,x)):
            stone_run(a,b,stable+.42,rear-.42,floor-.31,'z')
        for i,(a,b) in enumerate(bays):
            c = (a+b)/2
            lo,hi = c-.58,c+.58
            lower_openings.append((lo,hi))
            stone_run(a,lo,stable,stable+.42,floor-.31,'x')
            stone_run(hi,b,stable,stable+.42,floor-.31,'x')
            self.member('lintel',lo-.13,hi+.13,2.02,2.19,stable,stable+.42,bay=i)
            self.member('sill',a,b,2.19,floor-.05,stable,stable+.42)
            self.member('sill',a,b,floor-.31,floor-.05,rear-.42,rear)
            self.member('sill',a,b,floor-.31,floor-.05,mid-.13,mid+.13)
            for u,v in _bond(a,b,ceil((b-a)/.52),False):
                j = (u+v)/2
                for zn,zf in ((front,mid),(mid,rear)):
                    self.member('joist',j-.06,j+.06,floor-.30,floor-.05,zn,zf,
                                cantilever=zn == front)
            for zn,zf in _bond(front,d/2,ceil((d/2-front)/.20),False):
                # Only the wagon threshold projects out across the uphill grade line.
                end = zf if i == count//2 else min(zf,rear)
                if end > zn:
                    self.member('deck',a,b,floor-.05,floor,zn,end)
            for z in (front,rear):
                self.member('plate',a,b,plate-.16,plate,z-.09,z+.09)

        for q in [bays[0][0], *(b for _,b in bays)]:
            pier = min(x-.21,max(-x+.21,q))
            self.ashlar('pier',(pier,(floor-.31)/2,mid),(.42,floor-.31,.42),axis='x')
            u = min(x-.09,max(-x+.09,q))
            for z in (front,rear):
                self.member('post',u-.09,u+.09,floor,plate-.16,z-.09,z+.09)
            self.member('tie',u-.09,u+.09,plate-.16,plate,front,rear)

        door = min(1.28,(bays[count//2][1]-bays[count//2][0])/2-.14)
        self.member('door_head',-door-.10,door+.10,floor+2.65,floor+2.83,rear-.10,rear+.05)
        for a,b in ((-door-.10,-door),(door,door+.10)):
            self.member('post',a,b,floor,floor+2.65,rear-.10,rear+.05)
        for i,(a,b) in enumerate(bays):
            for z in (front,rear):
                if z == rear and i == count//2:
                    runs = [(a,-door,floor),(door,b,floor),(-door,door,floor+2.83)]
                else:
                    runs = [(a,b,floor)]
                for lo,hi,bottom in runs:
                    for j,(u,v) in enumerate(_bond(lo,hi,ceil((hi-lo)/.23),False)):
                        # Open ventilation slots in the forebay, sheltered by the eave.
                        self.member('siding',u,v-(.045 if z == front and j%3 == 1 else .006),
                                    bottom,plate,z-.028,z+.028)
        for side in (-1,1):
            for a,b in ((front,0.),(0.,rear)):
                for u,v in _bond(a,b,ceil((b-a)/.23),False):
                    self.mesh('siding', oriented_profile([(u,floor),(v-.007,floor),
                        (v-.007,h-pitch*abs(v-.007)-.115),(u,h-pitch*abs(u)-.115)],
                        .045,'z',0,side*(x-.025)))
            z = side*d/2
            eave = h-pitch*abs(z)
            self.roof_plane('shake',[(-w/2,h,0),(w/2,h,0),(w/2,eave,z),(-w/2,eave,z)],
                            thickness=.046,course=.24,piece=.32,rafter='rafter',
                            spacing=.62,section=(.075,.18))
        return self.document(dict(bays=count, projection=forebay, floor=floor, pitch=pitch,
                                  lower_openings=lower_openings, stable_face=stable, wagon_half=door))


def build_document(request):
    return BankBarn(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    rules = document.metadata['bankbarn_rules']
    face, floor = rules['stable_face'], rules['floor']
    bounds = [(p, *[(c-s/2,c+s/2) for c,s in zip(p.position,p.dimensions)])
              for p in document.placements]

    def obstructions(x0,x1,y0,y1,z0,z1):
        return [p.id for p,x,y,z in bounds if all(a < hi-1e-6 and b > lo+1e-6
                for (a,b),lo,hi in zip((x,y,z),(x0,y0,z0),(x1,y1,z1)))]

    blocked = [pid for lo,hi in rules['lower_openings'] for pid in
               obstructions(lo,hi,.05,2.02,face-.10,face+.48)]
    yield ('stable_entries', not blocked, 'Downhill stable entries are clear.',
           'A stable entry is blocked.', blocked)
    rear = (document.request.depth or FORMS[PRODUCT].defaults[2])/2-.38
    half = rules['wagon_half']
    blocked = obstructions(-half,half,floor,floor+2.65,rear-.20,rear+.35)
    yield ('wagon_entry', not blocked, 'The uphill wagon entry is clear.',
           'The uphill wagon entry is blocked.', blocked)
    lintels = {p.parameters.get('bay'): (p,x,y,z) for p,x,y,z in bounds if p.role == 'lintel'}
    bad = []
    for i,(lo,hi) in enumerate(rules['lower_openings']):
        item = lintels.get(i)
        if not item or not (item[1][0] < lo-.10 and item[1][1] > hi+.10
                            and abs(item[2][0]-2.02) < 1e-6 and abs(item[3][0]-face) < 1e-6):
            bad.append(item[0].id if item else f'stable-bay-{i}')
    yield ('stable_lintels', not bad, 'Stone lintels bear on both jambs.',
           'A stable lintel is missing or displaced.', bad)
