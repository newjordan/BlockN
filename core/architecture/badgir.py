"""Yazd-inspired badgir: a divided brick windcatcher over a timber-roofed room."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('badgir', '1.0.0', 'Yazd Windcatcher Architect')
PRODUCT = STYLE = 'yazd-windcatcher-room'
SIZE = {'width': (5, 10), 'height': (7, 14), 'depth': (5, 10)}
VARIANTS = ('buff-brick', 'whitewashed-adobe')
KINDS = dict(wall='wall', jamb='wall', lintel='beam', joist='beam', terrace='roof',
             shaft='wall', partition='wall', pier='wall', grille_head='beam', cap='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(lintel='cedar', joist='cedar', grille_head='cedar', terrace='mud-brick')
FORMS = {PRODUCT: form(PRODUCT, 'Yazd-inspired cooling room with a two-faced divided badgir.',
                      (7, 10, 7), VARIANTS, KINDS, lines={}, size=SIZE)}


class Badgir(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 14)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        roof = 3.12 * self.vary('room-height', .05)
        # Keep slots narrow; add lanes as the tower gets wider. The central
        # crosswall prevents a straight shortcut between the two intake faces.
        span = self.w * .22 * self.vary('tower-width', .06)
        lanes = math.ceil(2 * span / .94)
        cuts = [-span + 2 * span * i / lanes for i in range(lanes + 1)]
        sill = self.h - 1.55 * self.vary('intake-height', .13) - .38
        return roof, cuts, sill

    def substance(self, role, kind):
        if role not in SUBSTANCES and self.variant == VARIANTS[1]:
            return 'mud-brick'
        return super().substance(role, kind)

    def compose(self):
        roof, cuts, sill = self.layout()
        x, z = self.w / 2, self.d / 2
        a, b = cuts[0], cuts[-1]
        face, thick, head = .94, .19, self.h - .30
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (225, 213, 188, 255) if pale else (189, 147, 103, 255))
        self.PALETTE.update(jamb=(164, 119, 81, 255), terrace=(162, 126, 91, 255),
                            **dict.fromkeys(SUBSTANCES.keys() - {'terrace'}, (105, 77, 55, 255)))

        def courses(role, u, v, low, high, c, d, axis='x', **tags):
            rows = math.ceil((high-low)/.23)
            for i in range(rows):
                y, yy = (low+(high-low)*k/rows for k in (i,i+1))
                for l,r in _bond(u,v,math.ceil((v-u)/.48),i%2):
                    self.member(role, *((l,r,y,yy,c,d) if axis == 'x' else (c,d,y,yy,l,r)),
                                course=i, **tags)

        for side in (-1, 1):
            c,d = sorted((side*z,side*(z-.34)))
            for l,r in ((-x,-.79),(.79,x)):
                courses('wall', l,r,0,2.18,c,d)
            for l,r in ((-.79,-.60),(.60,.79)):
                courses('jamb', l,r,0,2.18,c,d)
            self.member('lintel',-.84,.84,2.18,2.36,c,d)
            for l,r in ((-x,-.84),(.84,x)):
                courses('wall',l,r,2.18,2.36,c,d)
            courses('wall',-x,x,2.36,roof,c,d)
            c,d = sorted((side*x,side*(x-.34)))
            courses('wall',-z+.34,z-.34,0,roof,c,d,'z')

        # Joists span the room except where they meet the framed shaft opening.
        for j in range(math.ceil(self.w/.52)):
            xx = -x + self.w*(j+.5)/math.ceil(self.w/.52)
            runs = ((-z,z),) if xx+.07 <= a or xx-.07 >= b else ((-z,-face),(face,z))
            for l,r in runs:
                self.member('joist',xx-.07,xx+.07,roof-.18,roof,l,r)
        for xx in (a-.08,b+.08):
            self.member('joist',xx-.08,xx+.08,roof-.22,roof,-z,z)
        for zz in (-face-.08,face+.08):
            self.member('joist',a,b,roof-.22,roof,zz-.08,zz+.08)
        for l,r,c,d in ((-x,a,-z,z),(b,x,-z,z),(a,b,-z,-face),(a,b,face,z)):
            rows = math.ceil((d-c)/.36)
            for j in range(rows):
                zz, zzz = (c+(d-c)*k/rows for k in (j,j+1))
                for ll, rr in _bond(l,r,math.ceil((r-l)/.43),j%2):
                    self.member('terrace',ll,rr,roof,roof+.19,zz,zzz)

        for j, xx in enumerate(cuts):
            l,r = ((a,a+thick) if j == 0 else (b-thick,b) if j == len(cuts)-1
                   else (xx-thick/2,xx+thick/2))
            courses('shaft' if j in (0,len(cuts)-1) else 'partition', -face,face,
                    roof+.19,sill,l,r,'z',rib=j)
            courses('shaft' if j in (0,len(cuts)-1) else 'partition', -face+thick,face-thick,
                    sill,head,l,r,'z',rib=j)
            for side in (-1,1):
                c,d = sorted((side*face,side*(face-thick)))
                courses('pier',l,r,sill,head,c,d,rib=j,face=side)
        for side in (-1,1):
            c,d = sorted((side*face,side*(face-thick)))
            courses('shaft',a+thick,b-thick,roof+.19,sill,c,d)
            self.member('grille_head',a,b,head-.09,head+.04,c,d)
        courses('partition',a+thick,b-thick,roof+.19,head,-.09,.09)
        for i in range(2):
            extra = .07*(i+1)
            courses('cap',a-extra,b+extra,head+.15*i,head+.15*(i+1),-face-extra,face+extra)
        return self.document({'intakes_per_face':len(cuts)-1, 'intake_sill':sill, 'terrace_height':roof+.19})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'mud-brick', *SUBSTANCES.values()}


def build_document(request):
    return Badgir(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    architect = Badgir(document.request)
    roof, cuts, sill = architect.layout()
    rows = math.ceil((architect.h-.30-sill)/.23)
    piers = [p for p in document.placements if p.role == 'pier']
    counts = Counter(tuple(p.parameters.get(k) for k in ('rib','face','course')) for p in piers)
    yield ('intake_piers', counts == Counter((j,s,i) for j in range(len(cuts))
           for s in (-1,1) for i in range(rows)), 'Both intake faces have complete piers.',
           'Missing or duplicate intake pier course.', [p.id for p in piers])

    # A continuous clear prism runs down each lane and another crosses its mouth.
    probes = [(0,1.05,0,.50,1.04,architect.d/2)]
    for a,b in zip(cuts,cuts[1:]):
        for side in (-1,1):
            x = (a+b)/2
            probes.append((x,(roof-.21+sill+.22)/2,side*.46,.13,(sill+.22-roof+.21)/2,.13))
            probes.append((x,sill+.22,side*.73,.13,.12,.32))
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(probe[:3],p.position,probe[3:],p.dimensions))
        for probe in probes)]
    yield ('clear_airways', not blocked, 'Room entrances and each intake lane stay open.',
           'An opening or intake lane is blocked.', blocked)
