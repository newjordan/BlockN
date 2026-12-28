"""Cape Dutch homestead with a shaped centre gable on the long elevation."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('capegable', '1.0.0', 'Cape Dutch Gabled Homestead Architect')
PRODUCT = STYLE = 'cape-dutch-gabled-homestead'
SIZE = dict(width=(7., 15.), height=(4.8, 6.8), depth=(4., 7.))
VARIANTS = ('whitewash-and-dark-thatch', 'creamwash-and-golden-thatch')
PROFILES = ('curved-shoulders', 'stepped-shoulders')
KINDS = dict(plinth='foundation', wall='wall', gable='wall', coping='wall',
             glazing='window', mullion='beam', lintel='beam', rafter='beam', thatch='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Limewashed homestead with a shaped centre gable and thatched roof.',
                       (11., 5.8, 5.5), VARIANTS, KINDS, size=SIZE, lines={'gable-profile': PROFILES})}
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(glazing='window-glass', mullion='oak', lintel='oak', rafter='oak', thatch='thatch')


class Homestead(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 15.)

    def compose(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (221, 207, 176, 255) if warm else (236, 231, 212, 255))
        self.PALETTE.update(glazing=(73, 96, 101, 255), mullion=(49, 69, 57, 255),
                            lintel=(78, 60, 43, 255), rafter=(78, 60, 43, 255),
                            plinth=(146, 131, 111, 255))
        x, z = self.w/2, self.d/2
        eave = self.h - min(.47*self.h, .77*z)
        ridge = self.h-.30
        front = z-.31
        wings = ceil((x-.88)/2.35)
        centers = [side*(.85+(i+.5)*(x-.85)/wings) for side in (-1, 1) for i in range(wings)]
        half = 1.52*self.vary('gable-width', .07)
        self.ashlar('plinth', (0, .14, 0), (self.w-.16, .28, self.d-.22))
        for side in (-1, 1):
            holes = [dict(id=f'window-{i}', center=c, width=.72, sill=.68, height=1.16)
                     for i, c in enumerate(centers)]
            holes.append(dict(id='door', center=0, width=1.08, sill=0, height=2.12))
            self.ashlar('wall', (0, (eave+.28)/2, side*front),
                        (self.w-.20, eave-.28, .32), axis='x', openings=holes)
            for c in centers:
                for a, b in ((c-.36, c-.017), (c+.017, c+.36)):
                    self.member('glazing', a, b, .96, 2.12, side*(front-.02), side*(front+.025))
                self.member('mullion', c-.017, c+.017, .96, 2.12, side*(front-.04), side*(front+.06))
                self.member('mullion', c-.36, c+.36, 1.51, 1.55, side*(front-.04), side*(front+.06))
                self.member('lintel', c-.48, c+.48, 2.12, 2.22, side*(front-.16), side*(front+.16))
            self.member('lintel', -.68, .68, 2.40, 2.55, side*(front-.16), side*(front+.16))
            self.ashlar('wall', (side*(x-.26), (eave+.28)/2, 0),
                        (.32, eave-.28, 2*(front-.16)), axis='z')

        def cut(role, points, axis, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, axis, 0, (a+b)/2), **tags)

        # Roof slopes are laid in staggered strips; rafters follow the underside.
        straw = (159, 128, 77) if warm else (99, 79, 55)
        rows = ceil(z/.29)
        for side in (-1, 1):
            for j in range(rows):
                a, b = j/rows, (j+1)/rows
                u, v = side*z*a, side*z*b
                y, t = ridge+(eave-ridge)*a, ridge+(eave-ridge)*b
                for k, (lo, hi) in enumerate(_bond(-x, x, ceil(self.w/.48), j%2)):
                    shade = (k*11+j*7)%17-8
                    self.PALETTE['thatch'] = tuple(c+shade for c in straw)+(255,)
                    cut('thatch', [(u,y), (v,t), (v,t+.14), (u,y+.14)], 'z', lo, hi,
                        side=side, row=j, bundle=k)
            for i in range(ceil(self.w/.66)+1):
                c = -x+.22+i*(self.w-.44)/ceil(self.w/.66)
                cut('rafter', [(0,ridge-.15), (side*(z-.12),eave-.08),
                               (side*(z-.12),eave+.05), (0,ridge)], 'z', c-.04,c+.04)
            # Closed end gables, with each course fitted to the roof pitch.
            n = ceil((ridge-eave)/.23)
            for j in range(n):
                a,b = j/n,(j+1)/n
                for u,v in _bond(-1,1,ceil(2*z*(1-a)/.39),j%2):
                    y,t = eave+(ridge-eave)*a,eave+(ridge-eave)*b
                    top = [(0,t)] if b == 1 else [(v*z*(1-b),t),(u*z*(1-b),t)]
                    cut('wall', [(u*z*(1-a),y),(v*z*(1-a),y),*top], 'z',
                        side*(x-.26)-.16,side*(x-.26)+.16)

        # The long-front gable starts above the door, not at a roof end.
        stepped = verse(self.request)['gable-profile'] == PROFILES[1]
        widths = ([1, 1, .80, .80, .59, .59, .38, .38, .24] if stepped else
                  [1, .97, .83, .65, .56, .53, .46, .30, .14])
        base, top = eave-.13, self.h-.09
        for j, (a,b) in enumerate(zip(widths,widths[1:])):
            y,t = base+j*(top-base)/8,base+(j+1)*(top-base)/8
            upper = a if stepped else b
            for u,v in _bond(-1,1,ceil(2*half*a/.38),j%2):
                cut('gable', [(u*a*half,y),(v*a*half,y),(v*upper*half,t),(u*upper*half,t)],
                    'x', front-.27, z-.065, course=j)
            for side in (-1, 1):
                start, end = side*a*half, side*upper*half
                cut('coping', [(start-side*.045,y),(end-side*.045,t),
                               (end+side*.055,t),(start+side*.055,y)], 'x', front-.24,z-.03)
                if stepped and a != b:
                    self.member('coping', side*a*half, side*b*half, t-.065,t,front-.27,z-.03)
        crown = (widths[-2] if stepped else widths[-1])*half
        self.member('coping', -crown-.055,crown+.055,top,self.h,front-.28,z-.03)
        return self.document(dict(window_bays_per_elevation=len(centers), gable_profile=PROFILES[stepped],
                                  eave=eave, roof_courses=rows))


def build_document(request):
    return Homestead(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def rule_checks(document, form):
    roles = {'gable', 'coping', 'thatch', 'rafter', 'glazing', 'mullion', 'lintel'}
    expected = {p.id: p for p in build_document(document.request).placements if p.role in roles}
    actual = {p.id: p for p in document.placements if p.role in roles}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('fitted_members', not bad, 'Gable, windows and roof retain their fitted members.',
           'A fitted member is missing or displaced.', bad)
    blockers = [p.id for p in document.placements
                if p.position[1]-p.dimensions[1]/2 < 2.35
                and p.position[1]+p.dimensions[1]/2 > .30
                and abs(p.position[0]) < p.dimensions[0]/2+.50]
    yield ('open_axial_passage', not blockers, 'Both axial doorways are open.',
           'A member blocks the axial passage.', blockers)
