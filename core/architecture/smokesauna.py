"""Finnish savusauna: a chimneyless log bathhouse with fitted corner laps."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('smokesauna', '1.0.0', 'Finnish Smoke Sauna Architect')
PRODUCT = STYLE = 'finnish-log-smoke-sauna'
SIZE = dict(width=(3.8, 6.5), height=(3.4, 5.2), depth=(4.2, 8.))
VARIANTS = ('tarred-pine-and-shake', 'silvered-pine-and-shake')
PROFILES = ('low-gable', 'steep-gable')
KINDS = dict(plinth='foundation', log='wall', jamb='column', gable='wall',
             rafter='beam', shake='roof', floor='floor', joist='beam', step='foundation',
             hearth='foundation', stove_stone='wall', bench='floor', bench_leg='column')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict.fromkeys(('plinth', 'step', 'hearth', 'stove_stone'), 'granite')
FORMS = {PRODUCT: form(PRODUCT, 'Chimneyless Finnish log sauna with alternating fitted corner laps.',
                      (4.8, 4.1, 5.8), VARIANTS, KINDS, size=SIZE,
                      lines={'roof-profile': PROFILES})}


def lap_profile(a, b, y, dy, laps, upper):
    """Longitudinal outline of one timber, relieved at crossing timbers."""
    base, top = [(a, y)], [(a, y+dy)]
    edge = base if upper else top
    face = edge[0][1]
    mid = y+dy/2
    for lo, hi in laps:
        edge.extend(((lo, face), (lo, mid), (hi, mid), (hi, face)))
    base.append((b, y))
    top.append((b, y+dy))
    return base + top[::-1]


class SmokeSauna(Composer):
    module = sys.modules[__name__]
    SIZE = (3.4, 8.)
    TIMBER_KINDS = frozenset({'wall', 'beam', 'floor', 'column', 'roof'})

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        dark = self.variant == VARIANTS[0]
        wood = (86, 58, 42, 255) if dark else (141, 134, 119, 255)
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(dict.fromkeys(SUBSTANCES, (104, 102, 98, 255)))
        self.PALETTE.update(shake=(69, 66, 61, 255) if dark else (111, 106, 95, 255),
                            jamb=(130, 92, 63, 255), bench=(162, 128, 91, 255))
        x, z = self.w/2, self.d/2
        wx, wz, t = x-.48, z-.45, .18
        pitch = (.42 if verse(self.request)['roof-profile'] == PROFILES[0] else .70)
        pitch = min(pitch*self.vary('roof-pitch', .09), (self.h-2.62)/x)
        wall_top = self.h-pitch*wx-.19
        base, door = .30, .45*self.vary('door-width', .07)
        count = ceil((wall_top-base)/.22)
        dy = (wall_top-base)/count
        door_courses = ceil(1.85/dy)
        door_head = base+door_courses*dy

        def log(axis, a, b, cross, y, laps, upper, **tags):
            self.mesh('log', oriented_profile(lap_profile(a, b, y, dy, laps, upper),
                                               t, axis, 0, cross), **tags)

        for i in range(count):
            y = base+i*dy
            for s in (-1, 1):
                log('z', -wz-.24, wz+.24, s*wx, y,
                    [(-wz-t/2, -wz+t/2), (wz-t/2, wz+t/2)], i%2 == 0,
                    course=i, wall='side', side=s)
                for a,b in ([(-wx-.24, -door), (door, wx+.24)]
                            if s < 0 and i < door_courses else [(-wx-.24, wx+.24)]):
                    laps = [(c-t/2,c+t/2) for c in (-wx, wx) if a < c < b]
                    log('x', a,b,s*wz,y,laps,i%2 != 0,course=i,wall='end',side=s)
        for s in (-1,1):
            u = s*(door+.04)
            self.member('jamb',u-.04,u+.04,base,door_head,-wz-.11,-wz+.11)
            for a,b in _bond(-wz-.11,wz+.11,ceil((2*wz+.22)/.65),False):
                self.member('plinth',s*wx-.12,s*wx+.12,0,base,a,b)
            for a,b in _bond(-wx+.12,wx-.12,ceil((2*wx-.24)/.65),False):
                top = .19 if s < 0 and a < door and b > -door else base
                self.member('plinth',a,b,0,top,s*wz-.11,s*wz+.11)
        self.member('step',-door-.12,door+.12,0,.15,-z,-wz-.10)
        for a,b in _bond(-wz,wz,ceil(2*wz/.44),False):
            self.member('joist',-wx,wx,.19,.255,a,a+.09)
        for a,b in _bond(-wx,wx,ceil(2*wx/.22),False):
            self.member('floor',a,b-.003,.255,base,-wz-.10,wz+.10)

        def roof(u):
            return self.h-pitch*abs(u)

        for s in (-1,1):
            for a,b in _bond(0,wx,ceil(wx/.21),False):
                for side in (-1,1):
                    l,r = sorted((side*a,side*b))
                    outline = [(l, wall_top), (r, wall_top)]
                    outline.extend((u, roof(u)-.19) for u in (r,l) if abs(u) < wx-1e-9)
                    self.mesh('gable', oriented_profile(outline, .10, 'x', 0, s*wz))
            self.roof_plane('shake', [(s*x,roof(x),-z),(s*x,roof(x),z),
                                      (0,self.h,z),(0,self.h,-z)], thickness=.04,
                            course=.24,piece=.25,rafter='rafter',spacing=.61,section=(.09,.16))

        # Granite heater beside the entry, historically vented without a flue.
        hx, hz = -wx+.61, -wz+.74
        self.member('hearth',hx-.46,hx+.46,base,base+.13,hz-.48,hz+.48)
        for i in range(4):
            y = base+.13+i*.17
            half = .35-i*.022
            for row in range(3):
                c = hz+(row-1)*2*half/3
                cuts = _bond(hx-half,hx+half,3,bool((i+row)%2))
                for a,b in cuts:
                    runs = ((a, min(b, hx-.10)), (max(a, hx+.10), b)) if i < 2 and row == 0 else ((a,b),)
                    for l,r in runs:
                        if r-l > .025:
                            self.member('stove_stone',l+.004,r-.004,y,y+.17,c-half/3,c+half/3,course=i)
        # Long raised sitting bench along the back wall.
        for a,b in _bond(-wx+.16,wx-.16,ceil((2*wx-.32)/1.6),False):
            for l in (a, b-.10):
                self.member('bench_leg',l,l+.10,base,1.08,wz-.69,wz-.16)
            for j in range(4):
                c = wz-.72+j*.15
                self.member('bench',a,b-.004,1.08,1.14,c,c+.138)
        return self.document(dict(log_courses=count, course_height=dy, wall_centres=(wx,wz),
                                  door_width=2*door, door_head=door_head, pitch=pitch))


def build_document(request):
    return SmokeSauna(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'softwood', 'granite'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('smokesauna_fitted_members', not bad and len(actual) == len(document.placements),
           'The sauna retains its fitted log corners, gable roof and interior fittings.',
           'A sauna member is missing, displaced, duplicated or changed.', bad)
