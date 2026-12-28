"""Southern Nias omo hada: a street gable above a braced timber undercroft."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('niashouse', '1.0.0', 'Southern Nias Omo Hada Architect')
PRODUCT = STYLE = 'south-nias-omo-hada'
SIZE = dict(width=(5., 8.), height=(7., 10.), depth=(7., 13.))
PROFILES = ('left-entry', 'right-entry')
VARIANTS = ('umber-timber-and-gold-thatch', 'silver-timber-and-aged-thatch')
KINDS = dict(pad='wall', post='post', brace='beam', sill='beam', joist='beam',
             floor='floor', siding='wall', stud='post', header='beam', screen='wall', gable='wall',
             stair='stair', rafter='beam', purlin='beam', thatch='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(pad='granite', thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Tall thatched street gable on a diagonally braced timber frame.',
                       (6.2, 8.4, 9.5), VARIANTS, KINDS, size=SIZE, lines={'entry': PROFILES})}
DECK, DOOR, HEAD = 1.45, .90, 1.86


class NiasHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 13.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        entry = verse(self.request)['entry']
        side = -1 if entry == PROFILES[0] else 1
        silver = self.variant == VARIANTS[1]
        wood = (119, 108, 91) if silver else (119, 73, 47)
        thatch = (105, 99, 76) if silver else (153, 120, 69)
        self.PALETTE = dict.fromkeys(KINDS, (*wood, 255))
        self.PALETTE.update(pad=(105, 101, 92, 255), screen=(158, 111, 68, 255))
        half, x, z = w/2, w/2-1.30, d/2-.52
        bays = ceil(2*z/(2.45*self.vary('frame-spacing', .12)))
        grid = [-z+2*z*i/bays for i in range(bays+1)]
        entry_bay = bays//2
        eave = 3.73
        knots = (0, x-.15, x, half)

        def roof(u):
            t = abs(u)/half
            return h-(h-eave)*t**.72

        def prism(role, points, a, b, axis='x', **tags):
            self.mesh(role, oriented_profile(points, b-a, axis, 0, (a+b)/2), **tags)

        def strip(role, a, b, lo, hi, drop, thick, **tags):
            prism(role, [(a, roof(a)-drop-thick), (b, roof(b)-drop-thick),
                         (b, roof(b)-drop), (a, roof(a)-drop)], lo, hi, **tags)

        for i, at in enumerate(grid):
            for u in (-x+.15, x-.15):
                self.member('pad', u-.18,u+.18,0,.18,at-.19,at+.19, frame=i)
                self.member('post', u-.11,u+.11,.18,DECK-.18,at-.11,at+.11, frame=i)
                self.member('stud', u-.075,u+.075,DECK,roof(u)-.17,at-.075,at+.075, frame=i)
            self.member('joist', -x,x,DECK-.18,DECK-.046,at-.08,at+.08, frame=i)
        for i, (a, b) in enumerate(zip(grid, grid[1:])):
            mid = (a+b)/2
            for flank in (-1, 1):
                u = flank*(x-.15)
                self.member('sill',u-.12,u+.12,DECK-.31,DECK-.16,a,b,bay=i)
                # Opposed braces sit in different planes and meet the same post pair.
                for direction in (-1, 1):
                    l, r = (a+.08,b-.08) if direction == 1 else (b-.08,a+.08)
                    offset = u+direction*.047
                    prism('brace', [(l,.23),(r,DECK-.26),(r,DECK-.14),(l,.35)],
                          offset-.041,offset+.041,'z',bay=i,flank=flank,direction=direction)
                door = i == entry_bay and flank == side
                runs = ((a,mid-DOOR/2),(mid+DOOR/2,b)) if door else ((a,b),)
                lo, hi = sorted((flank*x, flank*(x-.08)))
                for start, end in runs:
                    for j,k in _bond(start,end,ceil((end-start)/.20),False):
                        self.member('siding',lo,hi,DECK,eave-.18,j,k-.004,bay=i)
                for j,k in _bond(a,b,ceil((b-a)/.20),False):
                    self.member('siding',lo,hi,eave-.18,roof(x)-.17,j,k-.004,bay=i)
                if door:
                    self.member('header',lo,hi,DECK+HEAD,DECK+HEAD+.12,mid-DOOR/2,mid+DOOR/2)
                    self.member('siding',lo,hi,DECK+HEAD+.12,eave-.18,mid-DOOR/2,mid+DOOR/2)
            for l,r in _bond(-x,x,ceil(2*x/.23),False):
                self.member('floor',l,r-.004,DECK-.046,DECK,a,b,bay=i)

        for flank in (-1, 1):
            lo, hi = sorted((flank*z, flank*z-flank*.09))
            for a,b in ((-x,-.65),(-.65,.65),(.65,x)):
                screened = flank == -1 and a == -.65
                for l,r in _bond(a,b,ceil((b-a)/.19),False):
                    if screened:
                        self.member('siding',l,r-.004,DECK,DECK+.88,lo,hi)
                        self.member('screen',l+.03,l+.075,DECK+.88,eave-.18,lo,hi)
                    else:
                        self.member('siding',l,r-.004,DECK,eave-.18,lo,hi)
            for s in (-1, 1):
                for a,b in _bond(0,x,ceil(x/.19),False):
                    l,r = sorted((s*a,s*b))
                    prism('gable', [(l,eave-.18),(r,eave-.18),(r,roof(r)-.17),(l,roof(l)-.17)],lo,hi)

        mid = (grid[entry_bay]+grid[entry_bay+1])/2
        for j in range(7):
            a,b = sorted((side*(x+j*(half-x)/7),side*(x+(j+1)*(half-x)/7)))
            top = DECK*(7-j)/7
            self.member('stair',a,b,top-.095,top,mid-.48,mid+.48,step=j)
        for zrail in (mid-.39,mid+.39):
            a,b = side*x, side*half
            prism('stair', [(a,DECK-.28),(b,0),(b,.13),(a,DECK-.08)], zrail-.048,zrail+.048)

        for s in (-1, 1):
            cuts = sorted({0., *(stop for l,r in zip(knots,knots[1:])
                                 for _,stop in _bond(l,r,ceil((r-l)/.32),False))})
            for course, (a,b) in enumerate(zip(cuts,cuts[1:])):
                l,r = sorted((s*a,s*b))
                for i, pos in enumerate(grid):
                    strip('rafter',l,r,pos-.057,pos+.057,.17,.13,frame=i)
                u = (l+r)/2
                strip('purlin',u-.022,u+.022,-z,z,.10,.075,course=course)
                for lo,hi in _bond(-d/2,d/2,ceil(d/.66),bool(course%2)):
                    tone = self.pick(f'thatch-{self.counts["thatch"]}', (-8,-3,0,6))
                    self.PALETTE['thatch'] = (*(c+tone for c in thatch),255)
                    strip('thatch',l,r,lo,hi,0,.11,course=course,flank=s)
        return self.document(dict(entry=entry, bays=bays, entry_bay=entry_bay))


def build_document(request):
    return NiasHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    parts = document.placements
    meta = document.metadata['niashouse_rules']
    braces = [(p.parameters['bay'],p.parameters['flank'],p.parameters['direction'])
              for p in parts if p.role == 'brace']
    expected = [(i,s,k) for i in range(meta['bays']) for s in (-1,1) for k in (-1,1)]
    yield ('nias_opposed_braces', sorted(braces) == expected, 'Opposed braces seat each bay.',
           'A bay has missing or duplicated bracing.', [])
    heads = [p for p in parts if p.role == 'header']
    valid = False
    if len(heads) == 1:
        head = heads[0]
        x,y,z = head.position
        blocked = any(abs(p.position[0]-x) < .081 and
                      abs(p.position[2]-z) < (p.dimensions[2]+DOOR)/2-1e-8 and
                      p.position[1]-p.dimensions[1]/2 < DECK+HEAD-1e-8
                      for p in parts if p.role == 'siding')
        valid = (x < 0) == (meta['entry'] == PROFILES[0]) and not blocked and abs(head.dimensions[2]-DOOR) < 1e-8
    yield ('nias_clear_side_entry', valid, 'The side entry stays clear and standard-sized.',
           'The entry is missing, obstructed or off-plan.', [])
