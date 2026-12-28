"""Iban longhouse interpretation: family rooms behind a continuous ruai."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('longhouse', '1.0.0', 'Iban Ruai Longhouse Architect')
PRODUCT = STYLE = 'iban-ruai-longhouse'
SIZE = dict(width=(6., 9.), height=(5., 7.5), depth=(8., 22.))
PROFILES = ('open-ruai', 'railed-ruai')
VARIANTS = ('russet-timber-and-thatch', 'silver-timber-and-aged-thatch')
KINDS = dict(post='post', girder='beam', joist='beam', deck='floor', stud='post',
             siding='wall', partition='wall', gable='wall', header='beam',
             stair='stair', rail='beam', rafter='beam', thatch='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Raised Iban longhouse with a shared longitudinal gallery.',
                       (7.2, 6., 14.), VARIANTS, KINDS.keys()-{'rail'}, size=SIZE,
                       lines={'gallery': PROFILES})}
FLOOR, CLEAR, HEAD = 1.24, .88, 1.90


class Longhouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 22.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        gallery = verse(self.request)['gallery']
        silver = self.variant == VARIANTS[1]
        timber = (125, 123, 106) if silver else (118, 68, 42)
        self.PALETTE = dict.fromkeys(KINDS, timber+(255,))
        self.PALETTE.update(post=(73, 65, 52, 255), deck=(142, 115, 83, 255))
        x, z = w/2-.36, d/2-1.36
        # Keep a full circulation strip as the enclosed rooms grow wider.
        divider = -x+2.05
        bays = ceil(2*z/(3.1*self.vary('family-bay', .12)))
        grid = [-z+2*z*i/bays for i in range(bays+1)]
        rise = min(w*.24*self.vary('roof-rise', .13), h-FLOOR-HEAD-.42)
        slope = rise/(w/2)

        def roof(u):
            return h-slope*abs(u)

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def roof_strip(role, l, r, a, b, drop, thick, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            prism(role, [(l,yl-thick),(r,yr-thick),(r,yr),(l,yl)], a,b,**tags)

        eave = roof(x)-.21
        def boards(role, l, r, a, b, low, high, axis, **tags):
            lo, hi = (a,b) if axis == 'z' else (l,r)
            for start, end in _bond(lo,hi,ceil((hi-lo)/.23),False):
                tone = self.pick(f'board-{self.counts[role]}', (-10, 0, 12, 6))
                self.PALETTE[role] = tuple(c+tone for c in timber)+(255,)
                if axis == 'z':
                    self.member(role,l,r,low,high,start,end-.006,**tags)
                else:
                    self.member(role,start,end-.006,low,high,a,b,**tags)

        for i,t in enumerate(grid):
            for u in (-x+.1, divider, x-.1):
                self.member('post',u-.10,u+.10,0,FLOOR-.18,t-.10,t+.10,frame=i)
            for u, top in ((-x+.1,roof(-x+.1)-.10), (divider,roof(divider)-.10), (x-.1,roof(x-.1)-.10)):
                self.member('stud',u-.075,u+.075,FLOOR,top,t-.075,t+.075,frame=i)
            a,b = t-.075,t+.075
            if i in (0,bays):
                boards('siding',divider,x,a,b,FLOOR,eave,'x',end=i)
                for l,r in ((divider,0),(0,x)) if divider < 0 else ((divider,x),):
                    for u, v in _bond(l, r, ceil((r-l)/.23), False):
                        prism('gable', [(u,eave),(v,eave),(v,roof(v)-.20),(u,roof(u)-.20)], a,b,end=i)
            else:
                boards('partition',divider+.055,x-.09,t-.045,t+.045,FLOOR,eave,'x',frame=i)
        for i,(a,b) in enumerate(zip(grid,grid[1:])):
            for u in (-x+.1,divider,x-.1):
                self.member('girder',u-.10,u+.10,FLOOR-.22,FLOOR-.11,a-.10,b+.10,bay=i)
            n = ceil((b-a)/.55)
            for j in range(n+1):
                if i and j == 0:
                    continue
                at = a+(b-a)*j/n
                self.member('joist',-x,x,FLOOR-.12,FLOOR-.045,at-.045,at+.045,bay=i)
                for side in (-1,1):
                    l,r = sorted((0,side*w/2))
                    roof_strip('rafter',l,r,at-.04,at+.04,.095,.14,bay=i)
            for l,r in _bond(-x,x,ceil(2*x/.22),False):
                self.member('deck',l,r-.005,FLOOR-.045,FLOOR,a-.045,b+.045,bay=i)
            boards('siding',x-.09,x,a,b,FLOOR,eave,'z',bay=i)
            mid = (a+b)/2
            for start,end in ((a,mid-CLEAR/2),(mid+CLEAR/2,b)):
                boards('siding',divider-.05,divider+.05,start,end,FLOOR,eave,'z',bay=i)
            self.member('header',divider-.07,divider+.07,FLOOR+HEAD,FLOOR+HEAD+.13,
                        mid-CLEAR/2-.08,mid+CLEAR/2+.08,bay=i)
            boards('siding',divider-.05,divider+.05,mid-CLEAR/2,mid+CLEAR/2,
                   FLOOR+HEAD+.13,eave,'z',bay=i)
            if gallery == PROFILES[1]:
                for y in (FLOOR+.46,FLOOR+.91):
                    self.member('rail',-x+.055,-x+.145,y-.045,y+.045,a,b,bay=i)
        # End stairs land in the shared gallery, not inside a family room.
        for end in (-1,1):
            for j in range(7):
                near = z+.02+j*.19
                a,b = sorted((end*near,end*(near+.20)))
                top = FLOOR*(7-j)/7
                self.member('stair',-x+.30,-x+1.24,top-.10,top,a,b,end=end,step=j)
            for u in (-x+.33,-x+1.21):
                # Extrude the stringers in plan X along the stair flight.
                pts = [(end*z,FLOOR-.23),(end*(z+1.36),0),
                       (end*(z+1.36),.12),(end*z,FLOOR-.065)]
                if end > 0:
                    pts.reverse()
                self.mesh('stair',oriented_profile(pts,.09,'z',0,u),end=end)
        for side in (-1,1):
            count = ceil(w/2/.34)
            for i in range(count):
                l,r = sorted((side*w/2*i/count,side*w/2*min(1,(i+1.18)/count)))
                for a,b in _bond(-d/2,d/2,ceil(d/.66),bool(i%2)):
                    tone = self.pick(f'thatch-{self.counts["thatch"]}', (0,-9,6,12))
                    self.PALETTE['thatch'] = tuple(c+tone for c in ((112,100,75) if silver else (155,117,62)))+(255,)
                    roof_strip('thatch',l,r,a,b,0 if i == 0 else .018,.13,course=i,side=side)
        return self.document(dict(family_bays=bays, gallery=gallery))


def build_document(request):
    return Longhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    parts = document.placements
    divider = -Longhouse(document.request).w/2+.36+2.05
    headers = [p for p in parts if p.role == 'header']
    walls = [p for p in parts if p.role in ('siding', 'partition', 'stud') and
             abs(p.position[0]-divider) <= p.dimensions[0]/2+1e-6]
    blocked = [head.id for head in headers if any(
        abs(p.position[2]-head.position[2]) < (p.dimensions[2]+CLEAR)/2-1e-6
        and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-6 for p in walls)]
    frames = sorted({p.position[2] for p in parts if p.role == 'post'})
    targets = [(a+b)/2 for a,b in zip(frames,frames[1:])]
    entries = sorted(p.position[2] for p in headers)
    complete = bool(targets) and len(entries) == len(targets) and all(
        abs(a-b) < 1e-6 for a,b in zip(entries, targets))
    yield ('family_entries', complete and not blocked, 'Family entries open into the ruai.',
           'A family entry is missing or obstructed.', blocked)
    intrusions = [p.id for p in parts if p.role in ('partition','siding') and
                  p.position[0]-p.dimensions[0]/2 < divider-.10]
    yield ('continuous_ruai', not intrusions, 'Room walls leave the gallery continuous.',
           'A room wall crosses into the gallery.', intrusions)
