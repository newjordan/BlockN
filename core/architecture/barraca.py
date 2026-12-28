"""Valencian huerta barraca: limewashed earth under a steep thatched gable."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('barraca', '1.0.0', 'Valencian Huerta Barraca Architect')
PRODUCT = STYLE = 'valencian-huerta-barraca'
SIZE = dict(width=(4.2, 5.4), height=(6., 7.2), depth=(6., 12.))
PROFILES = ('left-entry', 'right-entry')
VARIANTS = ('indigo-limewash', 'ochre-limewash')
KINDS = dict(floor='floor', wall='wall', plinth='wall', gable='wall',
             plate='beam', tie='beam', rafter='beam', thatch='roof', cross='ornament',
             jamb='post', lintel='beam', shutter='wall')
DEFAULT_SUBSTANCE = 'mud-brick'
SUBSTANCES = dict(floor='terracotta', thatch='thatch',
                  **dict.fromkeys(('plate', 'tie', 'rafter', 'cross', 'jamb', 'lintel', 'shutter'), 'softwood'))
FORMS = {PRODUCT: form(PRODUCT, 'Steep thatched Valencian farm dwelling with a gable entry.',
                       (4.8, 6.5, 8.5), VARIANTS, KINDS, size=SIZE,
                       lines={'facade': PROFILES})}
DOOR, HEAD, FLOOR = .92, 1.95, .075


class Barraca(Composer):
    module = sys.modules[__name__]
    SIZE = (4.2, 12.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        profile = verse(self.request)['facade']
        door = (-1 if profile == PROFILES[0] else 1) * .78 * self.vary('entry-offset', .15)
        sill_band = .49*self.vary('plinth-height', .14)
        indigo = self.variant == VARIANTS[0]
        trim = (52, 83, 119, 255) if indigo else (159, 98, 43, 255)
        timber = (82, 57, 37, 255)
        self.PALETTE = dict(wall=(236, 229, 210, 255), gable=(242, 233, 213, 255),
                            plinth=trim, shutter=trim, floor=(155, 94, 67, 255),
                            **dict.fromkeys(('jamb', 'lintel', 'plate', 'tie', 'rafter', 'cross'), timber))
        x, z = w/2-.25, d/2-.26
        ridge = h-.32
        eave = 2.22*self.vary('eave', .035)

        def roof(u):
            return ridge-(ridge-eave)*abs(u)/(w/2)

        shoulder = roof(x)-.25

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def slope_member(role, l, r, a, b, drop, thickness, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            prism(role, [(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)], a,b,**tags)

        def pier(l, r, a, b, bottom, top):
            for role, low, high in (('plinth',bottom,min(sill_band,top)),
                                    ('wall',max(bottom,sill_band),top)):
                if high <= low:
                    continue
                for i,(y0,y1) in enumerate(_bond(low,high,ceil((high-low)/.19),False)):
                    if r-l > b-a:
                        for u,v in _bond(l,r,ceil((r-l)/.40),bool(i%2)):
                            self.member(role,u,v,y0,y1,a,b)
                    else:
                        for u,v in _bond(a,b,ceil((b-a)/.40),bool(i%2)):
                            self.member(role,l,r,y0,y1,u,v)

        for i,(a,b) in enumerate(_bond(-z,z,ceil(2*z/.41),False)):
            for l,r in _bond(-x,x,ceil(2*x/.41),bool(i%2)):
                self.member('floor',l,r-.003,0,FLOOR,a,b-.003)
        for l,r in ((-x,-x+.22),(x-.22,x)):
            pier(l,r,-z,z,FLOOR,shoulder)
            self.member('plate',l,r,shoulder,shoulder+.12,-z,z)

        for end in (-1,1):
            a,b = sorted((end*z,end*(z-.22)))
            openings = sorted([(door-DOOR/2-.09,door+DOOR/2+.09,FLOOR,FLOOR+HEAD+.11),
                               (-door-.29,-door+.29,1.24,1.91)]) if end == 1 else [(-.30,.30,1.44,2.02)]
            cursor = -x+.22
            for l,r,low,high in openings:
                pier(cursor,l,a,b,FLOOR,shoulder)
                if low > FLOOR:
                    pier(l,r,a,b,FLOOR,low)
                    face = end*(z+.012)
                    self.member('shutter',l,r,low-.035,low+.035,face-.05,face+.04)
                    for v,t in _bond(l+.025,r-.025,5,False):
                        self.member('shutter',v,t-.008,low+.025,high-.025,face-.032,face+.032)
                pier(l,r,a,b,high,shoulder)
                cursor = r
            pier(cursor,x-.22,a,b,FLOOR,shoulder)
            peak = ridge-.25
            for i,(y0,y1) in enumerate(_bond(shoulder,peak,ceil((peak-shoulder)/.19),False)):
                span = x*(peak-y0)/(peak-shoulder)
                ratio = (peak-y1)/(peak-y0)
                for l,r in _bond(-span,span,ceil(2*span/.40),bool(i%2)):
                    top = [(0,y1)] if ratio == 0 else [(r*ratio,y1),(l*ratio,y1)]
                    prism('gable',[(l,y0),(r,y0),*top],a,b,end=end,course=i)
            # Small timber ridge crosses mark the two gable ends.
            c = end*(d/2-.067)
            self.member('cross',-.035,.035,ridge-.12,h,c-.033,c+.033,end=end)
            self.member('cross',-.19,.19,h-.20,h-.135,c-.035,c+.035,end=end)

        for u,v in ((door-DOOR/2-.09,door-DOOR/2),(door+DOOR/2,door+DOOR/2+.09)):
            self.member('jamb',u,v,FLOOR,FLOOR+HEAD,z-.24,z+.035)
        self.member('lintel',door-DOOR/2-.09,door+DOOR/2+.09,FLOOR+HEAD,FLOOR+HEAD+.11,z-.24,z+.035)

        bays = ceil(2*z/(.72*self.vary('rafter-spacing', .12)))
        for i in range(bays+1):
            at = -z+2*z*i/bays
            self.member('tie',-x,x,shoulder+.06,shoulder+.21,at-.06,at+.06,frame=i)
            for l,r in ((-w/2+.055,0),(0,w/2-.055)):
                slope_member('rafter',l,r,at-.037,at+.037,.14,.115,frame=i)
        for side in (-1,1):
            count = ceil(w/2/.25)
            for i in range(count):
                # Overlap each exposed lower course with the next course upslope.
                l,r = sorted((side*w/2*i/count,side*w/2*min(1,(i+1.20)/count)))
                for a,b in _bond(-d/2,d/2,ceil(d/.55),bool(i%2)):
                    tone = self.pick(f'thatch-{self.counts["thatch"]}', (0,-8,5,10))
                    straw = (160,125,70) if indigo else (138,109,68)
                    self.PALETTE['thatch'] = tuple(c+tone for c in straw)+(255,)
                    slope_member('thatch',l,r,a,b,0 if i == 0 else .018,.165,course=i,side=side)
        return self.document(dict(facade=profile, rafter_bays=bays))


def build_document(request):
    return Barraca(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    parts = document.placements
    lintels = [p for p in parts if p.role == 'lintel']
    blocked = []
    for head in lintels:
        x, _, z = head.position
        blocked.extend(p.id for p in parts if p.role in ('wall', 'plinth', 'jamb', 'shutter') and
                       abs(p.position[0]-x) < (p.dimensions[0]+DOOR)/2-1e-6 and
                       abs(p.position[2]-z) < (p.dimensions[2]+head.dimensions[2])/2-1e-6 and
                       p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-6)
    yield ('clear_gable_entry', len(lintels) == 1 and not blocked,
           'One full-height gable entry is clear.', 'The gable entry is missing or obstructed.', blocked)
    frames = {}
    for p in parts:
        if p.role in ('tie','rafter'):
            frames.setdefault(p.parameters['frame'], []).append(p.role)
    bad = [i for i, roles in frames.items() if sorted(roles) != ['rafter','rafter','tie']]
    yield ('paired_roof_frames', len(frames) >= 2 and not bad,
           'Each roof frame has two rafters and a tie.', 'A paired roof frame is missing members.', bad)
