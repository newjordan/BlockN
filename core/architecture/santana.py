"""Santana, Madeira: boarded gables under a near-ground thatched A-frame."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('santana', '1.0.0', 'Madeiran Santana House Architect')
PRODUCT = STYLE = 'madeiran-santana-house'
SIZE = dict(width=(4.6, 6.2), height=(4.5, 5.8), depth=(4.8, 9.6))
PROFILES = ('single-shutter', 'paired-shutters')
VARIANTS = ('red-blue-golden-thatch', 'red-green-weathered-thatch')
KINDS = dict(plinth='foundation', sill='beam', rafter='beam', collar='beam',
             thatch='roof', board='wall', trim='beam', shutter='wall', loft='floor')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='basalt', thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Madeiran boarded A-frame with near-ground thatch.',
                       (5.4, 5.1, 6.4), VARIANTS, KINDS, size=SIZE,
                       lines={'gable': PROFILES})}
BASE, DOOR, HEAD = .22, .82, 1.83


class Santana(Composer):
    module = sys.modules[__name__]
    SIZE = (4.5, 9.6)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        profile = verse(self.request)['gable']
        blue = self.variant == VARIANTS[0]
        red = (149, 41, 38, 255)
        self.PALETTE = dict(plinth=(75, 72, 69, 255), board=(234, 228, 210, 255),
                            trim=red, shutter=(41, 83, 133, 255) if blue else (36, 94, 70, 255))
        x, z = w/2, d/2-.28
        eave = .49*self.vary('skirt-height', .14)
        slope = (h-eave)/x
        foot = x-.22

        def roof(u):
            return h-slope*abs(u)

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def slope_piece(role, l, r, a, b, drop, thick, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            prism(role, [(l,yl-thick),(r,yr-thick),(r,yr),(l,yl)], a,b,**tags)

        self.slab('plinth', -foot,foot,-z,z,0,BASE,module=.43)
        for l,r in ((-foot,-foot+.15),(foot-.15,foot)):
            self.member('sill',l,r,BASE,roof(foot)-.39,-z,z)
        bays = ceil(2*z/(.78*self.vary('frame-pitch', .1)))
        loft_y = BASE+HEAD+.22
        loft_x = (h-loft_y-.42)/slope
        for i in range(bays+1):
            c = -z+2*z*i/bays
            for l,r in ((-foot,0),(0,foot)):
                slope_piece('rafter',l,r,c-.055,c+.055,.19,.21,frame=i)
            self.member('collar',-loft_x,loft_x,loft_y-.12,loft_y,c-.055,c+.055,frame=i)
        self.slab('loft',-loft_x,loft_x,-z,z-.85,loft_y,loft_y+.055,module=.23)

        windows = [(0., h-.96)] if profile == PROFILES[0] else [(-.58,1.36),(.58,1.36)]
        for end in (-1,1):
            face = end*z
            a,b = sorted((face, face-end*.072))
            openings = [(-DOOR/2,DOOR/2,BASE,BASE+HEAD)] if end == 1 else []
            if end == 1:
                openings += [(u-.16,u+.16,y-.19,y+.19) for u,y in windows]
            # Split the vertical boards at every opening jamb before cutting their raked tops.
            cuts = sorted({-foot,0.,foot, *(u for l,r,_,_ in openings for u in (l,r))})
            for left,right in zip(cuts,cuts[1:]):
                holes = sorted((lo,hi) for l,r,lo,hi in openings if l <= left and right <= r)
                runs = zip([BASE]+[hi for _,hi in holes], [lo for lo,_ in holes]+[h])
                for low,high in runs:
                    for l,r in _bond(left,right,ceil((right-left)/.17),False):
                        r -= .003
                        limit = (h-.30-low)/slope
                        l,r = max(l,-limit),min(r,limit)
                        if r-l < .001 or high <= low:
                            continue
                        top = [(u,min(high,roof(u)-.30)) for u in (r,l)]
                        kink = (h-.30-high)/slope
                        for u in (kink,-kink):
                            if kink > 0 and l < u < r:
                                top.insert(1,(u,high))
                        prism('board',list(dict.fromkeys([(l,low),(r,low),*top])),a,b,end=end)
            for l,r in ((-foot,0),(0,foot)):
                slope_piece('trim',l,r,face-.04,face+.04,.19,.19,end=end)
            if end == 1:
                for j,(l,r,lo,hi) in enumerate(openings):
                    for u,v in ((l-.043,l),(r,r+.043)):
                        self.member('trim',u,v,lo,hi,face,face+.035,opening=j)
                    self.member('trim',l-.043,r+.043,hi,hi+.045,face,face+.035,opening=j)
                    if j > 0:
                        for u,v in _bond(l,r,4,False):
                            self.member('shutter',u,v-.004,lo,hi,face-.025,face+.025,opening=j)

        courses = ceil(x/.24)
        for side in (-1,1):
            for i in range(courses):
                l,r = sorted((side*x*i/courses, side*x*min(1,(i+1.16)/courses)))
                for a,b in _bond(-d/2,d/2,ceil(d/.53),bool(i%2)):
                    tone = self.pick(f'thatch-{self.counts["thatch"]}', (-12,-6,0,5,11))
                    straw = (165,126,69) if blue else (125,108,78)
                    self.PALETTE['thatch'] = tuple(c+tone for c in straw)+(255,)
                    slope_piece('thatch',l,r,a,b,0 if i == 0 else .024,.19,side=side,course=i)
        return self.document(dict(gable=profile, frame_bays=bays))


def build_document(request):
    return Santana(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    parts = document.placements
    frames = {}
    for p in parts:
        if p.role in ('collar','rafter'):
            frames.setdefault(p.parameters['frame'], []).append(p.role)
    depth = Santana(document.request).d
    centers = sorted(p.position[2] for p in parts if p.role == 'collar')
    supported = (len(centers) > 1 and abs(centers[0]+depth/2-.28) < 1e-7
                 and abs(centers[-1]-depth/2+.28) < 1e-7
                 and all(b-a <= .86 for a,b in zip(centers,centers[1:]))
                 and all(sorted(roles) == ['collar','rafter','rafter'] for roles in frames.values()))
    yield ('santana_paired_frames',supported,'Paired rafters and collars span the plan.',
           'A frame is incomplete or exceeds the frame pitch.',[])
    blocked = [p.id for p in parts if p.role == 'board' and p.parameters['end'] == 1
               and abs(p.position[0]) < (p.dimensions[0]+DOOR)/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < BASE+HEAD-1e-7]
    yield ('santana_clear_entry',not blocked,'The boarded gable leaves the entry clear.',
           'Gable boards obstruct the entry.',blocked)
