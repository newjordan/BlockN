"""Ifugao bale: a raised timber room with rat guards and a steep four-sided roof."""
from math import ceil, cos, hypot, sin, tau
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('ifugao', '1.0.0', 'Ifugao Raised Bale Architect')
PRODUCT = STYLE = 'ifugao-raised-bale'
ROOFS = ('pyramidal', 'short-ridge')
VARIANTS = ('dark-hardwood-and-gold-grass', 'silver-timber-and-weathered-grass')
KINDS = dict(post='column', guard='ornament', bearer='beam', joist='beam',
             deck='floor', plank='wall', jamb='beam', header='beam', plate='beam',
             ladder_rail='beam', rung='stair', hip='beam', rafter='beam',
             lath='beam', thatch='roof', crest='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(thatch='thatch', crest='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Four raised posts, rat guards and a steep grass roof.',
                       (4.8, 6.2, 5.4), VARIANTS, KINDS, lines={'roof': ROOFS},
                       size=dict(width=(3.8, 6.), height=(5.6, 7.5), depth=(4.2, 6.8)),
                       ratios={'depth/width': (1., 1.35)})}
random_controls = controls_for(sys.modules[__name__])
DOOR = (.76, 1.26)


def spans(a, b, pitch):
    return _bond(a, b, max(1, ceil((b-a)/pitch)), False)


class Bale(Poem):
    module = sys.modules[__name__]
    SIZE = (3.8, 7.5)

    def layout(self):
        floor = 1.48*self.vary('raised-floor', .08)
        return self.w/2-.56, self.d/2-.65, floor, floor+1.47

    def compose(self):
        silver = self.variant == VARIANTS[1]
        wood = (126, 117, 102, 255) if silver else (88, 58, 38, 255)
        grass = (139, 130, 108) if silver else (171, 136, 78)
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(guard=(96, 79, 63, 255), crest=(*grass, 255), thatch=(*grass, 255))
        x, z, floor, eave = self.layout()
        wall = eave+.13
        half, entry_height = DOOR[0]/2, DOOR[1]
        for side, u in enumerate((-x+.24, x-.24)):
            for end, v in enumerate((-z+.24, z-.24)):
                self.member('post', u-.115, u+.115, 0, floor-.21, v-.115, v+.115,
                            corner=[side, end])
                self.mesh('guard', hull([(u+.275*cos(k*tau/24), floor+dy, v+.275*sin(k*tau/24))
                                         for k in range(24) for dy in (-.39, -.33)]), corner=[side, end])
            self.member('bearer', u-.107, u+.107, floor-.29, floor-.12, -z, z)
        for l, r in spans(-z, z, .51):
            v = (l+r)/2
            self.member('joist', -x, x, floor-.14, floor-.038, v-.04, v+.04)
        for l, r in spans(-x, x, .24):
            self.member('deck', l, r, floor-.045, floor, -z, z)

        for face, end, fixed, runs in (
            ('front', True, -z, [(-x,-half), (half,x)]),
            ('rear', True, z-.065, [(-x,x)]),
            ('left', False, -x, [(-z+.065,z-.065)]),
            ('right', False, x-.065, [(-z+.065,z-.065)]),
        ):
            def panel(role, l, r, low, high, thickness=.065):
                if end:
                    self.member(role, l, r, low, high, fixed, fixed+thickness, face=face)
                else:
                    self.member(role, fixed, fixed+thickness, low, high, l, r, face=face)

            for l, r in runs:
                for i, (a, b) in enumerate(spans(l, r, .25)):
                    panel('plank', a, b, floor, wall)
                    shade = (-8, 4, 0, 8, -4)[i%5]
                    self.placements[-1].material = tuple(c+shade for c in wood[:3])+(255,)
            if face == 'front':
                panel('header', -half-.075, half+.075, floor+entry_height, wall, .10)
                for a, b in ((-half-.075,-half), (half,half+.075)):
                    panel('jamb', a, b, floor, floor+entry_height, .10)
            for a, b in spans(runs[0][0], runs[-1][1], 2.4):
                panel('plate', a, b, wall, wall+.09, .12)

        # A removable leaning ladder reaches the raised floor without an enclosed ground storey.
        foot, head = -self.d/2+.05, -z+.02
        for u in (-.33, .33):
            self.mesh('ladder_rail', hull([(p,y,v+d) for p in (u-.045,u+.045)
                       for y,v in ((0,foot),(floor,head)) for d in (-.045,.045)]))
        steps = ceil(floor/.26)
        for k in range(1, steps):
            t = k/steps
            y, v = floor*t, foot+(head-foot)*t
            self.member('rung', -.33, .33, y-.027, y+.027, v-.047, v+.047, step=k)

        a, b = self.w/2, self.d/2
        ridge = .095 if self.line('roof') == ROOFS[0] else .23*b*self.vary('ridge-run', .14)
        rim = [(-a,-b), (a,-b), (a,b), (-a,b)]
        crown = [(-.065,-ridge), (.065,-ridge), (.065,ridge), (-.065,ridge)]
        for i, (p, q) in enumerate(zip(rim, rim[1:]+rim[:1])):
            peak_a, peak_b = crown[i], crown[(i+1)%4]
            width = self.w if i%2 == 0 else self.d
            end_width = .13 if i%2 == 0 else 2*ridge

            def point(u, t, drop):
                X, Z = ((P+(Q-P)*u)*(1-t)+(R+(S-R)*u)*t for P,Q,R,S in zip(p,q,peak_a,peak_b))
                return X, eave+(self.h-eave)*t-drop, Z

            def strip(role, l, r, low, high, upper, lower, **tags):
                self.mesh(role, hull([point(u,t,drop) for u in (l,r) for t in (low,high)
                                      for drop in (upper,lower)]), slope=i, **tags)

            strip('hip', 0, .096/width, .02, 1, .15, .28)
            frames = ceil(width/.59)
            for k in range(1, frames):
                mid = k/frames
                strip('rafter', mid-.043/width, mid+.043/width, .02, 1, .14, .24)
            run = b-ridge if i%2 == 0 else a-.065
            length = hypot(self.h-eave, run)
            laths = ceil(length/.44)
            for k in range(laths):
                t = (k+.28)/laths
                for l, r in spans(0, 1, 2./(width*(1-t)+end_width*t)):
                    strip('lath', l, r, t, t+.06/length, .108, .165)
            courses = ceil(length/.265)
            for k in range(courses):
                t = k/courses
                n = ceil((width*(1-t)+end_width*t)/.48)
                for j, (l, r) in enumerate(_bond(0, 1, n, k%2)):
                    strip('thatch', l, r, t, min(1,(k+1.26)/courses), .009, .133, course=k)
                    shade = (-12, 2, -4, 9, 0, 5)[(3*k+7*j+i+self.request.seed)%6]
                    self.placements[-1].material = tuple(c+shade for c in grass)+(255,)
        self.slab('crest', -.065,.065,-ridge,ridge,self.h-.133,self.h,module=.40)
        return self.document(dict(raised_floor=floor, doorway=list(DOOR), ridge_length=2*ridge))


def build_document(request):
    return Bale(request).compose()


def rule_checks(document, _form):
    house = Bale(document.request)
    _, _, floor, _ = house.layout()
    posts = [p for p in document.placements if p.role == 'post']
    guards = [p for p in document.placements if p.role == 'guard']
    supports = len(posts) == len(guards) == 4 and all(
        sum(abs(g.position[0]-p.position[0])+abs(g.position[2]-p.position[2]) < 1e-6
            and max(p.dimensions[0], p.dimensions[2]) < min(g.dimensions[0], g.dimensions[2])
            and g.position[1]+g.dimensions[1]/2 < floor-.29 for g in guards) == 1 for p in posts)
    yield ('rat_guards', supports, 'Each post has a projecting rat guard below its bearer.',
           'Post and rat guard layouts do not match.', [p.id for p in posts+guards] if not supports else [])
    blocked = [p.id for p in document.placements if p.parameters.get('face') == 'front'
               and abs(p.position[0]) < (p.dimensions[0]+DOOR[0])/2-1e-6
               and p.position[1]-p.dimensions[1]/2 < floor+DOOR[1]-1e-6
               and p.position[1]+p.dimensions[1]/2 > floor+1e-6]
    yield ('clear_entry', not blocked, 'Ladder reaches a clear opening in the raised room.',
           'Timber obstructs the entry.', blocked)
