"""Bahnar-inspired rông: raised village hall under a monumental thatched roof."""
from math import ceil, hypot
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('rong', '1.0.0', 'Bahnar Rông Communal Hall Architect')
PRODUCT = STYLE = 'bahnar-rong-communal-hall'
VARIANTS = ('gold-thatch-and-dark-timber', 'silver-thatch-and-red-timber')
RIDGES = ('straight-ridge', 'lifted-ridge-ends')
KINDS = dict(pad='foundation', post='column', sill='beam', deck='floor', screen='wall',
             lintel='beam', rafter='beam', splice='beam', purlin='beam', thatch='roof', ridge='roof',
             stair='stair', stringer='beam')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(pad='granite', thatch='thatch', ridge='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Raised timber communal hall with a high paired-rafter roof.',
                       (8., 13., 15.), VARIANTS, KINDS.keys() - {"splice"},
                       size=dict(width=(6., 12.), height=(9., 19.), depth=(10., 25.)),
                       ratios={'height/width': (1.35, 1.85)}, lines={'ridge-profile': RIDGES})}
random_controls = controls_for(sys.modules[__name__])
FLOOR, EAVE, DOOR, HEAD = 1.42, 4.16, 1.28, 3.62


class Rong(Poem):
    module = sys.modules[__name__]
    SIZE = (6., 25.)

    def rafter_runs(self):
        return ceil(hypot(self.w/2, self.h-EAVE)/14.)

    def compose(self):
        w, d = self.w/2, self.d/2
        x, z = w-.64, d-1.88
        bays = ceil(2*z/(2.8*self.vary('frame-pitch', .10)))
        stations = [-z+2*z*i/bays for i in range(bays+1)]
        silver = self.variant == VARIANTS[1]
        timber = (113, 62, 44, 255) if silver else (78, 52, 34, 255)
        grass = (155, 147, 116) if silver else (168, 128, 67)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(pad=(119, 115, 101, 255), screen=(167, 133, 83, 255),
                            deck=(145, 107, 68, 255), ridge=(*grass, 255), thatch=(*grass, 255))
        lifted = self.line('ridge-profile') == RIDGES[1]
        cap = .13

        def apex(t):
            return self.h-cap-(.64*(1-max(0., (abs(t)/d-.67)/.33)) if lifted else 0.)

        def roof_y(a, t):
            return apex(t)+(EAVE-apex(t))*abs(a)/w

        def strip(role, a, b, c, e, offset, thick, **tags):
            self.mesh(role, hull([(u, roof_y(u,v)-offset-f, v)
                                  for u in (a,b) for v in (c,e) for f in (0.,thick)]), **tags)

        for j, t in enumerate(stations):
            for sign in (-1, 1):
                a = sign*(x-.16)
                self.member('pad', a-.21, a+.21, 0., .22, t-.22, t+.22, station=j)
                self.member('post', a-.12, a+.12, .22, EAVE-.22, t-.12, t+.12, station=j)
                runs = self.rafter_runs()
                for k in range(runs):
                    l, r = sorted(sign*(w-.10)*n/runs for n in (k, k+1))
                    strip('rafter', l, r, t-.09, t+.09, .19, .19, station=j, side=sign, segment=k)
                    if k:
                        joint = sign*(w-.10)*k/runs
                        for face in (-1, 1):
                            c, e = sorted((t+face*.09, t+face*.145))
                            strip('splice', joint-.24, joint+.24, c, e, .19, .19,
                                  station=j, side=sign, joint=k)
            self.member('sill', -x, x, FLOOR-.30, FLOOR-.08, t-.10, t+.10, station=j)
        boards = ceil(2*x/.23)
        for j in range(boards):
            a, b = (-x+2*x*i/boards for i in (j,j+1))
            for bay, (c, e) in enumerate(zip(stations, stations[1:])):
                self.member('deck', a, b, FLOOR-.08, FLOOR, c, e, board=j, bay=bay)
        for j,(a,b) in enumerate(zip(stations,stations[1:])):
            for sign in (-1,1):
                l,r = sorted((sign*(x-.08), sign*x))
                n = ceil((b-a)/.20)
                for i in range(n):
                    self.member('screen',l,r,FLOOR,EAVE-.37,a+(b-a)*i/n,a+(b-a)*(i+1)/n,
                                bay=j, side=sign)
                self.member('lintel',l,r,EAVE-.37,EAVE-.23,a,b,bay=j,side=sign)
        for sign in (-1,1):
            a,b = sorted((sign*z,sign*(z-.08)))
            bands = [(-x,-DOOR/2,FLOOR),(DOOR/2,x,FLOOR),(-DOOR/2,DOOR/2,HEAD)] if sign<0 else [(-x,x,FLOOR)]
            for l,r,y in bands:
                n = ceil((r-l)/.20)
                for i in range(n):
                    self.member('screen',l+(r-l)*i/n,l+(r-l)*(i+1)/n,y,EAVE-.27,a,b,end=sign)
            # Board the triangular gable to the underside of the roofing.
            for side in (-1,1):
                n = ceil(x/.25)
                for i in range(n):
                    l,r = sorted((side*x*i/n,side*x*(i+1)/n))
                    self.mesh('screen', hull([(u,y,t) for u in (l,r) for t in (a,b)
                                              for y in (EAVE-.27,roof_y(u,t)-.19)]), end=sign)
        steps = 8
        for i in range(steps):
            a,b = -d+1.88*i/steps,-d+1.88*(i+1)/steps
            y = FLOOR*(i+1)/steps
            self.member('stair',-DOOR/2,DOOR/2,y-.075,y,a,b,tread=i)
        for s in (-1,1):
            self.mesh('stringer',hull([(s*.50+u,y,t) for u in (-.07,.07)
                                      for y,t in ((0.,-d),(.10,-d),(FLOOR-.07,-z),(FLOOR-.22,-z))]))
        courses = ceil(self.w/2*self.vary('thatch-gauge',1e-2)/.49)
        # Break rows at the lifted ridge's slope changes, not across them.
        cuts = [-d,-d*.67,d*.67,d] if lifted else [-d,d]
        for k,(a,b) in enumerate(zip(cuts,cuts[1:])):
            panels = ceil((b-a)/.82)
            for i in range(panels):
                c,e = a+(b-a)*i/panels,a+(b-a)*(i+1)/panels
                for sign in (-1,1):
                    for j in range(courses):
                        l,r = sorted((sign*w*j/courses,sign*w*(j+1)/courses))
                        shade = (7*j+3*i+5*k)%13-6
                        self.PALETTE['thatch'] = tuple(v+shade for v in grass)+(255,)
                        strip('thatch',l,r,c,e,.014*(j%2),.13,course=j,side=sign,panel=(k,i))
                self.mesh('ridge',hull([(u,apex(t)+y,t) for t in (c,e)
                                       for u,y in ((-.13,-.22),(0.,cap),(.13,-.22))]),panel=(k,i))
        runs = sorted(set(cuts + stations))
        for bay, (a, b) in enumerate(zip(runs, runs[1:])):
            for sign in (-1, 1):
                for j in range(1, courses):
                    xj = sign*w*j/courses
                    strip('purlin', xj-.038, xj+.038, a, b, .12, .09,
                          bay=bay, side=sign, course=j)
        return self.document(dict(frame_bays=bays, entrance=(DOOR, HEAD-FLOOR), deck_height=FLOOR))


def build_document(request):
    return Rong(request).compose()


def rule_checks(document, _form):
    ps = document.placements
    hall = Rong(document.request)
    bays = ceil((hall.d-3.76)/(2.8*hall.vary('frame-pitch', .10)))
    stations = {p.parameters['station'] for p in ps if p.role == 'post'}
    rafters = [(p.parameters['station'], p.parameters['side'], p.parameters['segment'])
               for p in ps if p.role == 'rafter']
    expected = [(i, s, k) for i in range(bays+1) for s in (-1, 1) for k in range(hall.rafter_runs())]
    yield ('paired_frames', stations == set(range(bays+1))
           and sum(p.role == 'post' for p in ps) == 2*(bays+1) and sorted(rafters) == expected,
        'Every longitudinal station has paired posts and rafters.', 'Incomplete timber frame.', [])
    front = [p for p in ps if p.role == 'screen' and p.parameters.get('end') == -1]
    clear = bool(front) and all(abs(p.position[0])-p.dimensions[0]/2 >= DOOR/2-1e-8
                               or p.position[1]-p.dimensions[1]/2 >= HEAD-1e-8 for p in front)
    yield ('front_portal', clear, 'The front screen leaves a fixed open doorway.',
           'Front screen missing or obstructing the doorway.', [])
