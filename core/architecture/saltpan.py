"""Cheshire-inspired open-pan saltworks with a continuous steam monitor."""
from collections import Counter
from math import ceil, hypot
import sys

from .historic import Voids, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('saltpan', '1.0.0', 'Cheshire Salt Pan House Architect')
PRODUCT = STYLE = 'cheshire-salt-pan-house'
VARIANTS = ('red-brick-and-slate', 'buff-brick-and-black-timber')
MONITORS = ('open-monitor', 'louvered-monitor')
KINDS = dict(floor='foundation', wall='wall', tie='beam', rafter='beam', post='column',
             roof='roof', boarding='wall', louver='trim', bench='wall', pan='trim')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(floor='limestone', wall='fired-clay-brick', roof='slate',
                  bench='fired-clay-brick', pan='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Brick open-pan hall with a raised steam-monitor roof.',
                       (10., 7., 21.), VARIANTS, KINDS.keys()-{'louver'},
                       lines={'steam-monitor': MONITORS},
                       size=dict(width=(8., 15.), height=(6., 10.), depth=(14., 36.)),
                       ratios={'height/width': (.52, .86), 'depth/width': (1.5, 3.4)})}
random_controls = controls_for(sys.modules[__name__])
ENTRY_WIDTH, ENTRY_HEIGHT = 1.52, 2.24


class SaltPan(Poem):
    module = sys.modules[__name__]
    SIZE = (6., 36.)

    def compose(self):
        buff = self.variant == VARIANTS[1]
        brick = (177, 148, 108, 255) if buff else (145, 73, 54, 255)
        timber = (47, 45, 41, 255) if buff else (91, 65, 48, 255)
        self.PALETTE = dict.fromkeys(('tie', 'rafter', 'post', 'boarding', 'louver'), timber)
        self.PALETTE.update(wall=brick, bench=brick, floor=(159, 149, 131, 255),
                            pan=(54, 60, 62, 255), roof=(74, 84, 93, 255) if buff else (49, 62, 75, 255))
        x, z = self.w/2, self.d/2
        eave, shoulder = .53*self.h, self.h*.77*self.vary('shoulder-height', .025)
        cap = self.h-.37
        wall_x, monitor = x-.28, .16*self.w
        bays = ceil(self.d/3.5)
        stations = [-z+self.d*i/bays for i in range(bays+1)]
        entry = Voids(.18)
        entry.rect(0., ENTRY_WIDTH, .18, ENTRY_HEIGHT, 'entry')
        lights = Voids(.18)
        for i,(a,b) in enumerate(zip(stations, stations[1:])):
            lights.rect((a+b)/2, .92, 1.25, 1.15, f'light-{i}')
        self.slab('floor', -wall_x,wall_x,-z,z,0.,.18)
        self.shell('wall', -wall_x,wall_x,-z,z,.18,eave,.34,
                   openings=dict(front=entry.specs, left=lights.specs, right=lights.specs))

        def slope(role, a, ya, b, yb, depth, za, zb, **meta):
            self.mesh(role, oriented_profile([(a,ya-depth),(b,yb-depth),(b,yb),(a,ya)],
                                             zb-za,'x',0.,(za+zb)/2), **meta)

        def courses(a,ya,b,yb,za,zb):
            n = ceil(hypot(b-a,yb-ya)/.76)
            for j in range(n):
                s,t = j/n,(j+1)/n
                slope('roof', a+(b-a)*s, ya+(yb-ya)*s, a+(b-a)*t, ya+(yb-ya)*t,
                      .075,za,zb)

        pitch = [(-x,eave+.09),(-monitor,shoulder),(monitor,shoulder),(x,eave+.09)]
        cap_pitch = [(-monitor-.32,cap),(0.,self.h),(monitor+.32,cap)]
        slopes = [pitch[:2],pitch[2:],cap_pitch[:2],cap_pitch[1:]]
        for i,(za,zb) in enumerate(zip(stations, stations[1:])):
            panels = ceil((zb-za)/1.75)
            for (a,ya),(b,yb) in slopes:
                for j in range(panels):
                    courses(a,ya,b,yb,za+(zb-za)*j/panels,za+(zb-za)*(j+1)/panels)
            if self.line('steam-monitor') == MONITORS[1]:
                for side in (-1,1):
                    cx = side*monitor
                    for row in range(4):
                        y = shoulder+(cap-.08-shoulder)*(row+.5)/4
                        slope('louver',cx-.17,y+side*.055,cx+.17,y-side*.055,
                              .045,za+.10,zb-.10,bay=i,side=side,row=row)

        for i,station in enumerate(stations):
            za = min(max(station-.10,-z),z-.20)
            zb = za+.20
            self.member('tie',-wall_x,wall_x,eave-.19,eave+.02,za,zb,frame=i)
            self.member('tie',-monitor,monitor,shoulder-.25,shoulder-.08,za,zb,frame=i)
            for side in (-1,1):
                cx = side*monitor
                self.member('post',cx-.09,cx+.09,shoulder-.23,cap+.015,za,zb,frame=i)
            for (a,ya),(b,yb) in slopes:
                slope('rafter', a,ya-.075,b,yb-.075,.17,za,zb,frame=i)

        # Boarded ends close the monitor; only the long faces exhaust steam.
        for za,zb in ((-z,-z+.075),(z-.075,z)):
            for bottom, contour in ((eave,pitch),(shoulder,cap_pitch)):
                for (a,ya),(b,yb) in zip(contour,contour[1:]):
                    n = ceil((b-a)/.26)
                    for j in range(n):
                        s,t = j/n,(j+1)/n
                        left,right = a+(b-a)*s,a+(b-a)*t
                        # Do not run the gable boarding out over the side eaves.
                        edge = wall_x if bottom == eave else monitor
                        left,right = max(left,-edge),min(right,edge)
                        if right <= left:
                            continue
                        skin = 0. if ya == yb else .075
                        yl = ya+(yb-ya)*(left-a)/(b-a)-skin
                        yr = ya+(yb-ya)*(right-a)/(b-a)-skin
                        self.mesh('boarding', oriented_profile([(left,bottom),(right,bottom),
                                  (right,yr),(left,yl)],zb-za,'x',0.,(za+zb)/2))

        # An open iron tray in each two-bay working zone, carried on brick benches.
        for a,b in zip(stations[::2], stations[2::2]+([stations[-1]] if bays%2 else [])):
            lo,hi = a+.68,b-.68
            half = .24*self.w
            for side in (-1,1):
                cx = side*(half-.27)
                self.run('bench','z',(lo+hi)/2,cx,hi-lo,.18,.95,.36)
                self.member('pan',side*half-.034,side*half+.034,.95,1.16,lo,hi)
            nx, nz = ceil(2*half/1.3), ceil((hi-lo)/1.3)
            for i in range(nx):
                left,right = -half+2*half*i/nx,-half+2*half*(i+1)/nx
                for start,end in ((lo,lo+.065),(hi-.065,hi)):
                    self.member('pan',left,right,.95,1.16,start,end)
                for j in range(nz):
                    self.member('pan',left,right,.95,1.005,lo+(hi-lo)*j/nz,lo+(hi-lo)*(j+1)/nz)
        return self.document(dict(structural_bays=bays, entry=[ENTRY_WIDTH,ENTRY_HEIGHT]))


def build_document(request):
    return SaltPan(request).compose()


def rule_checks(document, _form):
    house = SaltPan(document.request)
    bays = ceil(house.d/3.5)
    louvered = house.line('steam-monitor') == MONITORS[1]
    slats = [p for p in document.placements if p.role == 'louver']
    actual = Counter(tuple(p.parameters.get(k) for k in ('bay','side','row')) for p in slats)
    expected = Counter((i,s,r) for i in range(bays) for s in (-1,1) for r in range(4)) if louvered else Counter()
    yield ('steam_monitor', actual == expected, 'Both steam faces follow the selected vent pattern.',
           'Steam monitor has missing or unexpected slats.', [p.id for p in slats] if actual != expected else [])
