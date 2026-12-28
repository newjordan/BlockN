"""Yucatec Maya-inspired dwelling: rounded ends, pole walls and a palm hip."""
from math import ceil, cos, pi, sin
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('mayahouse', '1.0.0', 'Yucatec Maya Oval House Architect')
PRODUCT = STYLE = 'yucatec-maya-oval-house'
VARIANTS = ('lime-and-gold-palm', 'ochre-and-silver-palm')
PROFILES = ('straight-hip', 'swept-hip')
KINDS = dict(footing='foundation', floor='floor', pole='column', render='wall',
             plate='beam', lintel='beam', rafter='beam', ridge='beam', palm='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(footing='limestone', floor='earth-fill', render='lime-plaster', palm='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Capsule-plan pole house with a palm-thatched hipped roof.',
                       (5.8, 5.4, 10.2), VARIANTS, KINDS,
                       size=dict(width=(4.8, 6.8), height=(4.6, 6.5), depth=(8., 14.)),
                       ratios={'depth/width': (1.5, 2.4)}, lines={'roof-profile': PROFILES})}
random_controls = controls_for(sys.modules[__name__])
SILL, ENTRY, HEAD = .18, 1.08, 1.98


def point(station, radius, y):
    x, z, center = station
    return (x*radius, y, center+z*radius)


def strip(a, b, lower, upper):
    return hull([point(s, r, y) for s in (a, b) for r, y in (*lower, *upper)])


class OvalHouse(Poem):
    module = sys.modules[__name__]
    SIZE = (4.6, 14.)

    def layout(self):
        r = self.w/2
        spine = (self.d-self.w)/2
        gap = ENTRY/2
        pitch = .45*self.vary('pole-spacing', .08)
        end_bays = 2*ceil(pi*r/(2*pitch))
        breaks = [-spine, -gap, gap, spine]
        side = []
        for a, b in zip(breaks, breaks[1:]):
            n = 1 if a == -gap else ceil((b-a)/pitch)
            side.extend(a+(b-a)*i/n for i in range(n))
        side.append(spine)
        return r, spine, side, end_bays

    def compose(self):
        r, spine, side, n = self.layout()
        wall = r-.50
        eave = 2.48
        sweep = self.line('roof-profile') == PROFILES[1]
        steps = ceil(((self.h-eave)**2+r*r)**.5/.37)
        rings = []
        for k in range(steps+1):
            t = k/steps
            rise = t if not sweep else t*(.65+.35*t)
            rings.append((max(.045,r*(1-t)), eave+(self.h-eave)*rise))
        for (r0,y0),(r1,y1) in zip(rings,rings[1:]):
            if r1 <= wall <= r0:
                bearing = y0+(y1-y0)*(r0-wall)/(r0-r1)-.14
                break

        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (88, 59, 39, 255))
        self.PALETTE.update(footing=(148, 139, 121, 255), floor=(151, 117, 80, 255),
                            render=(192, 137, 81, 255) if dark else (230, 218, 190, 255),
                            palm=(138, 126, 104, 255) if dark else (176, 139, 76, 255))
        front = [(cos(pi*i/n), -sin(pi*i/n), -spine) for i in range(n+1)]
        back = [(-cos(pi*i/n), sin(pi*i/n), spine) for i in range(n+1)]
        # Use exact tangent and cardinal coordinates at the ends of each quadrant.
        def snap(station):
            x,z,c = station
            return round(x, 12), round(z, 12), c
        front, back = [list(map(snap, arc)) for arc in (front, back)]
        left = [(-1.,0.,z) for z in side]
        right = [(1.,0.,z) for z in reversed(side)]
        self.slab('floor', -wall, wall, -spine, spine, 0., SILL, module=.9)
        for zone, stations in (('south-hip',front), ('west',left), ('north-hip',back), ('east',right)):
            for index,(a,b) in enumerate(zip(stations,stations[1:])):
                doorway = zone == 'west' and a[2] == -ENTRY/2 and b[2] == ENTRY/2
                tags = dict(zone=zone, bay=index)
                if zone.endswith('hip'):
                    self.mesh('floor', strip(a,b,((0.,0.),(wall,0.)),((0.,SILL),(wall,SILL))), **tags)
                def wall_piece(role, low, high, thick):
                    self.mesh(role, strip(a,b,((wall-thick,low),(wall,low)),
                                          ((wall-thick,high),(wall,high))), **tags)
                if not doorway:
                    wall_piece('footing', 0., SILL, .22)
                    wall_piece('render', SILL, bearing-.10, .055)
                else:
                    wall_piece('lintel', SILL+HEAD, SILL+HEAD+.10, .14)
                    wall_piece('render', SILL+HEAD+.10, bearing-.10, .055)
                wall_piece('plate', bearing-.10, bearing+.035, .13)
                # A pole immediately outside each jamb preserves the clear opening.
                x,_,z = point(a, wall-.10, SILL)
                z -= .046 if zone == 'west' and a[2] == -ENTRY/2 else 0.
                z += .046 if zone == 'west' and a[2] == ENTRY/2 else 0.
                self.member('pole',x-.045,x+.045,SILL,bearing,z-.045,z+.045, **tags)

                # Each face is laid in palm courses. The roof skeleton follows
                # the same section in two continuous, joined lengths per rib.
                for course, ((r0,y0),(r1,y1)) in enumerate(zip(rings,rings[1:])):
                    mid = tuple((u+v)/2 for u,v in zip(a,b))
                    spans = ((a,b),) if index%2 == course%2 else ((a,mid),(mid,b))
                    for l,u in spans:
                        self.mesh('palm',strip(l,u,((r0,y0),(r0,y0-.12)),
                                               ((r1,y1),(r1,y1-.12))), course=course, **tags)
                rib = tuple(.83*u+.17*v for u,v in zip(a,b))
                split = steps//2
                for start,stop in ((0,split),(split,steps)):
                    rr,yy = rings[start]
                    R,Y = rings[stop]
                    self.mesh('rafter',strip(a,rib,((rr,yy-.105),(rr,yy-.22)),
                                                 ((R,Y-.105),(R,Y-.22))), **tags)
        self.slab('ridge', -.045,.045,-spine,spine,self.h-.22,self.h-.10,module=1.3)
        for a,b in zip(front+back,front[1:]+back[1:]):
            if a[2] == b[2]:
                self.mesh('palm',strip(a,b,((0.,self.h-.12),(.045,self.h-.12)),
                                       ((0.,self.h),(.045,self.h))), course=steps, zone='ridge')
        self.slab('palm',-.045,.045,-spine,spine,self.h-.12,self.h,module=.5,course=steps,zone='ridge')
        return self.document(dict(roof_profile=self.line('roof-profile'), clear_opening=[ENTRY,HEAD],
                                  straight_run=2*spine, end_bays=n))


def build_document(request):
    return OvalHouse(request).compose()


def rule_checks(document, _form):
    r, _, _, _ = OvalHouse(document.request).layout()
    wall_x = -(r-.50)
    blocked = []
    for p in document.placements:
        if p.role not in ('footing','render','pole','lintel','plate'):
            continue
        x,y,z = p.position
        dx,dy,dz = (v/2 for v in p.dimensions)
        if (abs(x-wall_x+.06) < dx+.13 and abs(z)-dz < ENTRY/2-1e-6
                and y+dy > SILL+1e-6 and y-dy < SILL+HEAD-1e-6):
            blocked.append(p.id)
    yield ('side_entry', not blocked, 'The long side has an open framed doorway.',
           'Members obstruct the side doorway.', blocked)
    for role in ('rafter','palm'):
        zones = {p.parameters.get('zone') for p in document.placements if p.role == role}
        yield (f'{role}_hip_coverage', {'south-hip','west','north-hip','east'} <= zones,
               'Members cover both curved hips and both long slopes.', 'A roof face lacks members.', [])
