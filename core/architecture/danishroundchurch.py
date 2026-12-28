"""Bornholm-inspired round church: masonry drum and an axial east chancel."""
from math import asin, ceil, cos, pi, sin, tau
import sys

from .historic import hull, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('danishroundchurch', '1.0.0', 'Danish Round Church Architect')
PRODUCT = STYLE = 'bornholm-round-church'
VARIANTS = ('limewash-and-silver-shakes', 'granite-and-tarred-shakes')
PROFILES = ('low-cone', 'steep-cone')
KINDS = dict(drum='wall', chancel='wall', jamb_head='beam', rafter='beam', shake='roof', finial='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(drum='granite', chancel='granite', jamb_head='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Circular masonry nave under a shingled cone with a lower east chancel.',
                       (9., 11., 13.), VARIANTS, KINDS,
                       size=dict(width=(7., 12.), height=(9., 16.), depth=(10., 19.)),
                       ratios={'height/width': (1.15, 1.45), 'depth/width': (1.35, 1.60)},
                       lines={'cone-profile': PROFILES})}
random_controls = controls_for(sys.modules[__name__])
WALL, ENTRY, HEAD, THROAT = .57, 1.10, 2.16, 1.76


class RoundChurch(Poem):
    module = sys.modules[__name__]
    SIZE = (7., 19.)

    def layout(self):
        r = self.w/2
        wall = r-.27
        center = (self.w-self.d)/2
        pitch = .72 if self.line('cone-profile') == PROFILES[0] else 1.04
        return r, wall, center, self.h-.22-r*pitch

    def compose(self):
        r, wall, center, eave = self.layout()
        pale = self.variant == VARIANTS[0]
        stone = (222, 217, 194, 255) if pale else (132, 123, 112, 255)
        self.PALETTE = dict(drum=stone, chancel=stone, jamb_head=stone,
                            rafter=(100, 77, 52, 255), shake=(119, 114, 101, 255) if pale
                            else (65, 53, 47, 255), finial=(77, 65, 50, 255))
        portals = [(3*pi/2, ENTRY/2, HEAD), (pi/2, THROAT/2, 2.40)]
        lights = [(a, asin(.18/(wall-WALL)), eave-1.60, eave-.78) for a in (0., pi)]
        gaps = list(lights)
        for i, (angle, half, head) in enumerate(portals):
            aperture = asin(half/(wall-WALL))
            bearing = aperture+.19/wall
            gaps += [(angle, aperture, 0., head), (angle, bearing, head, head+.24)]
            self.mesh('jamb_head', sector_mesh(0., center, wall-WALL, wall, angle-bearing,
                      angle+bearing, head, head+.24, segments=6), portal=i)
        self.ring('drum', 0., center, wall, WALL, 0., eave, gaps=gaps)

        # The east wing enters the drum skin at its curved wall, not at the eave.
        x = .32*r
        start = center+(wall**2-x**2)**.5-.12
        end = self.d/2-.21
        plate = 2.86
        self.shell('chancel', -x, x, start, end, 0., plate, .30, faces='blr')
        ridge = plate+.54*x
        for side in (-1, 1):
            for i in range(ceil(x/.33)):
                count = ceil(x/.33)
                a, b = sorted(side*x*j/count for j in (i, i+1))
                self.mesh('chancel', hull([(u, y, z) for u in (a,b) for z in (end-.30,end)
                                          for y in (plate-.08, ridge-.54*abs(u))]), gable=True)
            width = x+.19
            z0, z1 = start-.16, self.d/2

            def roof_strip(role, a, b, c, d, offset, thickness, **tags):
                self.mesh(role, hull([(side*u, ridge-.54*u-offset-t, z)
                                      for u in (a,b) for z in (c,d) for t in (0.,thickness)]), **tags)

            frames = ceil((z1-z0)/.64)
            for i in range(frames):
                z = z0+(z1-z0)*(i+.5)/frames
                roof_strip('rafter', 0., width-.06, z-.045, z+.045, .075, .13, wing='east')
            rows, columns = ceil(width/.24), ceil((z1-z0)/.40)
            for row in range(rows):
                cuts = [0., *((i+.5*(row%2))/columns for i in range(1,columns)), 1.]
                for a,b in zip(cuts,cuts[1:]):
                    roof_strip('shake', width*row/rows, width*(row+1)/rows,
                               z0+(z1-z0)*a, z0+(z1-z0)*b, 0., .075, wing='east', course=row)

        # Rafters converge at the crown; stagger the shingle joints up the cone.
        top, tip = self.h-.22, .19
        frames = 4*ceil(tau*r/3.6)
        for i in range(frames):
            a = tau*i/frames
            self.mesh('rafter', hull([(rr*cos(a)-s*sin(a), y-t, center+rr*sin(a)+s*cos(a))
                                      for rr,y in ((r-.05,eave-.075),(tip,top-.075))
                                      for s in (-.055,.055) for t in (0.,.16)]), wing='nave', frame=i)
        rows = ceil(((top-eave)**2+(r-tip)**2)**.5/(.30*self.vary('shake-gauge', .12)))
        for row in range(rows):
            ra, rb = (r+(tip-r)*k/rows for k in (row,row+1))
            ya, yb = (eave+(top-eave)*k/rows for k in (row,row+1))
            count = 4*max(1, ceil(tau*ra/1.60))
            for i in range(count):
                a, b = (tau*(k+.5*(row%2))/count for k in (i,i+1))
                self.mesh('shake', sector_mesh(0., center, ra-.085, ra, a,b,ya,yb,
                          rb-.085,rb), wing='nave', course=row)
        self.frustum('finial', 0., center, top, self.h, tip, .062, sides=12)
        return self.document(dict(nave_frames=frames, cone_courses=rows))


def build_document(request):
    return RoundChurch(request).compose()


def rule_checks(document, _form):
    church = RoundChurch(document.request)
    r, _, _, _ = church.layout()
    frames = sorted(p.parameters['frame'] for p in document.placements
                    if p.role == 'rafter' and p.parameters.get('wing') == 'nave')
    yield ('radial_roof_frame', frames == list(range(4*ceil(tau*r/3.6))),
           'The conical roof has a complete radial frame.', 'The radial frame is incomplete.', [])
    portals = sorted(p.parameters.get('portal', -1) for p in document.placements if p.role == 'jamb_head')
    yield ('axial_portals', portals == [0, 1], 'The west entrance and east chancel have separate heads.',
           'An axial portal head is missing or duplicated.', [])
