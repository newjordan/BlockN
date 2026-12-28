"""Haida-inspired cedar plank house with a post-and-beam gable frame."""
from math import ceil
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('haidaplank', '1.0.0', 'Haida Cedar Plank House Architect')
PRODUCT = STYLE = 'haida-cedar-plank-house'
FRONTS = ('shallow-eave', 'deep-eave')
VARIANTS = ('red-cedar-and-basalt', 'silver-cedar-and-granite')
KINDS = dict(floor='foundation', wall='wall', gable='wall', post='column',
             tie='beam', lintel='beam', purlin='beam', rafter='beam', roof='roof')
DEFAULT_SUBSTANCE = 'cedar'
FORMS = {PRODUCT: form(PRODUCT, 'Broad cedar plank house with a low gable and exposed timber frame.',
                       (12., 5.8, 14.), VARIANTS, KINDS,
                       size=dict(width=(8., 16.), height=(4.6, 8.), depth=(9., 22.)),
                       ratios={'height/width': (.36, .62), 'depth/width': (.85, 1.65)},
                       lines={'front-eave': FRONTS})}
random_controls = controls_for(sys.modules[__name__])
DOOR, HEAD, FLOOR = 1.14, 1.98, .20


class PlankHouse(Poem):
    module = sys.modules[__name__]
    SIZE = (4.6, 22.)

    def substance(self, role, kind):
        if role == 'floor':
            return 'granite' if self.variant == VARIANTS[1] else 'basalt'
        return super().substance(role, kind)

    def layout(self):
        w, d = self.w/2, self.d/2
        front = -d + (.72 if self.line('front-eave') == FRONTS[0] else 1.78)
        return w-.52, front, d-.52

    def compose(self):
        silver = self.variant == VARIANTS[1]
        board = (148, 142, 128, 255) if silver else (150, 98, 65, 255)
        timber = (100, 95, 83, 255) if silver else (104, 61, 38, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(wall=board, gable=board, roof=(121, 117, 105, 255) if silver else (118, 76, 49, 255),
                            floor=(144, 138, 125, 255) if silver else (76, 76, 72, 255))
        w, d = self.w/2, self.d/2
        x, front, back = self.layout()
        eave = .61*self.h
        rise = self.h-eave
        gauge = .39*self.vary('plank-gauge', .13)

        def intervals(a, b):
            n = ceil((b-a)/gauge)
            return [(a+(b-a)*i/n, a+(b-a)*(i+1)/n) for i in range(n)] if n else []

        def underside(u):
            return self.h-rise*abs(u)/w-.25

        self.slab('floor', -x, x, front, back, 0, FLOOR)
        wall_top = underside(x)
        self.member('lintel', -DOOR/2-.24, DOOR/2+.24, FLOOR+HEAD, FLOOR+HEAD+.20,
                    front-.03, front+.17)
        for side in (-1, 1):
            u0, u1 = sorted((side*x, side*(x-.10)))
            for a, b in intervals(front+.12, back-.12):
                self.member('wall', u0, u1, FLOOR, wall_top, a, b-.007, face='side')
        for edge, sign in ((front, 1), (back, -1)):
            face = 'front' if sign == 1 else 'back'
            z0, z1 = sorted((edge, edge+sign*.12))
            # Split at the ridge and the jambs; no panel straddles a change of slope.
            breaks = (-x, -DOOR/2, 0., DOOR/2, x)
            for lo, hi in zip(breaks, breaks[1:]):
                sill = FLOOR+HEAD if sign == 1 and abs((lo+hi)/2) < DOOR/2 else FLOOR
                for a, b in intervals(lo, hi):
                    b -= .007
                    self.member('wall', a, b, sill, wall_top, z0, z1, face=face)
                    # The outer strip's short vertical edge can collapse to a point.
                    self.mesh('gable', hull([(u,y,z) for u in (a,b) for z in (z0,z1)
                                             for y in (wall_top, underside(u))]), face=face)

        # Repeated transverse frames carry three continuous purlin lines.
        side_post = x-.26
        shoulder = side_post*.59
        pitch = ceil((back-front-1.)/3.7)
        stations = [front+.50+(back-front-1.)*i/pitch for i in range(pitch+1)]
        for i, z in enumerate(stations):
            for u in (-side_post, side_post):
                self.member('post', u-.16, u+.16, FLOOR, wall_top+.10, z-.17, z+.17, frame=i)
            self.member('tie', -side_post-.16, side_post+.16, wall_top-.15, wall_top+.10,
                        z-.16, z+.16, frame=i)
            for u in (-shoulder, 0., shoulder):
                self.member('post', u-.12, u+.12, wall_top+.10, underside(u)-.03,
                            z-.12, z+.12, frame=i)
        joints = [-d]+[(a+b)/2 for a,b in zip(stations, stations[1:])]+[d]
        for u in (-shoulder, 0., shoulder):
            y = underside(u)
            for a,b in zip(joints, joints[1:]):
                self.member('purlin', u-.10, u+.10, y-.15, y+.05, a,b)
        for side in (-1, 1):
            self.roof_plane('roof', [(side*w,eave,-d),(side*w,eave,d),(0,self.h,d),(0,self.h,-d)],
                            piece=1.6, course=.40, rafter='rafter', section=(.12,.21), spacing=.77)
        return self.document(dict(frames=len(stations), front_eave=self.line('front-eave')))


def build_document(request):
    return PlankHouse(request).compose()


def rule_checks(document, _form):
    _, front, _ = PlankHouse(document.request).layout()
    blocked = [p.id for p in document.placements if p.role in ('wall', 'post')
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-6
               and abs(p.position[2]-front-.06) < p.dimensions[2]/2-1e-6
               and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-6]
    yield ('clear_entry', not blocked, 'The recessed front opening is clear.', 'The entrance is obstructed.', blocked)
    ties = [p for p in document.placements if p.role == 'tie']
    posts = [p for p in document.placements if p.role == 'post']
    bad = [p.id for p in ties if sum(abs(q.position[2]-p.position[2]) < 1e-6 for q in posts) != 5]
    yield ('gable_frames', len(ties) >= 2 and not bad, 'Each gable frame has two legs and three struts.',
           'A transverse gable frame is incomplete.', bad)
