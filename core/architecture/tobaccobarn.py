"""Chesapeake air-curing barn: framed hanging tiers and hinged siding vents."""
from math import ceil, radians
import sys

import trimesh

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('tobaccobarn', '1.0.0', 'Chesapeake Tobacco Barn Architect')
PRODUCT = STYLE = 'chesapeake-air-curing-barn'
SIZE = dict(width=(5., 8.), height=(5.5, 8.), depth=(7., 18.))
VARIANTS = ('weathered-oak-and-cedar', 'red-oak-and-slate')
PROFILES = ('half-open-vents', 'wide-open-vents')
KINDS = dict(pier='wall', post='beam', tie='beam', plate='beam', tier='beam',
             siding='wall', vent='wall', rafter='beam', purlin='beam', shingle='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(pier='limestone', shingle='cedar')
FORMS = {PRODUCT: form(PRODUCT, 'Hinged ventilation boards and hanging tiers in a timber curing barn.',
                       (6.4, 6.6, 12.), VARIANTS, KINDS, size=SIZE, lines={'ventilation': PROFILES})}
DOOR_HALF = 1.15
DOOR_HEAD = 2.38


def side_boards(start, end):
    return list(_bond(start, end, ceil((end-start)/.24), False))


def is_vent(board, boards):
    return board in range(2, len(boards)-2, 4)


class CuringBarn(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 18.)

    def substance(self, role, kind):
        if role == 'shingle' and self.variant == VARIANTS[1]:
            return 'slate'
        return super().substance(role, kind)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2-.35, self.d/2-.32
        rise = min(self.w*.29*self.vary('gable-pitch', .09), self.h-3.55)
        count = ceil(2*z/(2.65*self.vary('bent-spacing', .08)))
        grid = [-z+2*z*i/count for i in range(count+1)]
        angle = 38 if verse(self.request)['ventilation'] == PROFILES[0] else 72
        return x, grid, rise, angle

    def vent_leaf(self, x, y0, y1, a, b, side, angle):
        # Hinge stays on the jamb; the free edge swings towards the eave.
        pivot = (side*(x+.09), (y0+y1)/2, a)
        leaf = trimesh.creation.box(extents=(.036, y1-y0, b-a))
        leaf.apply_translation((pivot[0], pivot[1], (a+b)/2))
        leaf.apply_transform(trimesh.transformations.rotation_matrix(radians(side*angle), (0,1,0), pivot))
        return leaf

    def compose(self):
        x, grid, rise, angle = self.layout()
        z = grid[-1]
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict(pier=(152,144,126,255), beam=(81,61,42,255),
                            shingle=(79,89,100,255) if red else (114,102,84,255))

        def roof(u):
            return self.h-rise*abs(u)/(self.w/2)

        seat = roof(x)-.22
        tiers = [2.58+i*.79 for i in range(ceil((seat-2.70)/.79))]
        for i, at in enumerate(grid):
            for side in (-1,1):
                u = side*x
                self.member('pier', u-.20,u+.20,0,.28,at-.20,at+.20)
                self.member('post', u-.09,u+.09,.28,seat,at-.09,at+.09)
                a,b = sorted((0,side*(self.w/2-.12)))
                self.mesh('rafter', oriented_profile([(a,roof(a)-.24),(b,roof(b)-.24),
                                                       (b,roof(b)-.11),(a,roof(a)-.11)],
                                                      .13,'x',0,at))
            self.member('tie', -x-.09,x+.09,seat-.17,seat,at-.085,at+.085)
            if 0 < i < len(grid)-1:
                for y in tiers:
                    self.member('tier', -x,x,y,y+.11,at-.07,at+.07, bent=i)
        for i,(start,end) in enumerate(zip(grid,grid[1:])):
            for side in (-1,1):
                u = side*x
                self.member('plate', u-.09,u+.09,seat,seat+.16,start,end)
                for k in range(1, ceil(x/.48)+1):
                    u = side*x*k/ceil(x/.48)
                    a,b = u-.035,u+.035
                    self.mesh('purlin', oriented_profile([(a,roof(a)-.11),(b,roof(b)-.11),
                                                            (b,roof(b)-.052),(a,roof(a)-.052)],
                                                           end-start,'x',0,(start+end)/2))
                boards = side_boards(start, end)
                for j,(a,b) in enumerate(boards):
                    tone = (i*7+j*11)%17-8
                    color = tuple(c+tone for c in ((137,59,43) if red else (120,109,92)))+(255,)
                    self.PALETTE.update(siding=color, vent=color)
                    if is_vent(j, boards):
                        self.mesh('vent', self.vent_leaf(x,.26,seat,a,b-.012,side,angle),
                                  bay=i, side=side, board=j)
                    else:
                        self.member('siding', side*(x+.072),side*(x+.108),.26,seat,a,b-.004)
        for end in (-1,1):
            at = end*z
            for lo,hi in ((-x,-DOOR_HALF),(-DOOR_HALF,0),(0,DOOR_HALF),(DOOR_HALF,x)):
                bottom = DOOR_HEAD if -DOOR_HALF <= lo and hi <= DOOR_HALF else .26
                for a,b in _bond(lo,hi,ceil((hi-lo)/.23),False):
                    b -= .004
                    self.mesh('siding', oriented_profile([(a,bottom),(b,bottom),
                                                         (b,roof(b)-.07),(a,roof(a)-.07)],
                                                        .044,'x',0,at+end*.10))
            for side in (-1,1):
                u = side*(DOOR_HALF+.07)
                self.member('post', u-.07,u+.07,.28,DOOR_HEAD,at-.085,at+.085)
                self.member('pier', u-.067,u+.067,0,.28,at-.17,at+.17)
            self.member('tie', -DOOR_HALF-.14,DOOR_HALF+.14,DOOR_HEAD,DOOR_HEAD+.18,at-.09,at+.09)
        for side in (-1,1):
            u = side*self.w/2
            self.roof_plane('shingle', [(u,roof(u),-self.d/2),(u,roof(u),self.d/2),
                                        (0,self.h,self.d/2),(0,self.h,-self.d/2)],
                            thickness=.06, course=.30, piece=.43)
        return self.document(dict(bents=len(grid), hanging_levels=len(tiers), vent_angle=angle))


def build_document(request):
    return CuringBarn(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'oak', 'cedar', 'slate'}


def rule_checks(document, form):
    barn = CuringBarn(document.request)
    x, grid, rise, angle = barn.layout()
    seat = barn.h-rise*x/(barn.w/2)-.22
    expected = {}
    probes = []
    for i,(start,end) in enumerate(zip(grid,grid[1:])):
        boards = side_boards(start, end)
        for j in range(len(boards)):
            if not is_vent(j, boards):
                continue
            a,b = boards[j]
            for side in (-1,1):
                expected[i,side,j] = barn.vent_leaf(x,.26,seat,a,b-.012,side,angle).bounds
                probes.append(((side*(x+.08),.045),(1.4,.25),(b-.023,.008)))
    vents = [p for p in document.placements if p.role == 'vent']
    seen = set()
    for p in vents:
        key = tuple(p.parameters.get(k) for k in ('bay','side','board'))
        if key in expected and all(abs(c+s*d/2-v)<1e-6 for s,row in zip((-1,1),expected[key])
                                   for c,d,v in zip(p.position,p.dimensions,row)):
            seen.add(key)
    yield ('curing_vent_leaves', seen == expected.keys() and len(vents) == len(expected),
           'Every vent has a hinged leaf at the selected angle.', 'A vent leaf is missing or displaced.',
           [p.id for p in vents])
    probes.extend(((0,DOOR_HALF),(1.15,1.13),(at,.14)) for at in (grid[0],grid[-1]))
    blocked = [p.id for p in document.placements if any(
        all(abs(c-v)<d/2+h-1e-6 for c,d,(v,h) in zip(p.position,p.dimensions,probe))
        for probe in probes)]
    yield ('curing_air_and_loading', not blocked, 'Side vents and both loading openings are clear.',
           'A member blocks a vent or loading opening.', blocked)
