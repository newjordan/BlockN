"""Sámi njalla-inspired food cache, raised on a single flared timber pole."""
from collections import Counter
from math import ceil, pi
import sys

import trimesh

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('njalla', '1.0.0', 'Sámi Njalla Pole Cache Architect')
PRODUCT = STYLE = 'sami-njalla-pole-cache'
SIZE = dict(width=(1.8, 2.8), height=(3.4, 4.6), depth=(2., 3.2))
VARIANTS = ('tarred-pine', 'silver-pine')
PROFILES = ('round', 'hewn-octagon')
KINDS = dict(pole='post', saddle='beam', joist='beam', floor='floor', log='wall',
             plate='beam', jamb='beam', door='door', cleat='beam', rafter='beam', roof_board='roof', seam='roof')
DEFAULT_SUBSTANCE = 'softwood'
FORMS = {PRODUCT: form(PRODUCT, 'Single-pole timber food cache with a raised gable door.',
                       (2.4, 4., 2.8), VARIANTS, KINDS, size=SIZE,
                       lines={'pole-shape': PROFILES})}
DOOR_WIDTH, DOOR_HEIGHT = .68, 1.02


class Njalla(Composer):
    module = sys.modules[__name__]
    SIZE = (1.8, 4.6)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        rise = w*.24*self.vary('roof-rise', .14)
        eave = h-rise-.15
        floor = eave-.34*h
        return w, h, d, rise, eave, floor, ceil((d-.36)/.58)

    def compose(self):
        w, h, d, rise, eave, floor, bays = self.layout()
        profile = verse(self.request)['pole-shape']
        silver = self.variant == VARIANTS[1]
        wood = (140, 137, 122) if silver else (105, 70, 46)
        self.PALETTE = dict.fromkeys(KINDS, wood+(255,))
        self.PALETTE.update(roof_board=(80, 83, 78, 255) if silver else (53, 42, 33, 255),
                            seam=(110, 109, 99, 255) if silver else (74, 56, 39, 255),
                            jamb=(107, 101, 85, 255) if silver else (146, 105, 70, 255),
                            door=(106, 114, 99, 255) if silver else (92, 52, 39, 255))
        x, z = w/2-.15, d/2-.18
        cap = floor-.40
        pole = trimesh.creation.revolve([(0, 0), (.22, 0), (.18, cap-.30),
                                         (.34, cap), (0, cap)],
                                        sections=8 if profile == PROFILES[1] else 32)
        pole.apply_transform(trimesh.transformations.rotation_matrix(-pi/2, (1, 0, 0)))
        self.mesh('pole', pole, construction='single flared timber', profile=profile)
        self.member('saddle', -.14, .14, cap, floor-.20, -z, z)
        stations = [-z+2*z*i/bays for i in range(bays+1)]
        for i, t in enumerate(stations):
            self.member('joist', -x, x, floor-.20, floor-.043, t-.05, t+.05, station=i)
        pitch = .21*self.vary('board-pitch', .12)
        for l, r in _bond(-x, x, ceil(2*x/pitch), False):
            self.member('floor', l, r, floor-.043, floor, -z-.05, z+.05)

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def roof(u):
            return h-rise*abs(u)/(w/2)

        def slope(role, l, r, a, b, drop, thick, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            prism(role, [(l,yl-thick), (r,yr-thick), (r,yr), (l,yl)], a,b, **tags)

        # Horizontal logs project at each corner. Split the courses at the
        # door head before splitting the front spans around the jambs.
        half = DOOR_WIDTH/2
        head = floor+DOOR_HEIGHT
        row = 0
        for bottom, top in ((floor, head), (head, eave)):
            for lo, hi in _bond(bottom, top, ceil((top-bottom)/.19), False):
                self.PALETTE['log'] = tuple(c+self.pick(f'log-tone-{row}', (0,-6,7,-12,4))
                                            for c in wood)+(255,)
                for side in (-1, 1):
                    u = side*(x-.065)
                    self.member('log', u-.065,u+.065,lo,hi,-z-.06,z+.06, face=side, course=row)
                self.member('log', -x-.045,x+.045,lo,hi,z-.065,z+.065,face='back',course=row)
                spans = ((-x-.045,-half-.044),(half+.044,x+.045)) if lo < head else ((-x-.045,x+.045),)
                for l,r in spans:
                    self.member('log', l,r,lo,hi,-z-.065,-z+.065,face='front',course=row)
                row += 1
        for side in (-1, 1):
            l, r = sorted((side*(x-.13), side*x))
            self.member("plate", l, r, eave, roof(x-.065)-.15, -z-.06, z+.06)
            u = side*(half+.022)
            self.member('jamb', u-.022,u+.022,floor,head,-z-.077,-z+.035)
        for l,r in _bond(-half+.006,half-.006,4,False):
            self.member('door',l,r-.002,floor,head-.012,-z-.073,-z-.034)
        for y in (floor+.23, head-.23):
            self.member('cleat',-half+.026,half-.026,y-.032,y+.032,-z-.096,-z-.073)

        # Gable infill meets the undersides of the roof boards, not a solid
        # roof volume. Rafters and board seams use independent member pitches.
        for face in (-1, 1):
            t = face*z
            for lo, hi in _bond(eave, roof(x)-.05, ceil((roof(x)-.05-eave)/.17), False):
                self.member('log',-x,x,lo,hi,t-.065,t+.065,face=face,course=row)
                row += 1
            spring = roof(x)-.05
            tip = h-.05
            for lo, hi in _bond(spring,tip,ceil((tip-spring)/.17),False):
                a = x*(tip-lo)/(tip-spring)
                b = x*(tip-hi)/(tip-spring)
                points = [(-a,lo),(a,lo),(b,hi)]
                if b > 1e-9:
                    points.append((-b,hi))
                prism('log',points,t-.065,t+.065,face=face,course=row)
                row += 1
        boards = _bond(-d/2,d/2,ceil(d/pitch),False)
        for side in (-1, 1):
            l,r = sorted((0,side*w/2))
            for i,t in enumerate(stations):
                slope('rafter',l,r,t-.043,t+.043,.05,.10,station=i,side=side)
            for i,(a,b) in enumerate(boards):
                slope('roof_board',l,r,a,b,0,.05,side=side,strip=i)
                if i:
                    # Cut the seam cap back at the ridge and keep it below the apex.
                    l2,r2 = sorted((side*.09,side*(w/2-.015)))
                    slope('seam',l2,r2,a-.014,a+.014,-.025,.028,side=side,strip=i)
        return self.document(dict(pole_shape=profile, floor_height=floor, joist_bays=bays,
                                  door_width=DOOR_WIDTH, door_height=DOOR_HEIGHT))


def build_document(request):
    return Njalla(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    hut = Njalla(document.request)
    _, _, d, _, _, floor, bays = hut.layout()
    poles = [p for p in document.placements if p.role == 'pole']
    grounded = [p for p in document.placements if p.position[1]-p.dimensions[1]/2 < 1e-6]
    single = len(poles) == 1 and grounded == poles
    yield ('single_ground_support', single, 'Only the central pole meets the ground.',
           'Missing pole or an unexpected ground support.', [])
    for role, copies in (('joist', 1), ('rafter', 2)):
        counts = Counter(p.parameters.get('station') for p in document.placements if p.role == role)
        yield (f'complete_{role}_stations', counts == {i: copies for i in range(bays+1)},
               'Each frame station has its members.', 'Missing or duplicate frame member.', [])
    blocked = [p.id for p in document.placements if p.role == 'log'
               and p.position[2] < -d/2+.26
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR_WIDTH/2-1e-6
               and p.position[1]-p.dimensions[1]/2 < floor+DOOR_HEIGHT-1e-6]
    yield ('unobstructed_door_frame', not blocked, 'No wall logs cross the door aperture.',
           'Wall logs cross the door aperture.', blocked)
