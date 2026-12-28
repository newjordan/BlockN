"""Covered oak hoarding cantilevered off a medieval curtain wall."""
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('hoarding', '1.0.0', 'Medieval Timber Hoarding Architect')
PRODUCT = STYLE = 'medieval-timber-hoarding'
SIZE = dict(width=(5., 18.), height=(5.5, 10.), depth=(2.8, 4.2))
VARIANTS = ('limestone-and-weathered-oak', 'sandstone-and-dark-oak')
PROFILES = ('slit-screen', 'shuttered-screen')
KINDS = dict(wall='wall', joist='beam', brace='beam', deck='floor', post='column',
             screen='wall', shutter='wall', hinge='ornament', plate='beam', shingle='roof', rafter='beam')
FORMS = {PRODUCT: form(PRODUCT, 'Oak gallery with braced cantilevers and a lean-to shingle roof.',
                       (9., 7., 3.3), VARIANTS, KINDS.keys() - {'shutter', 'hinge'}, size=SIZE,
                       lines={'screen-profile': PROFILES})}


class Hoarding(Composer):
    module = sys.modules[__name__]
    SIZE = (2.8, 18.)
    TIMBER_KINDS = frozenset({'column', 'beam'})

    def substance(self, role, kind):
        if role == 'hinge':
            return 'wrought-iron'
        if role != 'wall':
            return 'oak'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        light = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (118, 94, 70, 255) if light else (76, 53, 40, 255))
        self.PALETTE.update(wall=(201, 188, 158, 255) if light else (175, 111, 82, 255),
                            shingle=(77, 72, 63, 255), shutter=(146, 113, 79, 255), hinge=(48, 48, 44, 255))
        x, z = self.w/2, self.d/2
        front = -z+1.74
        screen = -z+.22
        floor = self.h-3.18
        wall_top = self.h-.20
        self.ashlar('wall', (0, wall_top/2, (z+front)/2),
                    (self.w, wall_top, z-front))
        n = ceil((self.w-.32)/(1.38*self.vary('frame-spacing', .08)))
        stations = [-x+.16+(self.w-.32)*i/n for i in range(n+1)]
        for i, u in enumerate(stations):
            self.member('joist', u-.09, u+.09, floor-.30, floor-.08,
                        screen-.08, front+.42, frame=i)
            self.mesh('brace', oriented_profile([
                (screen+.10, floor-.30), (screen+.35, floor-.30),
                (front+.08, floor-1.31), (front+.08, floor-1.54),
            ], .15, 'z', 0, u), frame=i)
            self.member('post', u-.08, u+.08, floor, self.h-1.00,
                        screen-.08, screen+.08, frame=i)
        shuttered = verse(self.request)['screen-profile'] == PROFILES[1]
        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            lo = a-.08 if i == 0 else a
            hi = b+.08 if i == n-1 else b
            self.member('plate', lo, hi, self.h-1.03, self.h-.87, screen-.08, screen+.08, bay=i)
            self.slab('deck', lo, hi, screen-.08, front, floor-.08, floor, module=.24, bay=i)
            left, right = a+.08, b-.08
            gap = .43 if shuttered else .16
            bottom, top = floor+.93, floor+1.48
            mid = (a+b)/2
            for l,r in ((left, mid-gap/2), (mid-gap/2, mid+gap/2), (mid+gap/2,right)):
                boards = ceil((r-l)/.20)
                for j in range(boards):
                    u,v = l+(r-l)*j/boards, l+(r-l)*(j+.98)/boards
                    for low, high in ((floor,bottom), (top,self.h-1.00)) if l == mid-gap/2 else ((floor,self.h-1.00),):
                        self.member('screen', u, v, low, high, screen-.064, screen-.019, bay=i)
            if shuttered:  # open shutters are folded flat against the gallery face
                self.member('shutter', mid+gap/2, mid+gap/2+.42, bottom, top,
                            screen-.130, screen-.084, bay=i)
                for y in (bottom+.08, top-.08):
                    self.member('hinge', mid+gap/2, mid+gap/2+.11, y-.019, y+.019,
                                screen-.093, screen-.058, bay=i)
        # Tuck the high end into the stone; the low end overhangs the screen.
        self.roof_plane('shingle', [(-x,self.h,front+.22),(x,self.h,front+.22),
                                    (x,self.h-.82,-z),(-x,self.h-.82,-z)],
                        course=.23, piece=.22, thickness=.035, rafter='rafter',
                        spacing=.56, section=(.08,.13))
        return self.document(dict(bays=n, gallery_elevation=floor, gallery_depth=front-screen,
                                  opening_width=.43 if shuttered else .16))


def substances_for(form):
    return {'oak', 'limestone', 'sandstone', 'wrought-iron'}


def build_document(request):
    return Hoarding(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    roles = {'joist', 'brace', 'post', 'deck', 'plate', 'screen', 'shutter', 'hinge', 'rafter', 'shingle'}
    expected = {p.id: p for p in build_document(document.request).placements if p.role in roles}
    actual = [p for p in document.placements if p.role in roles or p.id in expected]
    by_id = {p.id: p for p in actual}
    changed = sorted(k for k in expected.keys() | by_id.keys() if expected.get(k) != by_id.get(k))
    yield ('hoarding_member_fit', not changed and len(by_id) == len(actual),
           'Gallery frames, decking, screen and roof match the fitted layout.',
           'Gallery members are missing, duplicated or displaced.', changed)
