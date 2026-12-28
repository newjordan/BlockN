"""Norman cider press house: a horse mill and a long-beam press under oak frames."""
from math import ceil, tau
import sys

import trimesh

from .historic import _bond, oriented_profile, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('pressoir', '1.0.0', 'Norman Cider Press House Architect')
PRODUCT = STYLE = 'norman-cider-press-house'
VARIANTS = ('honey-oak-and-red-tile', 'silver-oak-and-grey-slate')
SCREENS = ('open-sided', 'weatherboarded')
KINDS = dict(floor='floor', pad='foundation', post='column', tie='beam', brace='beam',
             purlin='beam', rafter='beam', roof='roof', screen='wall', trough='trim',
             wheel='trim', axle='beam', lever='beam', press='trim', screw='trim')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(floor='limestone', pad='limestone', trough='granite', wheel='granite',
                  screw='wrought-iron', roof='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Oak-framed cider works with a circular mill and long-beam press.',
                      (8., 6., 14.), VARIANTS, KINDS.keys()-{'screen'},
                      size=dict(width=(7., 11.), height=(5., 8.), depth=(12., 24.)),
                      lines={'sides': SCREENS})}
random_controls = controls_for(sys.modules[__name__])
MILL_RADIUS = 1.56


def stations(depth):
    end = depth/2-.34
    bays = ceil(2*end/3.6)
    return [-end+2*end*i/bays for i in range(bays+1)]


class Pressoir(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 24.)

    def substance(self, role, kind):
        if role == 'roof' and self.variant == VARIANTS[1]:
            return 'slate'
        return super().substance(role, kind)

    def compose(self):
        silver = self.variant == VARIANTS[1]
        oak = (131, 124, 111, 255) if silver else (119, 79, 49, 255)
        self.PALETTE = dict.fromkeys(KINDS, oak)
        self.PALETTE.update(floor=(160, 148, 125, 255), pad=(147, 143, 130, 255),
                            roof=(69, 80, 87, 255) if silver else (159, 81, 54, 255),
                            trough=(107, 111, 105, 255), wheel=(133, 129, 117, 255),
                            screw=(58, 57, 52, 255))
        x, z = self.w/2, self.d/2
        side = x-.38
        frames = stations(self.d)
        rise = self.h*.31*self.vary('ridge-rise', .09)

        def roof(u):
            return self.h-rise*abs(u)/x

        eave = roof(side)-.25
        self.slab('floor', -side-.21, side+.21, -z, z, 0., .16, module=1.0)

        def slope(role, a, ya, b, yb, za, zb, thickness, **tags):
            self.mesh(role, oriented_profile([(a, ya-thickness), (b, yb-thickness),
                                              (b, yb), (a, ya)], zb-za, 'x', 0., (za+zb)/2), **tags)

        for i, t in enumerate(frames):
            self.member('tie', -side-.10, side+.10, eave-.20, eave, t-.105, t+.105, frame=i)
            for sign in (-1, 1):
                u = sign*side
                self.member('pad', u-.20, u+.20, .16, .37, t-.21, t+.21, frame=i)
                self.member('post', u-.105, u+.105, .37, eave+.05, t-.105, t+.105, frame=i)
                a, b = sorted((u, u-sign*.88))
                ya, yb = (eave-.18, eave-.97) if sign > 0 else (eave-.97, eave-.18)
                slope('brace', a, ya, b, yb, t-.058, t+.058, .14, frame=i)
            for a, b in ((-x, 0.), (0., x)):
                slope('rafter', a, roof(a)-.055, b, roof(b)-.055, t-.065, t+.065, .21, frame=i)
        for i, (a, b) in enumerate(zip(frames, frames[1:])):
            for u in (-side, -.55*side, 0., .55*side, side):
                y = roof(u)-.16
                self.member('purlin', u-.078, u+.078, y-.14, y, a, b, bay=i)
            # Keep the front loading bay and the entire opposite side open.
            if i and self.line('sides') == SCREENS[1]:
                for lo, hi in _bond(.37, eave-.12, ceil((eave-.49)/.19), False):
                    self.member('screen', side+.095, side+.126, lo, hi, a+.105, b-.105, bay=i)
        for sign in (-1, 1):
            rows = ceil(x/.33)
            for row in range(rows):
                # Stagger the tile joints, and lap the downhill course.
                span = x/rows
                a, b = sorted((sign*max(0., row*span-.045), sign*(row+1)*span))
                ya = roof(a)+(.014 if abs(a) > abs(b) else 0.)
                yb = roof(b)+(.014 if abs(b) > abs(a) else 0.)
                cols = ceil(self.d/.42)
                for lo, hi in _bond(-z, z, cols, bool(row % 2)):
                    slope('roof', a, ya, b, yb, lo+.0015, hi-.0015, .058, course=row)

        mill = -self.d*.245
        for i in range(12):
            a, b = tau*i/12, tau*(i+1)/12
            for ri, ro, low, high in ((.06, MILL_RADIUS, .16, .39),
                                       (.06, .28, .39, .59), (1.32, MILL_RADIUS, .39, .59)):
                self.mesh('trough', sector_mesh(0., mill, ri, ro, a, b, low, high, segments=5), stone=i)
        wheel = trimesh.creation.cylinder(radius=.46, height=.16, sections=32)
        # Rotate the millstone onto a radial axle, keeping it in the annular track.
        wheel.vertices = wheel.vertices[:, [2, 1, 0]] * [-1., 1., 1.] + [1.42, .85, mill]
        self.mesh('wheel', wheel)
        self.member('axle', -.06, 2.33, .79, .91, mill-.06, mill+.06)
        self.member('axle', -.09, .09, .16, 1.33, mill-.09, mill+.09)

        press = self.d*.23
        for a, b in _bond(-.83, .83, 5, False):
            self.member('press', a, b, .16, .61, press-.72, press+.72)
        for i in range(5):
            y = .61+.098*i
            self.member('press', -.54, .54, y, y+.098, press-.46, press+.46, rack=i)
        self.member('post', -.22, .22, .16, 1.63, press+1.31, press+1.63, machine=True)
        self.member('lever', -.19, .19, 1.1, 1.47, press-1.72, press+1.48)
        screw = trimesh.creation.cylinder(radius=.067, height=1.75, sections=20)
        screw.vertices = screw.vertices[:, [0, 2, 1]] * [-1., 1., 1.] + [0., 1.035, press-1.47]
        self.mesh('screw', screw)
        self.member('lever', -.79, .79, 1.73, 1.82, press-1.51, press-1.43)
        return self.document(dict(frames=len(frames), mill_radius=MILL_RADIUS))


def build_document(request):
    return Pressoir(request).compose()


def rule_checks(document, _form):
    blocked = [p.id for p in document.placements if p.role in ('screen', 'post')
               and abs(p.position[0])-p.dimensions[0]/2 < 1.25
               and p.position[2]-p.dimensions[2]/2 < -(document.request.depth or 14.)/2+.65]
    yield ('clear_loading_front', not blocked, 'Central loading front is open.',
           'A member obstructs the central loading front.', blocked)
