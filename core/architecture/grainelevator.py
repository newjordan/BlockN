"""Prairie wooden grain elevator, with crib, cupola and transverse receiving shed."""
from math import ceil
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('grainelevator', '1.0.0', 'Prairie Grain Elevator Architect')
PRODUCT = STYLE = 'prairie-wooden-grain-elevator'
SIZE = dict(width=(8., 13.), height=(14., 23.), depth=(11., 19.))
VARIANTS = ('oxblood-and-galvanized', 'silvered-cedar-and-charcoal')
DRIVES = ('through-drive', 'single-entry')
DOOR, HEAD = 3.1, 3.5
KINDS = dict(footing='foundation', siding='wall', trim='trim', roof='roof',
             rafter='beam', glazing='window')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(footing='cast-concrete', glazing='window-glass', roof='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Rail-side timber crib with a raised machinery cupola and wagon shed.',
                       (10., 17., 14.), VARIANTS, KINDS, lines={'receiving-drive': DRIVES}, size=SIZE)}
random_controls = controls_for(sys.modules[__name__])


class GrainElevator(Poem):
    module = sys.modules[__name__]
    SIZE = (8., 23.)

    def compose(self):
        weathered = self.variant == VARIANTS[1]
        self.PALETTE = dict(footing=(132, 126, 115, 255),
                            siding=(145, 137, 120, 255) if weathered else (144, 57, 44, 255),
                            trim=(74, 70, 62, 255) if weathered else (225, 204, 165, 255),
                            roof=(65, 72, 76, 255) if weathered else (152, 166, 173, 255),
                            rafter=(103, 77, 60, 255), glazing=(46, 68, 71, 255))
        a, b = self.w/2, self.d/2
        x = .82*a
        join = -b + 4.75*self.vary('shed-span', .08)
        front, back = -b+.14, b-.14
        body = self.h*.68*self.vary('crib-rise', .05)
        shoulder = body+1.28
        c, top_eave = .47*x, self.h-.86
        shed_eave, shed_ridge = 4.12, 5.15
        floor = .16

        def box(role, axis, lo, hi, y0, y1, cross, thickness=.12, **params):
            along, across = (lo, hi), (cross-thickness/2, cross+thickness/2)
            xx, zz = (along, across) if axis == 'x' else (across, along)
            self.member(role, *xx, y0, y1, *zz, **params)

        def skin(axis, lo, hi, y0, y1, cross, **params):
            if hi <= lo+1e-8:
                return
            for l, r in _bond(lo, hi, ceil((hi-lo)/.27), False):
                for bot, top in _bond(y0, y1, ceil((y1-y0)/2.9), False):
                    box('siding', axis, l, r, bot, top, cross, **params)

        def rake(axis, levels, cross):
            # Vertical boards are cut to the roof profile, not stacked as stairs.
            for (lo, yl), (hi, yr) in zip(levels, levels[1:]):
                for l, r in _bond(lo, hi, ceil((hi-lo)/.27), False):
                    base = min(yl, yr)
                    top = lambda u: yl+(yr-yl)*(u-lo)/(hi-lo)
                    polygon = ((l, base), (r, base), (r, top(r)), (l, top(l)))
                    points = [(u, y, v) if axis == 'x' else (v, y, u)
                              for u, y in polygon for v in (cross-.06, cross+.06)]
                    self.mesh('siding', hull(points))

        def roof(axis, levels, lo, hi):
            for (u, y), (v, yy) in zip(levels, levels[1:]):
                pts = [(p, h, t) if axis == 'x' else (t, h, p)
                       for p, h, t in ((u,y,lo), (v,yy,lo), (v,yy,hi), (u,y,hi))]
                self.roof_plane('roof', pts, course=.62, piece=1.7, rafter='rafter')

        self.slab('footing', -x, x, join, back, 0, floor, module=1.45)
        self.slab('footing', -a+.14, a-.14, front, join, 0, floor, module=1.45)
        crib = [(-x, body), (-c, shoulder), (c, shoulder), (x, body)]
        crown = [(-c, top_eave), (0, self.h), (c, top_eave)]
        for z in (join, back):
            skin('x', -x, x, floor, body, z)
            skin('x', -c, c, body, shoulder, z)
            rake('x', crib[:2], z)
            rake('x', crib[2:], z)
            for lo, hi in ((-c, -.56), (.56, c)):
                skin('x', lo, hi, shoulder, top_eave, z)
            skin('x', -.56, .56, shoulder, top_eave-1.48, z)
            skin('x', -.56, .56, top_eave-.30, top_eave, z)
            for l, r in _bond(-.56, .56, 3, False):
                box('glazing', 'x', l+.025, r-.025, top_eave-1.48, top_eave-.30, z, .06)
                box('trim', 'x', l, l+.05, top_eave-1.52, top_eave-.26, z-.06)
            box('trim', 'x', .51, .56, top_eave-1.52, top_eave-.26, z-.06)
            rake('x', crown, z)
        for side in (-1, 1):
            skin('z', join, back, floor, body, side*x)
            skin('z', join, back, shoulder, top_eave, side*c)
            for base, top in ((floor, body), (shoulder, top_eave)):
                edge = x if base == floor else c
                for z in (join, back):
                    box('trim', 'x', side*edge-.09, side*edge+.09, base, min(top, base+2), z, .16)
        roof('x', crib[:2], join-.12, b)
        roof('x', crib[2:], join-.12, b)
        roof('x', crown, join-.12, b)

        shed = [(front, shed_eave), ((front+join)/2, shed_ridge), (join, shed_eave)]
        centre = shed[1][0]
        skin('x', -a+.14, a-.14, floor, shed_eave, front)
        for lo, hi in ((-a+.14, -x), (x, a-.14)):
            skin('x', lo, hi, floor, shed_eave, join)
        for side in (-1, 1):
            cross = side*(a-.14)
            opened = side < 0 or self.line('receiving-drive') == DRIVES[0]
            face = 'west' if side < 0 else 'east'
            if opened:
                for lo, hi in ((front, centre-DOOR/2), (centre+DOOR/2, join)):
                    skin('z', lo, hi, floor, floor+HEAD, cross, receiving=face)
                skin('z', front, join, floor+HEAD, shed_eave, cross, receiving=face)
                for u, direction in ((centre-DOOR/2, -1), (centre+DOOR/2, 1)):
                    box('trim', 'z', *sorted((u, u+direction*.13)), floor, floor+HEAD, cross, .19)
                box('trim', 'z', centre-DOOR/2-.13, centre+DOOR/2+.13,
                    floor+HEAD, floor+HEAD+.14, cross, .19)
            else:
                skin('z', front, join, floor, shed_eave, cross, receiving=face)
            rake('z', shed, cross)
        roof('z', [(-b,shed_eave), shed[1], (join,shed_eave)], -a, a)
        return self.document(dict(drive_width=DOOR, drive_height=HEAD))


def build_document(request):
    return GrainElevator(request).compose()


def rule_checks(document, form):
    design = GrainElevator(document.request)
    a, b = design.w/2, design.d/2
    join = -b+4.75*design.vary('shed-span', .08)
    center = (-b+.14+join)/2
    expected = {'west': True, 'east': design.line('receiving-drive') == DRIVES[0]}
    for face, opened in expected.items():
        sign = -1 if face == 'west' else 1
        infill = [p.id for p in document.placements if p.role == 'siding'
                  and abs(p.position[0]-sign*(a-.14)) < .07
                  and abs(p.position[2]-center) < DOOR/2+p.dimensions[2]/2-1e-8
                  and p.position[1]-p.dimensions[1]/2 < .16+HEAD-1e-8]
        yield (f'{face}_drive', bool(infill) != opened, 'Shed end matches the receiving layout.',
               'Shed end does not match the receiving layout.', infill if opened else [])
