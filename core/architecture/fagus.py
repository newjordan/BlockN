"""Early modern factory, inspired by the Fagus works' glazed corners."""
from collections import Counter
from math import ceil, floor
import sys

from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('fagus', '1.0.0', 'Fagus-inspired Factory Architect')
PRODUCT = STYLE = 'fagus-glazed-factory'
VARIANTS = ('buff-brick-and-black-iron', 'red-brick-and-oxide-iron')
LIGHTS = ('tall-lights', 'stacked-lights')
KINDS = dict(footing='foundation', column='column', joist='beam', slab='floor',
             brick='wall', coping='roof', mullion='beam', transom='beam',
             pane='window', door='door')
DEFAULT_SUBSTANCE = 'cast-concrete'
SUBSTANCES = dict(brick='fired-clay-brick', pane='window-glass',
                  **dict.fromkeys(('mullion', 'transom', 'door'), 'wrought-iron'))
FORMS = {PRODUCT: form(PRODUCT, 'Flat-roofed brick factory with wraparound corner glazing.',
                       (13., 11., 22.), VARIANTS, KINDS,
                       size=dict(width=(9., 24.), height=(7.5, 19.), depth=(12., 42.)),
                       lines={'lights': LIGHTS})}
random_controls = controls_for(sys.modules[__name__])
BASE, HEAD, ENTRY, RETURN = .16, 2.52, 1.64, .94


class Factory(Poem):
    module = sys.modules[__name__]
    SIZE = (7.5, 42.)

    def layout(self):
        pitch = 4.2*self.vary('structural-pitch', .09)
        return ceil(self.w/pitch), ceil(self.d/pitch), max(2, floor((self.h-.44)/3.45))

    def compose(self):
        nx, nz, levels = self.layout()
        w, d = self.w/2, self.d/2
        rise = (self.h-.44-BASE)/levels
        red = self.variant == VARIANTS[1]
        brick = (151, 78, 58, 255) if red else (191, 158, 106, 255)
        iron = (103, 49, 37, 255) if red else (38, 47, 47, 255)
        self.PALETTE = dict.fromkeys(KINDS, (133, 132, 124, 255))
        self.PALETTE.update(brick=brick, mullion=iron, transom=iron, door=iron,
                            pane=(122, 176, 181, 120), coping=(91, 94, 88, 255))
        xs = [-w+self.w*i/nx for i in range(nx+1)]
        zs = [-d+self.d*i/nz for i in range(nz+1)]
        gx = [xs[0]+RETURN, *xs[1:-1], xs[-1]-RETURN]
        gz = [zs[0]+RETURN, *zs[1:-1], zs[-1]-RETURN]
        self.member('footing', -w, w, 0., BASE, -d, d)
        for level in range(levels):
            low, top = BASE+rise*level, BASE+rise*(level+1)
            for iz, z in enumerate(gz):
                for ix, x in enumerate(gx):
                    self.member('column', x-.17, x+.17, low, top-.19, z-.17, z+.17,
                                level=level, ix=ix, iz=iz)
                self.member('joist', -w+.12, w-.12, top-.43, top-.19, z-.15, z+.15,
                            level=level, iz=iz)
            for iz, (a, b) in enumerate(zip(zs, zs[1:])):
                self.member('slab', -w+.10, w-.10, top-.19, top, max(a, -d+.10),
                            min(b, d-.10), level=level, iz=iz)
            for side, seq, face in (('front', xs, -d), ('back', xs, d),
                                    ('left', zs, -w), ('right', zs, w)):
                sign = 1 if face < 0 else -1
                # X-facing and Z-facing elevations use one schedule in local coordinates.
                def put(role, a, b, y0, y1, offset, thickness, **tags):
                    u, v = face+sign*offset, face+sign*(offset+thickness)
                    coords = (a, b, y0, y1, u, v) if side in ('front', 'back') else (u, v, y0, y1, a, b)
                    self.member(role, *coords, level=level, side=side, **tags)

                def course(a, b, y0, y1, offset, thickness, **tags):
                    count = ceil((b-a)/.48)
                    for i in range(count):
                        put('brick', a+(b-a)*i/count, a+(b-a)*(i+1)/count,
                            y0, y1, offset, thickness, **tags)

                trim = 0. if side in ('front', 'back') else .075
                a, b = seq[0]+trim, seq[-1]-trim
                piers = [(x-.23, x+.23) for x in seq[1:-1]]
                # Put the fixed entry at an internal pier station; widen only this pier.
                station = seq[len(seq)//2]
                entry = side == 'front' and level == 0
                if entry:
                    piers = [(station-1.06, station+1.06) if abs((l+r)/2-station)<1e-8
                             else (l, r) for l, r in piers]
                edges = [(a,a), *piers, (b,b)]
                sill = low+.43
                lintel = top-.24
                for i, (l, r) in enumerate(piers):
                    for j in range(ceil(rise/.085)):
                        y0 = low+j*.085
                        y1 = min(top, y0+.085)
                        bands = [(l, r)]
                        if entry and abs((l+r)/2-station)<1e-8 and y0 < HEAD:
                            bands = [(l, station-ENTRY/2), (station+ENTRY/2, r)]
                            if y1 > HEAD:
                                course(station-ENTRY/2, station+ENTRY/2, HEAD, y1, 0., .24, pier=i)
                        for left, right in bands:
                            course(left, right, y0, y1, 0., .24, pier=i)
                if entry:
                    for left, right in ((station-ENTRY/2, station), (station, station+ENTRY/2)):
                        put('door', left, right, low, HEAD, .08, .08)
                rows = 2 if self.line('lights') == LIGHTS[0] else 3
                for bay, ((_, l), (r, _)) in enumerate(zip(edges, edges[1:])):
                    lights = ceil((r-l)/.93)
                    for i in range(lights):
                        x0, x1 = l+(r-l)*i/lights, l+(r-l)*(i+1)/lights
                        course(x0, x1, low, sill, .04, .17, bay=bay)
                        course(x0, x1, lintel, top, .04, .17, bay=bay)
                        jamb = .032 if i or bay else .018  # slim corner glazing bar, not a pier
                        put('mullion', x0, x0+jamb, sill, lintel, 0., .075, bay=bay)
                        if i == lights-1:
                            put('mullion', x1-.018, x1, sill, lintel, 0., .075, bay=bay)
                        for row in range(rows):
                            y0, y1 = sill+(lintel-sill)*row/rows, sill+(lintel-sill)*(row+1)/rows
                            put('transom', x0+jamb, x1, y0, y0+.028, 0., .075, bay=bay)
                            put('pane', x0+jamb, x1-(.018 if i == lights-1 else 0.),
                                y0+.028, y1, .029, .016, bay=bay, light=i, row=row)
                if level == levels-1:
                    for a0, b0 in zip([a, *seq[1:-1]], [*seq[1:-1], b]):
                        put('coping', a0, b0, top, self.h, 0., .15)
        return self.document(dict(storeys=levels, structural_grid=(nx, nz), entry=(ENTRY, HEAD-BASE)))


def build_document(request):
    return Factory(request).compose()


def rule_checks(document, _form):
    factory = Factory(document.request)
    nx, nz, levels = factory.layout()
    ps = document.placements
    schedule = Counter((p.parameters['level'], p.parameters['ix'], p.parameters['iz'])
                       for p in ps if p.role == 'column')
    expected = Counter((k, i, j) for k in range(levels) for i in range(nx+1) for j in range(nz+1))
    yield ('column_grid', schedule == expected, 'Every column station is framed.',
           'The column grid has a missing or duplicate station.', [])
    corners = set()
    for p in ps:
        if p.role != 'pane':
            continue
        side = p.parameters['side']
        axis = 0 if side in ('front', 'back') else 2
        span = factory.w if axis == 0 else factory.d
        for sign in (-1, 1):
            if span/2-sign*p.position[axis]-p.dimensions[axis]/2 < .12:
                corners.add((p.parameters['level'], side, sign))
    yield ('corner_lights', len(corners) == 8*levels, 'Glazing turns every corner on each storey.',
           'A glazed corner return is missing.', [])
    doors = [p for p in ps if p.role == 'door']
    doors.sort(key=lambda p: p.position[0])
    ok = (len(doors) == 2 and abs(doors[1].position[0]-doors[0].position[0]-ENTRY/2) < 1e-8
          and all(abs(p.dimensions[0]-ENTRY/2) < 1e-8
                  and abs(p.dimensions[1]-(HEAD-BASE)) < 1e-8 for p in doors))
    yield ('entry_size', ok, 'Entry retains its fixed clear-frame size.', 'Entry is absent or incorrectly sized.', [])
