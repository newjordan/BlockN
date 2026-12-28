"""Roman round temple: a roofed circular cella inside a columned ambulatory."""
from collections import Counter
from math import asin, ceil, cos, hypot, pi, sin, tau
import sys

from .historic import Composer, hull, number, sector_mesh
from .masonry import MAX_COURSE
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('tholos', '1.0.0', 'Roman Round Temple Architect')
PRODUCT = STYLE = 'roman-round-temple'
SIZE = dict(width=(8, 13), height=(5.5, 8), depth=(8, 13))
VARIANTS = ('travertine-and-clay', 'marble-and-clay')
ORDERS = ('twelve-columns', 'sixteen-columns')
KINDS = dict(paving='wall', platform='wall', stair='stair', cella='wall', lintel='beam',
             base='column', shaft='column', capital='column', entablature='beam',
             rafter='beam', tile='roof', crown='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Circular Roman sanctuary with a roofed columned ambulatory.',
                       (10, 6.5, 11), VARIANTS, KINDS, size=SIZE, lines={'column-order': ORDERS})}
FLOOR = .45
DOOR_TOP = FLOOR + 2.12
FRONT = -pi/2
CROWN = .19
ENTRY_HALF = .70
BASE_RADIUS = .235


class Tholos(Composer):
    module = sys.modules[__name__]
    SIZE = (5.5, 13)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        # Surplus width or depth belongs to the forecourt, never to an oval temple.
        roof = min(self.w, self.d)/2 - 1.05
        columns = roof - .32
        wall = columns - 1.30
        rise = min(self.h - 3.94, roof * .40 * self.vary('roof-rise', .12))
        eave = self.h - CROWN - rise
        count = 12 if verse(self.request)['column-order'] == ORDERS[0] else 16
        # The door and approach bisect a bay rather than facing a column.
        half_entry = max(pi/count, asin((ENTRY_HALF+BASE_RADIUS+.04)/columns))
        angles = [FRONT + half_entry + i*(tau-2*half_entry)/(count-1) for i in range(count)]
        return roof, columns, wall, eave, angles

    def substance(self, role, kind):
        if role == 'rafter':
            return 'oak'
        if role in ('tile', 'crown'):
            return 'terracotta'
        if role not in ('paving', 'platform', 'stair') and self.variant == VARIANTS[1]:
            return 'marble'
        return 'travertine'

    def compose(self):
        roof, columns, wall, eave, angles = self.layout()
        stone = (233, 224, 211, 255) if self.variant == VARIANTS[1] else (211, 190, 153, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(paving=(191, 174, 149, 255), platform=(201, 181, 150, 255),
                            stair=(200, 179, 146, 255), rafter=(100, 68, 44, 255),
                            tile=(165, 76, 51, 255), crown=(185, 89, 57, 255))
        self.slab('paving', -self.w/2, self.w/2, -self.d/2, self.d/2, 0, .09, module=.94)
        radius = columns+.43
        # Concentric flag bands meet on a common angular grid. A small central flag
        # closes the disk; seams in neighboring bands are offset half a sector.
        bands = ceil((radius-.34)/.73)
        count = 4*ceil(tau*radius/4/.90)
        self.drum('platform', 0, 0, .09, FLOOR, .34, sides=2*count)
        for band in range(bands):
            a = .34 + (radius-.34)*band/bands
            b = .34 + (radius-.34)*(band+1)/bands
            for i in range(count):
                t = (i+.5*(band % 2))*tau/count
                self.mesh('platform', sector_mesh(0, 0, a, b, t, t+tau/count, .09, FLOOR), band=band)
        # End each tread at the podium chord, below its surface.
        chord = (radius**2-ENTRY_HALF**2)**.5
        for i in range(3):
            self.member('stair', -ENTRY_HALF, ENTRY_HALF, .09+.12*i, .21+.12*i,
                        -radius-.78+.26*i, -chord+.012, step=i)
        cap_top = eave-.42
        beam_top = eave-.11
        # Keep a square-headed door aligned to the only stair. The lintel
        # overlaps the radial jambs; the upper wall is a continuous ring.
        gap = .61/(wall-.31)
        self.ring('cella', 0, 0, wall, .31, FLOOR, DOOR_TOP,
                  gaps=[(FRONT, gap, FLOOR, DOOR_TOP)])
        self.member('lintel', -.88, .88, DOOR_TOP, DOOR_TOP+.19, -wall, -wall+.36)
        self.ring('cella', 0, 0, wall, .31, DOOR_TOP+.19, beam_top)
        peak = self.h-CROWN
        top_radius = .16
        for i, a in enumerate(angles):
            b = angles[i+1] if i+1 < len(angles) else angles[0]+tau
            x, z = columns*cos(a), columns*sin(a)
            self.drum('base', x, z, FLOOR, FLOOR+.16, BASE_RADIUS, column=i)
            self.lathe('shaft', x, z, [(FLOOR+.16, .167), (cap_top-.17, .132)], column=i)
            self.drum('capital', x, z, cap_top-.17, cap_top, .146, .221, column=i)
            self.mesh('entablature', sector_mesh(0, 0, columns-.17, columns+.17,
                                                  a, b, cap_top, beam_top, segments=4), bay=i)
            self.roof_plane('tile', [(r*cos(t), y, r*sin(t)) for r, t, y in
                                     ((roof, a, eave), (roof, b, eave),
                                      (top_radius, b, peak), (top_radius, a, peak))],
                            thickness=.045, course=.30, piece=.38, bay=i)
            # Radial principals land above capitals. A common rafter lands
            # midway on each bay, where the polygonal eave is slightly inset.
            for j, t in enumerate((a, (a+b)/2)):
                scale = 1 if j == 0 else cos((b-a)/2)
                self.mesh('rafter', hull([(r*scale*cos(t)-s*sin(t), y-drop, r*scale*sin(t)+s*cos(t))
                                          for r, y in ((roof-.10, eave+(peak-eave)*.10/(roof-top_radius)),
                                                       (top_radius, peak))
                                          for s in (-.047, .047) for drop in (.049, .22)]), bay=i, bearing=j)
        self.drum('crown', 0, 0, peak-.12, peak+.02, .22, sides=24)
        self.drum('crown', 0, 0, peak+.02, self.h, .19, .04, sides=24)
        return self.document(dict(column_count=len(angles), cella_outer_radius=wall,
                                  column_radius=columns, eave_height=eave, entry_angle=FRONT))


def build_document(request):
    return Tholos(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'travertine', 'marble', 'terracotta', 'oak'}


def rule_checks(document, form):
    _, columns, wall, eave, angles = Tholos(document.request).layout()
    parts = document.placements
    order = [p for p in parts if p.role in ('base', 'shaft', 'capital', 'entablature', 'rafter')]
    singles = Counter((p.role, p.parameters.get('column', p.parameters.get('bay')), p.parameters.get('bearing'))
                      for p in order if p.role != 'shaft')
    expected = Counter((role, i, j) for i in range(len(angles)) for role in
                       ('base', 'capital', 'entablature', 'rafter') for j in ((0, 1) if role == 'rafter' else (None,)))
    shafts = [p for p in order if p.role == 'shaft']
    # Check the actual stack, not merely the existence of a column role.
    drums = ceil((eave-.42-.17-FLOOR-.16)/MAX_COURSE - 1e-9)
    stacks = Counter((p.parameters.get('column'), p.parameters.get('course')) for p in shafts)
    aligned = all(any(hypot(p.position[0]-columns*cos(a), p.position[2]-columns*sin(a)) < 1e-6
                      and p.parameters.get('column') == i for i, a in enumerate(angles))
                  for p in order if p.role in ('base', 'shaft', 'capital'))
    yield ('round_order', singles == expected and aligned and stacks == Counter(
           (i, j) for i in range(len(angles)) for j in range(drums)), 'The circular order has complete column stacks and roof bearings.',
           'A column drum or bearing is missing, duplicated or out of position.', [p.id for p in order])
    tiles = [p for p in parts if p.role == 'tile']
    yield ('round_roof', {p.parameters.get('bay') for p in tiles} == set(range(len(angles))),
           'The roof covers every bay.', 'A roof facet is missing.', [p.id for p in tiles])
    # Probe each bay halfway across the walk, plus the door and cella axis.
    walk = (columns+wall)/2
    midpoints = [(a+b)/2 for a, b in zip(angles, [*angles[1:], angles[0]+tau])]
    probes = [(walk*cos(a), walk*sin(a)) for a in midpoints]
    probes += [(0, -wall), (0, 0)]
    blocked = []
    for p in parts:
        (x, y, z), (w, h, d) = p.position, p.dimensions
        if y+h/2 <= FLOOR+1e-6 or y-h/2 >= DOOR_TOP-1e-6:
            continue
        for px, pz in probes:
            if abs(px-x) >= w/2+.14 or abs(pz-z) >= d/2+.14:
                continue
            # A wedge's empty bounding-box corner can project well into
            # the ambulatory. Check separation along the probe radius too.
            points = p.parameters.get('vertices')
            if points and hypot(px, pz) > 0:
                reach = max((x+w*vx)*px + (z+d*vz)*pz for vx, _, vz in points)
                if reach < px*px+pz*pz - .14*hypot(px, pz):
                    continue
            blocked.append(p.id)
            break
    yield ('walk_and_door', not blocked, 'The ambulatory and axial entry stay open.',
           'A member obstructs the walk or doorway.', blocked)
