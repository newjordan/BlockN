"""Roman domestic peristyle: four colonnaded walks around an open court."""
from collections import Counter
from math import ceil
import sys

from trimesh.creation import cylinder

from .historic import Composer, Voids, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('peristyle', '1.0.0', 'Roman Domestic Peristyle Architect')
PRODUCT = STYLE = 'roman-domestic-peristyle'
SIZE = {'width': (9, 16), 'height': (4, 6), 'depth': (10, 20)}
VARIANTS = ('limestone-and-terracotta', 'marble-and-terracotta')
KINDS = dict(wall='wall', paver='floor', base='column', drum='column', capital='column',
             architrave='beam', rafter='rafter', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Four tiled porticoes with drum-built columns enclosing an open Roman court.',
                       (12, 4.5, 15), VARIANTS, KINDS, size=SIZE,
                       lines={'gallery-depth': ('compact', 'deep')})}


class Peristyle(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 20)
    TIMBER_KINDS = frozenset(('beam', 'rafter'))
    PALETTE = dict(wall=(178, 123, 93, 255), paver=(170, 157, 130, 255),
                   tile=(167, 73, 48, 255), architrave=(115, 79, 53, 255),
                   rafter=(118, 81, 51, 255))

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        gallery = 2.25 if verse(self.request)['gallery-depth'] == 'deep' else 1.76
        setback = gallery-.30
        pitch = 2.18*self.vary('bay-pitch', .10)
        bays = tuple(ceil((length-2*setback)/pitch)
                     for length in (self.w, self.d, self.w, self.d))
        return gallery, bays, .66*self.vary('roof-fall', .15)

    def column_head(self, gallery, fall):
        return self.h-(gallery-.30)/gallery*fall-.37

    def drum_courses(self, head):
        return ceil((head-.46)/.51)

    def point(self, side, u, t):
        """Clockwise interpolation on the rectangle inset by t; corners are shared."""
        x, z = self.w/2-t, self.d/2-t
        return (((2*u-1)*x, -z), (x, (2*u-1)*z),
                ((1-2*u)*x, z), (-x, (1-2*u)*z))[side]

    def substance(self, role, kind):
        if kind in self.TIMBER_KINDS:
            return 'oak'
        if role == 'wall':
            return 'fired-clay-brick'
        if role == 'tile':
            return 'terracotta'
        return 'marble' if kind == 'column' and self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        g, bays, fall = self.layout()
        setback = g-.30
        x, z = self.w/2, self.d/2
        self.PALETTE = {**self.PALETTE, **dict.fromkeys(('base', 'drum', 'capital'),
                         (235, 226, 213, 255) if self.variant == VARIANTS[1] else (211, 190, 153, 255))}
        door = Voids(.15)
        door.rect(0, 1.42, .15, 2.46, 'court-entry')
        self.shell('wall', -x, x, -z, z, .15, self.h-.24, .30, openings={'f': door.specs})
        for row, (a, b) in enumerate(_bond(-z, z, ceil(self.d/.58), False)):
            for c, d in _bond(-x, x, ceil(self.w/.71), row % 2):
                self.member('paver', c, d, 0, .15, a, b)

        def top(t):
            return self.h-t/g*fall

        head = self.column_head(g, fall)
        courses = self.drum_courses(head)
        for side, n in enumerate(bays):
            def panel(role, ua, ub, a, b, low, high, *, level_at=None, **tags):
                self.mesh(role, hull([(px, top(t if level_at is None else level_at)+dy, pz)
                                      for t in (a, b) for u in (ua, ub)
                                      for px, pz in (self.point(side, u, t),)
                                      for dy in (low, high)]), side=side, **tags)

            for j in range(n):
                cx, cz = self.point(side, j/n, setback)
                # The last column belongs to the next side, so corner stacks are never doubled.
                def stone(role, radius, low, high, **tags):
                    part = cylinder(radius, height=high-low, sections=24)
                    part.apply_transform([[1, 0, 0, cx], [0, 0, 1, (low+high)/2],
                                          [0, -1, 0, cz], [0, 0, 0, 1]])
                    self.mesh(role, part, side=side, bay=j, **tags)

                stone('base', .235, .15, .32)
                for k, (a, b) in enumerate(_bond(.32, head-.14, courses, False)):
                    stone('drum', .17-.025*k/courses, a, b, course=k, unit='drum')
                stone('capital', .226, head-.14, head)
                panel('architrave', j/n, (j+1)/n, setback-.12, setback+.12, -.37, -.20, level_at=setback, bay=j)

            length = self.w if side % 2 == 0 else self.d
            rafters = ceil(length/.65)
            for j in range(rafters):
                u = (j+.5)/rafters
                panel('rafter', u-.045/length, u+.045/length, .16, g, -.24, -.09)
            # Mitered roof sectors use the same inset corners at every course.
            for row, (a, b) in enumerate(_bond(0, g, ceil(g/.34), False)):
                for u, v in _bond(0, 1, ceil((length-2*a)/.34), row % 2):
                    panel('tile', u, v, a, b, -.09, 0, course=row)
        return self.document({'gallery_depth': g, 'bays_by_side': bays, 'roof_fall': fall,
                              'drum_courses': courses})


def substances_for(form):
    return {'oak', 'terracotta', 'fired-clay-brick', 'marble', 'limestone'}


def build_document(request):
    return Peristyle(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    arch = Peristyle(document.request)
    g, bays, fall = arch.layout()
    courses = arch.drum_courses(arch.column_head(g, fall))
    expected = Counter((s, j, k) for s, n in enumerate(bays) for j in range(n) for k in range(courses))
    drums = [p for p in document.placements if p.role == 'drum']
    actual = Counter(tuple(p.parameters.get(key) for key in ('side', 'bay', 'course')) for p in drums)
    yield ('complete_colonnade', actual == expected, 'Every column has its complete stack of drums.',
           'A column drum is missing or duplicated.', [p.id for p in drums])
    # The plan checks the unobstructed court interior above the pavement independently of role labels.
    blockers = [p.id for p in document.placements
                if abs(p.position[0]) < arch.w/2-g-.01+p.dimensions[0]/2
                and abs(p.position[2]) < arch.d/2-g-.01+p.dimensions[2]/2
                and p.position[1]+p.dimensions[1]/2 > .16]
    yield ('open_court', not blockers, 'The central court is open to the sky.',
           'A member intrudes into the central court.', blockers)
