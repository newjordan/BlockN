"""Catalan Modernista cooperative cellar: a clear nave under brick diaphragm arches."""
import math
import sys
from collections import Counter

from core.architectural_geometry import extrude_profile
from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('catalancellar', '1.0.0', 'Catalan Cooperative Cellar Architect')
PRODUCT = STYLE = 'catalan-cooperative-cellar'
SIZE = {'width': (8, 15), 'height': (7, 12), 'depth': (13, 65)}
VARIANTS = ('red-brick', 'ochre-brick')
MAX_BAY = 4.1
KINDS = dict(plinth='foundation', pier='column', wall='wall', gable='wall',
             arch='wall', lintel='beam', glass='window', prop='beam',
             purlin='beam', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(plinth='limestone', lintel='softwood', glass='window-glass',
                  prop='softwood', purlin='softwood', rafter='softwood', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'A clear wine hall under repeated parabolic brick diaphragms.',
                       (11, 8.5, 28), VARIANTS, KINDS, lines={}, size=SIZE, max_bay=MAX_BAY)}


class Cellar(Composer):
    module = sys.modules[__name__]
    SIZE = (7, 65)

    def layout(self):
        w, h, d = (number(value, key, *SIZE[key]) for key, value in zip(SIZE, (self.w, self.h, self.d)))
        end = d/2-.28
        count = math.ceil(2*end/(3.73*self.vary('bay_length', .09)))
        stations = [-end+.30+i*(2*end-.60)/count for i in range(count+1)]
        pitch = min(2.35, w*.19*self.vary('roof_rise', .12))
        return w/2, h, end, stations, pitch

    def arch_sections(self):
        x, h, _, _, pitch = self.layout()
        spring = h-pitch-1.93
        half = x-.80
        n = math.ceil(2*half/.37) | 1
        for i in range(n):
            ts = [2*j/n-1 for j in (i, i+.5, i+1)]
            outer = [((half+.38)*t, spring+(h-.78-spring)*(1-t*t)) for t in ts]
            inner = [(half*t, spring+(h-1.14-spring)*(1-t*t)) for t in reversed(ts)]
            yield outer+inner

    def profile(self, role, points, z0, z1, **tags):
        mesh = extrude_profile(points, z1-z0)
        mesh.apply_translation((0, 0, (z0+z1)/2))
        self.mesh(role, mesh, **tags)

    def compose(self):
        x, h, end, stations, pitch = self.layout()
        face = x-.27
        eave = h-pitch
        spring = eave-1.93
        brick = (157, 88, 62, 255) if self.variant == 'red-brick' else (180, 126, 81, 255)
        self.PALETTE = dict(wall=brick, gable=brick, arch=brick,
                            pier=tuple(round(c*.86) for c in brick[:3])+(255,),
                            plinth=(166, 153, 130, 255), glass=(77, 111, 117, 255),
                            tile=(128, 66, 50, 255), beam=(80, 61, 46, 255))

        def roof(at):
            return h-pitch*abs(at)/x

        def masonry(role, a, b, low, high, u, v, axis):
            self.ashlar(role, ((a+b)/2, (low+high)/2, (u+v)/2),
                        (b-a, high-low, v-u), axis=axis)

        def roof_strip(role, a, b, drop, thick, u, v):
            low, high = roof(a)-drop, roof(b)-drop
            self.profile(role, [(a, low-thick), (b, high-thick), (b, high), (a, low)], u, v)

        sections = list(self.arch_sections())
        members = [face*j/math.ceil(face/1.75) for j in range(math.ceil(face/1.75)+1)]
        purlins = sorted({*members, *(-a for a in members)})
        for frame, z in enumerate(stations):
            for side in (-1, 1):
                a, b = sorted((side*(x-1.00), side*(x-.06)))
                masonry('plinth', a, b, 0, .36, z-.30, z+.30, 'z')
                masonry('pier', a, b, .36, spring, z-.30, z+.30, 'z')
            for i, polygon in enumerate(sections):
                self.profile('arch', polygon, z-.22, z+.22, frame=frame, segment=i,
                             unit='voussoir', keystone=i == len(sections)//2)
            for a in purlins[1:-1]:
                # Uprights link the arch to the longitudinal roof members.
                contact = spring+(h-.78-spring)*(1-(a/(x-.42))**2)
                self.member('prop', a-.07, a+.07, contact-.07, roof(a)-.25, z-.085, z+.085)

        roof_bays = [-self.d/2, *stations[1:-1], self.d/2]
        for u, v in zip(roof_bays, roof_bays[1:]):
            for a in purlins:
                self.member('purlin', a-.07, a+.07, roof(a)-.29, roof(a)-.14, u, v)
            n = math.ceil((v-u)/.85)
            for j in range(n):
                z = u+(v-u)*(j+.5)/n
                for a, b in ((-x, 0), (0, x)):
                    roof_strip('rafter', a, b, .065, .10, z-.045, z+.045)
            for side in (-1, 1):
                n = math.ceil(x/.52)
                for j in range(n):
                    a, b = sorted((side*x*j/n, side*x*(j+1)/n))
                    # Break the covering into courses short enough to be laid in sections.
                    mid = u+(v-u)*(.43 if j%2 else .57)
                    for f, g in ((u, mid), (mid, v)):
                        roof_strip('tile', a, b, 0, .065, f, g)

        # Side walls have one recessed high light between each pair of buttresses.
        for side in (-1, 1):
            a, b = sorted((side*(face-.28), side*face))
            for u, v in zip([-end, *stations[1:-1]], [*stations[1:-1], end]):
                c = (u+v)/2
                sill, head = eave-2.25, eave-.93
                masonry('plinth', a, b, 0, .36, u, v, 'z')
                masonry('wall', a, b, .36, sill, u, v, 'z')
                for f, g in ((u, c-.40), (c+.40, v)):
                    masonry('wall', a, b, sill, head+.16, f, g, 'z')
                masonry('wall', a, b, head+.16, roof(face)-.26, u, v, 'z')
                self.member('lintel', a, b, head, head+.16, c-.54, c+.54)
                self.member('glass', (a+b)/2-.025, (a+b)/2+.025, sill, head, c-.40, c+.40)

        # Masonry fronts frame the wagon entrance and a stepped triplet of lights.
        for side in (-1, 1):
            u, v = sorted((side*end, side*(end-.29)))
            door = 1.31 if side < 0 else .88
            for a, b in ((-face, -door), (door, face)):
                masonry('plinth', a, b, 0, .36, u, v, 'x')
                masonry('wall', a, b, .36, 2.96, u, v, 'x')
            self.member('lintel', -door-.12, door+.12, 2.74, 2.96, u, v)
            top = roof(face)-.27
            base = 3.16
            light_scale = min(1., (top-base-.24)/1.42)
            masonry('wall', -face, face, 2.96, base, u, v, 'x')
            windows = [(-1.43, -.71, .98), (-.48, .48, 1.42), (.71, 1.43, .98)]
            last = -face
            for a, b, rise in windows:
                masonry('wall', last, a, base, top, u, v, 'x')
                head = base+rise*light_scale
                self.member('glass', a, b, base, head, (u+v)/2-.026, (u+v)/2+.026)
                self.member('lintel', a-.09, b+.09, head, head+.14, u, v)
                masonry('wall', a, b, head+.14, top, u, v, 'x')
                last = b
            masonry('wall', last, face, base, top, u, v, 'x')
            n = math.ceil(face/.42)
            for j in range(n):
                for sign in (-1, 1):
                    a, b = sorted((sign*face*j/n, sign*face*(j+1)/n))
                    self.profile('gable', [(a, top), (b, top), (b, roof(b)-.16), (a, roof(a)-.16)], u, v)
        return self.document({'frames': len(stations), 'bay_length': stations[1]-stations[0],
                              'arch_span': 2*(x-.80), 'roof_rise': pitch})


def build_document(request):
    return Cellar(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    cellar = Cellar(document.request)
    _, _, _, stations, _ = cellar.layout()
    def key(frame, segment, position):
        return frame, segment, tuple(round(value, 6) for value in position)

    sections = list(cellar.arch_sections())
    centres = [tuple((min(axis)+max(axis))/2 for axis in zip(*polygon)) for polygon in sections]
    expected = Counter(key(i, j, (*xy, z)) for i, z in enumerate(stations) for j, xy in enumerate(centres))
    arches = [p for p in document.placements if p.role == 'arch']
    actual = Counter(key(p.parameters.get('frame'), p.parameters.get('segment'), p.position) for p in arches)
    yield ('diaphragm_arches', actual == expected, 'The nave has a complete sequence of parabolic arches.',
           'A brick diaphragm has missing or displaced archwork.', [p.id for p in arches])
    # The central handling aisle runs from doorway to doorway, without posts.
    blockers = [p.id for p in document.placements if abs(p.position[0]) < p.dimensions[0]/2+.74
                and p.position[1]-p.dimensions[1]/2 < 2.55]
    yield ('clear_nave', not blockers, 'The central wagon aisle is unobstructed.',
           'Geometry obstructs the central wagon aisle.', blockers)
