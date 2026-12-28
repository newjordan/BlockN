"""Bologna-inspired masonry street portico, built one bay at a time."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('bologna', '1.0.0', 'Bologna Street Portico Architect')
PRODUCT = STYLE = 'bologna-masonry-street-portico'
SIZE = dict(width=(3., 5.), height=(4.8, 6.4), depth=(7.5, 21.))
VARIANTS = ('ochre-and-red-brick', 'rose-and-pale-stone')
PROFILES = ('round-arch', 'low-arch')
KINDS = dict(paving='floor', plinth='column', pier='column', impost='beam',
             voussoir='wall', spandrel='wall', fascia='beam', backing='wall',
             shutter='door', rafter='beam', tile='roof')
MATERIALS = ('limestone', 'fired-clay-brick', 'lime-plaster', 'oak', 'terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Walk-through Bolognese arcade with a continuous tiled canopy.',
                       (3.8, 5.3, 12.), VARIANTS, KINDS, size=SIZE, lines={'arch': PROFILES})}
FLOOR = .14
PIER = .52
RING = .23


class Bologna(Composer):
    module = sys.modules[__name__]
    SIZE = (3., 21.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        span = self.d-.78
        bays = ceil(span/(3.15*self.vary('bay-module', .09)))
        pitch = span/bays
        half = (pitch-PIER)/2
        rise = half if verse(self.request)['arch'] == PROFILES[0] else .59*half
        band = self.h-.29*self.w-.28
        spring = band-rise-RING-.13
        stations = tuple(-span/2+i*pitch for i in range(bays+1))
        return self.w/2-.32, stations, half, rise, spring, band

    def substance(self, role, kind):
        if role in ('paving', 'plinth', 'impost') or (role == 'voussoir' and self.variant == VARIANTS[1]):
            return 'limestone'
        if role in ('pier', 'voussoir', 'backing'):
            return 'fired-clay-brick'
        if role == 'tile':
            return 'terracotta'
        if role in ('rafter', 'shutter'):
            return 'oak'
        return 'lime-plaster'

    def compose(self):
        face, stations, half, rise, spring, band = self.layout()
        rose = self.variant == VARIANTS[1]
        plaster = (204, 146, 131, 255) if rose else (222, 165, 90, 255)
        brick = (151, 86, 68, 255) if rose else (158, 77, 51, 255)
        stone = (218, 198, 166, 255)
        self.PALETTE = dict.fromkeys(KINDS, plaster)
        self.PALETTE.update(pier=brick, voussoir=stone if rose else brick, plinth=stone,
                            impost=stone, fascia=stone, paving=(158, 147, 131, 255),
                            shutter=(69, 91, 77, 255), rafter=(97, 63, 45, 255), tile=(151, 73, 49, 255))
        w, d = self.w/2, self.d/2
        self.slab('paving', -w, w, -d, d, 0, FLOOR, module=.62)
        for i, z in enumerate(stations):
            self.member('plinth', face-.31, face+.31, FLOOR, .47, z-.31, z+.31, station=i)
            courses = ceil((spring-.59)/.076)
            for j in range(courses):
                y0 = .47+j*(spring-.59)/courses
                y1 = .47+(j+1)*(spring-.59)/courses
                cut = z+(.07 if j % 2 else -.07)
                for a, b in ((z-PIER/2, cut-.002), (cut+.002, z+PIER/2)):
                    self.member('pier', face-.24, face+.24, y0, y1, a, b)
            self.member('impost', face-.275, face+.275, spring-.12, spring, z-.28, z+.28)

        def backing(a, b, bottom):
            self.run('backing', 'z', (a+b)/2, -w+.155, b-a, bottom, self.h-.17, .31)

        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            center = (a+b)/2
            count = max(9, ceil(pi*half/.24) | 1)
            for k in range(count):
                t, u = pi*k/count, pi*(k+1)/count

                def point(angle, thickness):
                    return ((half+thickness)*cos(angle), spring+(rise+thickness)*sin(angle))

                polygon = [point(t, RING), point(u, RING), point(u, 0), point(t, 0)]
                self.mesh('voussoir', oriented_profile(polygon, .48, 'z', center, face),
                          unit='voussoir', bay=i, index=k, keystone=k == count//2)
                (x0, y0), (x1, y1) = polygon[:2]
                self.mesh('spandrel', oriented_profile([(x0, y0), (x1, y1), (x1, band),
                                                        (x0, band)], .43, 'z', center, face), bay=i)
            # Recessed shop doors in the rear wall, never in the pedestrian path.
            for c, e in ((-d if i == 0 else a, center-.48),
                         (center+.48, d if i == len(stations)-2 else b)):
                backing(c, e, FLOOR)
            backing(center-.48, center+.48, FLOOR+2.18)
            for j in range(8):
                z = center-.48+j*.12
                self.member('shutter', -w+.05, -w+.11, FLOOR, FLOOR+2.18, z, z+.116)

        courses = ceil((band-spring)/.45)
        for z in stations:
            for j in range(courses):
                y0, y1 = (spring+(band-spring)*i/courses for i in (j, j+1))
                self.member('spandrel', face-.215, face+.215, y0, y1, z-.032, z+.032)
        self.member('fascia', face-.28, face+.28, band, band+.17, -d, d)
        rear = -w+.10
        self.roof_plane('tile', [(rear,self.h,-d), (rear,self.h,d),
                                 (w,self.h-.29*self.w,d), (w,self.h-.29*self.w,-d)],
                        thickness=.038, course=.29, piece=.34, rafter='rafter',
                        spacing=.57, section=(.085,.15))
        return self.document(dict(bays=len(stations)-1, arch_profile=verse(self.request)['arch'],
                                  spring_height=spring, roof_fall=.29*self.w))


def build_document(request):
    return Bologna(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return set(MATERIALS)


def rule_checks(document, form):
    model = Bologna(document.request)
    face, stations, _, _, _, _ = model.layout()
    keys = [p for p in document.placements if p.role == 'voussoir' and p.parameters.get('keystone')]
    yield ('bay_keystones', Counter(p.parameters.get('bay') for p in keys) == Counter(range(len(stations)-1)),
           'Each street bay has one keystone.', 'A bay has a missing or duplicate keystone.', [p.id for p in keys])
    # A continuous standing-height strip runs parallel to the street.
    blocked = []
    for p in document.placements:
        x, y, _ = p.position
        dx, dy, _ = p.dimensions
        if (x-dx/2 < face-.42 and x+dx/2 > -model.w/2+.43
                and y-dy/2 < FLOOR+2.1 and y+dy/2 > FLOOR+1e-6):
            blocked.append(p.id)
    yield ('covered_public_walk', not blocked, 'The arcade is walkable from both ends.',
           'A member obstructs the pedestrian strip.', blocked)
