"""Roman rectangular updraft tile kiln, shown open above the firing floor."""
from collections import Counter
from math import asin, ceil, cos, pi, sin
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('figlina', '1.0.0', 'Roman Updraft Tile Kiln Architect')
PRODUCT = STYLE = 'roman-updraft-tile-kiln'
SIZE = {'width': (2.6, 4.2), 'height': (2.9, 4.3), 'depth': (3.2, 7.2)}
VARIANTS = ('red-brick-and-tuff', 'buff-brick-and-limestone')
PATTERNS = ('close-spaced', 'wide-spaced')
KINDS = dict(hearth='floor', shell='wall', skewback='wall', voussoir='wall', backing='wall', grate='floor')
FORMS = {PRODUCT: form(PRODUCT, 'Roman tile kiln with a stoking opening and vented firing floor.',
                       (3.4, 3.5, 5.2), VARIANTS, KINDS, size=SIZE,
                       lines={'flue-rhythm': PATTERNS})}
WALL, BASE, RIB, DECK, PORT = .34, .18, .24, .13, .11


class Figlina(Composer):
    module = sys.modules[__name__]
    SIZE = (2.6, 7.2)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x = self.w/2-WALL
        # Depressed segmental arch: a radius larger than the half-span limits its rise.
        radius = 1.38*x
        angle = asin(x/radius)
        start, end = -self.d/2, self.d/2-WALL
        narrow = verse(self.request)['flue-rhythm'] == PATTERNS[0]
        bays = ceil((end-start-RIB)/((.68 if narrow else .90)*self.vary('rib-pitch', .07)))
        ribs = [start+RIB/2+(end-start-RIB)*i/bays for i in range(bays+1)]
        lanes = ceil(2*x/(.49 if narrow else .63))
        gaps = [-x+2*x*i/lanes for i in range(1, lanes)]
        return x, radius, angle, start, end, ribs, gaps

    def substance(self, role, kind):
        if role == 'shell':
            return 'tuff' if self.variant == VARIANTS[0] else 'limestone'
        return 'fired-clay-brick'

    def grate(self):
        x, _, _, start, end, ribs, gaps = self.layout()
        cuts = [-x, *(c for g in gaps for c in (g-PORT/2, g+PORT/2)), x]
        beds = [start, *ribs, end]
        for lane, (a, b) in enumerate(zip(cuts, cuts[1:])):
            for bay, (c, d) in enumerate(zip(beds, beds[1:])):
                if lane % 2 == 0 or bay in (0, len(beds)-2):
                    yield lane, bay, 0, a, b, c, d
                else:
                    yield lane, bay, 0, a, b, c, c+RIB/2
                    yield lane, bay, 1, a, b, d-RIB/2, d

    def compose(self):
        x, radius, angle, _, end, ribs, gaps = self.layout()
        red = self.variant == VARIANTS[0]
        clay = (168, 85, 60, 255) if red else (190, 147, 91, 255)
        self.PALETTE = dict(hearth=(107, 76, 65, 255), shell=(154, 134, 109, 255) if red
                            else (199, 183, 152, 255), skewback=clay, voussoir=clay, backing=clay, grate=clay)
        deck = self.h-.76-DECK
        center = deck-.10-radius
        strips = ceil(self.w/.42)
        for i in range(strips):
            self.ashlar('hearth', ((i+.5)*self.w/strips-self.w/2, BASE/2, 0),
                        (self.w/strips, BASE, self.d), axis='z')
        for side in (-1, 1):
            self.ashlar('shell', (side*(x+WALL/2), (BASE+self.h)/2, 0),
                        (WALL, self.h-BASE, self.d), axis='z')
        self.ashlar('shell', (0, (BASE+self.h)/2, end+WALL/2),
                    (2*x, self.h-BASE, WALL), axis='x')
        count = ceil(2*radius*angle/.27) | 1
        inner = radius-.22
        for rib, z in enumerate(ribs):
            inner_x = inner*sin(angle)
            inner_y = center+inner*cos(angle)
            rise = center+radius*cos(angle)-inner_y
            for side in (-1, 1):
                # The springer's sloping bed carries the arch without relying on a wall-edge contact.
                self.ashlar('skewback', (side*(x+inner_x)/2, (BASE+inner_y)/2, z),
                            (x-inner_x, inner_y-BASE, RIB), axis='z', rib=rib, side=side)
                bed = [(side*inner_x, inner_y), (side*x, inner_y), (side*x, inner_y+rise)]
                self.mesh('skewback', oriented_profile(bed, RIB, 'x', 0, z), rib=rib, side=side)
            for i in range(count):
                t, u = (-angle+2*angle*j/count for j in (i, i+1))
                a, b = (radius*sin(k) for k in (t, u))
                y, v = (center+radius*cos(k) for k in (t, u))
                stone = [(a, y), (b, v), (inner*sin(u), center+inner*cos(u)),
                         (inner*sin(t), center+inner*cos(t))]
                self.mesh('voussoir', oriented_profile(stone, RIB, 'x', 0, z),
                          rib=rib, joint=i, unit='voussoir')
                self.mesh('backing', oriented_profile([(a, y), (b, v), (b, deck), (a, deck)],
                                                      RIB, 'x', 0, z), rib=rib, joint=i)
        for lane, bay, endpiece, a, b, c, d in self.grate():
            self.member('grate', a, b, deck, deck+DECK, c, d,
                        lane=lane, bay=bay, endpiece=endpiece)
        return self.document({'support_arches': len(ribs), 'floor_ports': len(gaps)*(len(ribs)-1),
                              'flue_rhythm': verse(self.request)['flue-rhythm']})


def substances_for(form):
    return {'fired-clay-brick', 'tuff', 'limestone'}


def build_document(request):
    return Figlina(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    kiln = Figlina(document.request)
    _, radius, angle, _, _, ribs, gaps = kiln.layout()
    count = ceil(2*radius*angle/.27) | 1
    stones = [p for p in document.placements if p.role in ('voussoir', 'backing')]
    actual = Counter((p.role, p.parameters.get('rib'), p.parameters.get('joint')) for p in stones)
    expected = Counter((role, i, j) for role in ('voussoir', 'backing')
                       for i in range(len(ribs)) for j in range(count))
    yield ('figlina_complete_arches', actual == expected, 'Each support arch has its stones and backing.',
           'Support arch members are missing or duplicated.', [p.id for p in stones])
    deck = kiln.h-.76-DECK
    tiles = [p for p in document.placements if p.role == 'grate']
    expected_tiles = Counter((lane, bay, piece, tuple(round(v, 6) for v in
                              ((a+b)/2, deck+DECK/2, (c+d)/2, b-a, DECK, d-c)))
                             for lane, bay, piece, a, b, c, d in kiln.grate())
    actual_tiles = Counter((p.parameters.get('lane'), p.parameters.get('bay'), p.parameters.get('endpiece'),
                            tuple(round(v, 6) for v in (*p.position, *p.dimensions))) for p in tiles)
    yield ('figlina_fitted_grate', actual_tiles == expected_tiles, 'Firing-floor tiles fit their bearings.',
           'Firing-floor tiles are missing, duplicated or out of position.', [p.id for p in tiles])
    ports = [(x-PORT/2, x+PORT/2, a+RIB/2, b-RIB/2)
             for x in gaps for a, b in zip(ribs, ribs[1:])]
    blocked = []
    for p in document.placements:
        x, y, z = p.position
        w, h, d = (v/2 for v in p.dimensions)
        if y+h <= deck+1e-6 or y-h >= deck+DECK-1e-6:
            continue
        if any(x+w > a+1e-6 and x-w < b-1e-6 and z+d > c+1e-6 and z-d < e-1e-6
               for a, b, c, e in ports):
            blocked.append(p.id)
    yield ('figlina_open_floor_ports', not blocked, 'Flue ports pass through the firing floor.',
           'A member obstructs one or more flue ports.', blocked)
