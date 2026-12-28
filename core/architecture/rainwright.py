"""The Rainwrights — fantasy architecture planned around catching the monsoon.

Nine programmes share the kiln, roof jig and carpenter's shop. The palace is
set out from the central collector. The crossing grows by whole spans and
places smaller catchments on alternating landing piers, off the walking line.
The harbour sets out two streets of pile houses flanking a navigable canal.
The keep winds a stair around a many-sided open hall. The aqueduct and
civic builders share the masons, glaziers and catchment makers.
"""
import math
import sys
from itertools import pairwise

from . import castle, castleworks, rainbell, rainchecks, raincity, rainkeep, rainquay, rainrace
from .historic import Form, Voids, number, TAU
from .rainbell import Bell, point, rod
from .schema import ArchitectInfo

ARCHITECT = ArchitectInfo('rainwright', '1.1.0', 'Rainwright Architect')
STYLE = 'fantasy'
PALACE = 'rainbell-palace'
CROSSING = 'rainbell-crossing'
VARIANTS = ('kingfisher', 'firelily')
PETALS = (6, 8, 10, 12)
REQUIRED = frozenset({'funnel', 'scale', 'glint', 'leader', 'keel', 'outrigger', 'pearl',
                      'vane', 'lip', 'boot', 'spout', 'gate', 'bowl', 'curb', 'cage', 'fork', 'kite',
                      'paving', 'core_fill', 'stair', 'handrail'})
RULES = {'petals': PETALS, 'twist': [-.35, .35], 'twist_unit': 'fraction of one petal',
         'system': 'imaginary catchment architecture; not a hydraulic simulation'}
FORMS = {f.name: f for f in (
    Form(rainrace.PRODUCT, 'A high river on two orders of keyed arches with a graded ceramic race',
         (88, 38, 19), VARIANTS, (REQUIRED - {'stair', 'core_fill'}) |
         {'current', 'bank', 'pool', 'weir', 'sun', 'tide_arch', 'key', 'saddle', 'arcade', 'stop', 'shade', 'cascade'},
         parameters=('petals', 'twist', 'grade'), rules={**RULES, 'width': [62, 104], 'height': [32, 44],
             'depth': [18, 22], 'grade': [3, 10], 'grade_unit': 'mm/m', 'maximum_span': 13}),
    Form(raincity.TEMPLE, 'A lotus sanctuary with two rings of tapered columns and swept tiled eaves',
         (35, 32, 38), VARIANTS, REQUIRED | {'lotus', 'corolla', 'petal_beam'},
         parameters=('petals', 'twist'), rules={**RULES, 'width': [30, 42], 'height': [28, 39], 'depth': [34, 46]}),
    Form(raincity.CASTLE, 'A crenellated rain stronghold with four corner towers, gatehouse and great hall',
         (44, 39, 42), VARIANTS, REQUIRED | {'curtain', 'merlon', 'watch', 'gate_tower', 'great_hall', 'chamber_board'},
         parameters=('petals', 'twist'), rules={**RULES, 'width': [38, 50], 'height': [34, 45], 'depth': [38, 48]}),
    Form(raincity.CATHEDRAL, 'A buttressed storm choir with a ribbed nave, stained glass and an open apse',
         (32, 39, 50), VARIANTS, REQUIRED | {'lancet', 'choir', 'sun', 'rib', 'buttress', 'watch'},
         parameters=('petals', 'twist'), rules={**RULES, 'width': [29, 36], 'height': [34, 44], 'depth': [44, 58]}),
    Form(raincity.VILLAGE, 'A rain green enclosed by four inward-facing streets of timber houses',
         (44, 23, 43), VARIANTS, REQUIRED | {'infill', 'threshold', 'ridge', 'light', 'awning'},
         parameters=('petals', 'twist'), rules={**RULES, 'width': [38, 52], 'height': [19, 28], 'depth': [37, 51]}),
    Form(rainkeep.PRODUCT, 'A civic shell keep with an open rotunda, helical stair and four rain towers',
         (40, 36, 42), VARIANTS, REQUIRED | {'shell_wall', 'gate_tower', 'gallery_arch', 'wheel_step',
                                              'watch', 'wall_walk', 'chamber_board', 'merlon'},
         parameters=('petals', 'twist', 'hand', 'foregate'), rules={**RULES, 'hand': ['east', 'west'],
             'width': [36, 46], 'height': [32, 42],
             'depth': [36, 53], 'depth_to_width': [1., 1.17]}),
    Form(rainquay.PRODUCT, 'A two-bank canal district with market houses, rain courts and arched crossings',
         (40, 21, 39), VARIANTS, (REQUIRED - {'paving'}) | {'quay', 'threshold', 'bow', 'infill', 'light'},
         parameters=('petals', 'twist', 'bridges'), rules={**RULES, 'width': [36, 44], 'height': [18, 25],
             'depth': [32, 52], 'bridges': [1, 3], 'minimum_frontage': 7}),
    Form(PALACE, 'A five-crowned palace of inward-folded ceramic roofs and an arcaded cistern',
         (36, 32, 34), VARIANTS, REQUIRED | {'cistern', 'vault', 'gallery', 'bench'},
         parameters=('petals', 'twist'), rules={**RULES, 'width': [30, 42], 'height': [27, 38],
             'depth': [29, 42], 'depth_to_width': [.84, 1.14]}),
    Form(CROSSING, 'An inhabited bridge of branching timber bows and rain lanterns',
         (48, 19, 16), VARIANTS, REQUIRED | {'bow', 'spandrel', 'plank', 'landing'},
         parameters=('petals', 'twist'), rules={**RULES, 'width': [38, 62], 'height': [16, 23],
             'depth': [14, 18], 'maximum_span': 9}),
)}
KINDS = dict(rainkeep.KINDS | rainbell.KINDS | rainquay.KINDS | rainrace.KINDS | raincity.KINDS,
             core_fill='core', pier='pier', vault='arch', cistern='wall',
             paving='slab', stair='circulation', edging='entablature', gallery='column',
             lantern='window', bench='slab', handrail='beam', grille='beam', post='column',
             bow='beam', spandrel='beam', plank='circulation', beam='beam', landing='slab',
             seat='entablature', stringer='beam', inlay='roof')
SUBSTANCES = dict(rainkeep.SUBSTANCES | rainbell.SUBSTANCES | rainquay.SUBSTANCES | rainrace.SUBSTANCES | raincity.SUBSTANCES,
                  core_fill='flint', pier='granite', vault='sandstone',
                  paving='marble', edging='sandstone', gallery='marble', lantern='window-glass', bench='cedar',
                  handrail='hardwood', grille='bell-bronze', post='painted-timber',
                  bow='painted-timber', spandrel='hardwood', plank='cedar', beam='hardwood',
                  landing='marble', seat='sandstone', stringer='hardwood', inlay='glazed-tile')


def palette(warm):
    gold = (248, 170, 62, 255)
    dark = (97, 35, 57, 255) if warm else (28, 64, 82, 255)
    light = (250, 202, 161, 255) if warm else (219, 237, 213, 255)
    enamel = (202, 48, 67, 255) if warm else (11, 155, 151, 255)
    return dict(castle.PALETTE | rainquay.colours(warm),
                current=enamel, bank=enamel, stop=gold, pool=light, weir=light, arcade=light, saddle=light,
                cascade=enamel, shade=(239, 92, 53, 255) if warm else (28, 187, 170, 255),
                key=gold, tide_arch=light, enamel=enamel, sun=(255, 144, 47, 255), ray=gold, tie=dark,
                lotus=light, corolla=enamel, petal_beam=dark, curtain=light, great_hall=light,
                lancet=enamel, choir=light, rib=dark, buttress=light,
                lozenge=gold, spandrel_tile=enamel,
                shell_wall=light, watch=light, wheel_step=light, watch_arch=enamel, gallery_arch=enamel,
                drum_cap=gold, helical_string=dark, wheel_seat=dark, parapet=light, merlon=light,
                roof=enamel, fork=dark, kite=enamel, cinch=gold,
                scale=(245, 98, 56, 255) if warm else (41, 195, 170, 255),
                glint=(255, 190, 87, 255) if warm else (111, 222, 184, 255), lip=gold,
                keel=dark, visor=gold, cuff=gold, spout=gold, cheek=gold, bowl=light, curb=enamel, gate=light,
                drop=light, pearl=(255, 183, 64, 255),
                pendant=gold, leader=light, cage=gold, vane=gold, outrigger=dark, boot=light,
                core_fill=dark, pier=(111, 129, 136, 255), cistern=light, vault=dark, edging=gold,
                stair=light, paving=light, gallery=light, lantern=enamel, bench=dark, handrail=dark,
                grille=gold, post=dark, bow=dark, spandrel=enamel, plank=(180, 120, 71, 255),
                beam=dark, landing=light, seat=light, stringer=dark, inlay=enamel)


class Rainwright(castle.Castle):
    module = sys.modules[__name__]

    def compose(self):
        for key, size in zip(('width', 'height', 'depth'), (self.w, self.h, self.d)):
            number(size, key, *self.form.rules[key])
        self.PALETTE = palette(self.variant == 'firelily')
        self.petals = self.request.parameters.get('petals', self.pick('lobes', (8, 10, 6, 12)))
        if not isinstance(self.petals, int) or self.petals not in PETALS:
            raise ValueError(f'petals must be one of {PETALS}')
        default = self.pick('wind', (.18, -.24, .31, -.12))
        self.twist = number(self.request.parameters.get('twist', default), 'twist', -.35, .35)
        self.bells = []
        self.grade = 'standard' if self.detail == 'presentation' else 'concept'
        if self.form.name == rainrace.PRODUCT:
            rules = rainrace.compose(self)
        elif self.form.name in raincity.PROGRAMMES:
            rules = raincity.PROGRAMMES[self.form.name](self)
        elif self.form.name == rainkeep.PRODUCT:
            rules = rainkeep.compose(self)
        elif self.form.name == rainquay.PRODUCT:
            rules = rainquay.compose(self)
        else:
            rules = self.palace() if self.form.name == PALACE else self.crossing()
        return self.document(dict(**rules, collectors=self.bells, petals=self.petals, twist=self.twist))

    def bell(self, name, x, z, base, tip, r, *, principal=False, mirror=False, outlet=1, feeds_race=False):
        petals = self.petals if principal else max(6, self.petals - 2)
        sweep = (-1 if mirror else 1) * self.twist
        a = -math.pi / 2 - (.5 + sweep) * TAU / petals
        curl = (1. if self.variant == 'kingfisher' else .81) * self.vary('curl', .055)
        spec = Bell(name, base, tip, r, petals, a, sweep, curl, principal, outlet, feeds_race)
        self.bells.append(rainbell.raise_bell(self, spec, x, z))

    def rail(self, a, b, *, end_post=True):
        """Timber posts and rails with open diamond tracery between them."""
        length = math.dist(a, b)
        count = max(1, math.ceil(length / 1.58))

        def station(t, rise):
            x, y, z = (p + t * (q - p) for p, q in zip(a, b))
            return x, y + rise, z

        # Chained rails share one post (and cap) at each corner.
        for i in range(count + int(end_post)):
            x, y, z = station(i / count, .55)
            self.add('post', (x, y, z), (.105, 1.1, .105), construction='tenoned post')
            self.add('grille', (x, y + .64, z), (.145, .18, .145), construction='post cap')
        for i in range(count):
            values = (i / count, (i + .5) / count, (i + 1) / count)
            for y in (.18, 1.03):
                self.mesh('handrail', rod(station(values[0], y), station(values[2], y), .11),
                          construction='mortised rail')
                points = [station(t, rise) for t, rise in zip(values, (.6, y, .6))]
                for p, q in pairwise(points):
                    self.mesh('grille', rod(p, q, .054), construction='diamond grille')

    def stair(self, front, back, deck, width, side):
        """Rise to the deck on two oak stringers. The final tread ends flush."""
        steps = math.ceil(deck / .176)
        going, rise = (back - front) / steps, deck / steps
        if going < .25:
            raise ValueError('the landing needs a longer stair')
        start = len(self.placements)
        for j in range(steps):
            self.add('stair', (0., (j + .5) * rise, front + (j + .5) * going), (width, rise, going),
                     construction='marble tread', flight=side, step=j)
        for sign in (-1, 1):
            x = sign * (width / 2 - .14)
            self.rail((x, rise, front + going / 2), (x, deck, back - going / 2))
            for j in range(1, steps):
                z, y = front + j * going, j * rise
                height = min(2, j) * rise
                self.add('stringer', (x, y - height / 2, z + .5 * going), (.23, height, going),
                         construction='stringer notch')
                if j % 5 == 0:
                    self.stack('pier', x, 0, z + going / 2, .28, going, y - height)
        if side == 'west':
            self.turn(start, 3)
        elif side == 'east':
            self.turn(start, 1)
        return steps

    def palace(self):
        self.ratio(self.d / self.w, 'depth/width', .84, 1.14)
        high = 3.65 * self.vary('terrace', .04)
        span = min(self.w, self.d)
        reach = .134 * span
        cx, cz = self.w * .5 - reach, self.d * .5 - reach
        length = .26 * span
        front = -self.d / 2 + length
        back = self.d / 2 - .85
        edge = self.w / 2 - .84
        # A stair descends between two forward projecting galleries.
        half = .193 * self.w
        stairs = self.stair(-self.d / 2, front, high, 3.1, 'south')
        self.platform(-half, half, front, back, high)
        for side in (-1, 1):
            lo, hi = sorted((side * half, side * edge))
            self.platform(lo, hi, -back, back, high)
            self.hall(side * cx, high, side)
            self.rail((lo + .18, high, -back + .13), (hi - .18, high, -back + .13))
            self.rail((side * (half - .13), high, front + .13), (side * 1.53, high, front + .13))
            self.rail((side * (half + .13), high, -back + .17), (side * (half + .13), high, front))
            self.rail((side * (edge - .13), high, -back + .13), (side * (edge - .13), high, back - .13))
            for end in (-1, 1):
                level = .54 if end < 0 else .73
                self.bell(f'court.{side}.{end}', side * cx, end * cz, high,
                          level * self.h * self.vary(f'heights.{end}', .064), reach - .11,
                          mirror=(end * side < 0), outlet=-end)
        self.rail((-edge + .18, high, back - .13), (edge - .18, high, back - .13))
        self.bell('heart', 0, .055 * self.d, high, self.h, .306 * span, principal=True)
        # An open ambulatory surrounds the central water shaft. Leave a gap
        # at the head of the procession, not a column on its centreline.
        self.ambulatory(high, .195 * span, .36 * (self.h - high))
        return dict(typology='palace over cisterns', terrace=high, stair_treads=stairs)

    def platform(self, x0, x1, z0, z1, deck):
        """Open vaults across the short axis; cross beams between vault rows."""
        width, length = x1 - x0, z1 - z0
        mid = (x0 + x1) / 2
        beams = math.ceil((length - .76) / 3.5)
        count = math.ceil(width / 3.78)
        pitch = width / count
        for j in range(beams + 1):
            z = z0 + .38 + j * (length - .76) / beams
            v = Voids(0)
            for i in range(count):
                v.arch((i + .5 - count / 2) * pitch, .32 * pitch, 0, deck - 2.16,
                       .275, f'cistern.{i}', 'vault')
            self.run('cistern', 'x', mid, z, width, 0., deck - .62, .76, v)
        # Every flag bears on a beam, with its two ends on adjacent vault rows.
        joists = math.ceil(width / 1.28)
        for i in range(joists):
            x = x0 + (i + .5) * width / joists
            for j in range(beams):
                run = (length - .76) / beams
                self.add('beam', (x, deck - .45, z0 + .38 + (j + .5) * run), (.42, .34, run),
                         construction='longitudinal girder')
        for x in (x0 + .28, x1 - .28):
            for z in (z0 + 1.14, z1 - 1.14):
                self.core(x - .28, x + .28, 0, deck - .62, z - .38, z + .38)
        if x0 < 0 < x1:
            for a, b in ((x0, -.97), (.97, x1)):
                self.slab('paving', a, b, z0, z1, deck - .28, deck, module=1.28,
                          construction='court flags')
            # Cut distinct centre flags from the stair to the first chamber.
            end = -.10 * min(self.w, self.d)
            n = math.ceil((end - z0) / 1.23)
            for i in range(n):
                self.add('paving', (0, deck - .14, z0 + (i + .5) * (end - z0) / n),
                         (1.94, .28, (end - z0) / n), construction='processional flag', step=i)
            self.slab('paving', -.97, .97, end, z1, deck - .28, deck, module=1.28,
                      construction='court flags')
        else:
            self.slab('paving', x0, x1, z0, z1, deck - .28, deck, module=1.28,
                      construction='court flags')
        for z in (z0 + .19, z1 - .19):
            self.run('edging', 'x', mid, z, width, deck - .62, deck - .28, .38)

    def hall(self, x, deck, wing):
        """Two open meeting halls with lifted ridge ends and folded eaves."""
        length = .365 * self.d
        half = .088 * self.w
        count = math.ceil(length / 3.35)
        pitch = length / count
        eave = deck + 3.85 * self.vary('eaves', .06)
        loft = 1.93 * self.vary('ridge', .16)
        # The floor of the hall is the court surface. Each principal frame
        # and the two adjacent roof fields share their section exactly.
        def section(i, j, side):
            u = 2 * i / count - 1
            reach, lift = ((0., 1.), (.56, .29), (1., .04), (1.2, .18))[j]
            return (x + side * reach * half, eave + loft * lift + u ** 4 * .72,
                    u * length / 2)

        for i in range(count + 1):
            z = (i - count / 2) * pitch
            y = section(i, 2, 1)[1]
            for side in (-1, 1):
                cx = x + side * half
                self.lathe('gallery', cx, z, [(deck, .36), (deck + .35, .22), (y - .51, .17),
                                               (y - .3, .28)], sides=8, course=.79)
                for j in range(3):
                    p, q = [section(i, k, side) for k in (j, j + 1)]
                    self.mesh('beam', rod(p, q, .19), construction='kinked rafter', wing=wing, frame=i)
                    if i == count:
                        continue
                    end = [section(i + 1, k, side) for k in (j + 1, j)]
                    corners = [p, q, *end]
                    self.roof_plane('inlay', corners, thickness=.085, course=.68, piece=1.16,
                                    construction='hall tile', wing=wing)
                if i < count:
                    self.mesh('beam', rod(section(i, 2, side), section(i + 1, 2, side), .18, .27),
                              construction='eave purlin')
                    self.mesh('visor', rod(section(i, 3, side), section(i + 1, 3, side), .13),
                              construction='gilt eave')
                if i in (0, count):
                    self.mesh('grille', rod((x, y - .15, z), section(i, 1, side), .108),
                              construction='gable fan')
            self.add('beam', (x, y - .15, z), (half * 2 + .45, .3, .26), construction='tie beam')
            head = section(i, 0, 1)
            self.mesh('post', rod((x, y, z), head, .15), construction='king post')
            if i < count:
                self.mesh('visor', rod(head, section(i + 1, 0, 1), .18), construction='ridge roll')
        for k in (0, count):
            crest = section(k, 0, 1)
            self.drum('vane', x, crest[2], crest[1], crest[1] + .88, .18, .014,
                      sides=8, construction='hall finial')
        # Low seats run along the outer walls. Leave all doors and the
        # centre of the gallery open to the processional walk.
        for i in range(count):
            z = (i + .5 - count / 2) * pitch
            place = x + wing * (half - .27)
            for sign in (-1, 1):
                self.add('seat', (place, deck + .2, z + sign * pitch * .24), (.42, .4, .3),
                         construction='bench foot')
            self.add('bench', (place, deck + .48, z), (.56, .16, pitch - .54), construction='cedar seat')

    def ambulatory(self, base, radius, h):
        n = 2 * self.petals
        n = max(n, 2 * math.ceil(math.pi * radius / 3.1))
        n = min(n, 2 * math.floor(math.pi / (2 * math.asin(1.15 / radius))))
        head = base + h
        for i in range(n):
            a = -math.pi / 2 + TAU * (i + .5) / n
            x, _, z = point(radius, base, a)
            self.lathe('gallery', x, z + self.d * .055,
                       [(base, .40), (base + .41, .32), (head - .75, .21), (head, .39)],
                       sides=8, course=.76)
            for k in (-1, 1):
                mid = point(radius, head + .2, a + k * math.pi / n)
                self.mesh('beam', rod((x, head - 1.7, z + self.d * .055),
                                      (mid[0], head + .2, mid[2] + self.d * .055), .20),
                          construction='forked gallery brace')
        self.ring('edging', 0, self.d * .055, radius + .36, .72, head, head + .27)
        # A tiled ambulatory roof is laid as a raking annulus.
        for i in range(n * 2):
            a, b = TAU * i / (n * 2), TAU * (i + 1) / (n * 2)
            corners = [point(r, y, angle) for r, y, angle in (
                (radius - 1.56, head + 1.47, a), (radius - 1.56, head + 1.47, b),
                (radius + .83, head + .27, b), (radius + .83, head + .27, a))]
            start = len(self.placements)
            self.roof_plane('inlay', corners, piece=1.18, course=.84, rafter='beam')
            self.shift(start, 0., .055 * self.d)

    def crossing(self):
        deck = 3.45 * self.vary('abutment', .05)
        run = 6.45
        clear = self.w - 2 * (run + 1.47)
        # Odd span counts make a symmetrical navigation opening, not a post,
        # at the widest part of the stream.
        spans = 2 * math.ceil((clear / 9 - 1) / 2) + 1
        pitch = clear / spans
        stops = [(i - spans / 2) * pitch for i in range(spans + 1)]
        stairs = [self.stair(-self.w / 2, -clear / 2 - 1.47, deck, 2.7, side) for side in ('west', 'east')]
        for i, x in enumerate(stops):
            # Staggered landings keep even the widest adjacent crowns apart.
            sign = -1 if i % 2 else 1
            z = sign * self.d * .27
            self.pier(x, z, deck)
            tip = self.h if abs(x) < pitch else self.h * self.vary('sylvan', .035) * .79
            self.bell(f'pier.{i}', x, z, deck, tip, .23 * self.d - .11,
                      principal=abs(x) < pitch, mirror=x < 0, outlet=-sign)
        for i, (left, right) in enumerate(pairwise(stops)):
            self.span(left, right, deck, i)
        return dict(typology='stepped crossing', spans=spans, pitch=pitch,
                    stair_treads=sum(stairs), deck=deck)

    def pier(self, x, z, deck):
        self.core(x - .58, x + .58, 0., deck - .46, -.77, .77)
        for sign in (-1, 1):
            self.ashlar('pier', (x, (deck - .46) / 2, sign * 1.17), (1.16, deck - .46, .8))
        low, high = min(z, 0) - 1.57, max(z, 0) + 1.57
        self.ashlar('pier', (x, (deck - .46) / 2, z), (1.42, deck - .46, 1.42))
        # The two cap timbers carry both the landing and the flanking beams.
        for dx in (-.415, .415):
            self.add('beam', (x + dx, deck - .36, (low + high) / 2), (.33, .2, high - low),
                     construction='pier cap')
        self.add('landing', (x, deck - .13, 0), (2.94, .26, 1.72), construction='processional landing')
        for a, b in ((low, -.86), (.86, high)):
            for sign in (-1, 1):
                self.slab('paving', x + min(sign, 0) * 1.47, x + max(sign, 0) * 1.47,
                          a, b, deck - .26, deck, module=1.49, construction='bell landing')
        end = z + math.copysign(1.4, z)
        self.rail((x - 1.37, deck, end), (x + 1.37, deck, end))
        for dx in (-1.37, 1.37):
            self.rail((x + dx, deck, math.copysign(1.57, z)), (x + dx, deck, end - math.copysign(.16, z)))
        side = -math.copysign(1.42, z)
        self.rail((x - 1.47, deck, side), (x + 1.47, deck, side))

    def span(self, left, right, deck, index):
        # Transverse cedar planks sit on four longitudinal beams.
        length = right - left - 2.94
        n = math.ceil(length / .31)
        for i in range(n):
            self.add('plank', (left + 1.47 + length * (i + .5) / n, deck - .13, 0),
                     (length / n, .26, 3.14), span=index, step=i, construction='bridge plank')
        for z in (-1.17, -.48, .48, 1.17):
            self.add('beam', ((left + right) / 2, deck - .36, z), (right - left - 1.16, .2, .23),
                     construction='oak deck beam', span=index)
        for sign in (-1, 1):
            self.rail((left + 1.51, deck, sign * 1.42), (right - 1.51, deck, sign * 1.42))
            z = sign * 1.17
            start, end = left + .58, right - .58
            count = 2 * math.ceil((end - start) / 2.3)
            for k in range(count + 1):
                t = k / count
                y = .54 + (deck - 1.23) * (4 * t * (1 - t))
                x = start + (end - start) * t
                p = x, y, z
                if k:
                    self.mesh('bow', rod(last, p, .31, .29), construction='laminated arch',
                              span=index, side=sign, link=k - 1)
                if 0 < k < count:
                    self.add('spandrel', (x, (y + deck - .46) / 2, z), (.18, deck - .46 - y, .21),
                             construction='bow post', span=index, side=sign, joint=k)
                last = p


def build_document(request):
    return Rainwright(request).compose()


def random_controls(product, rng):
    if product in raincity.PROGRAMMES or product == rainrace.PRODUCT:
        sizes = {k: rng.randint(*FORMS[product].rules[k]) for k in ('width', 'height', 'depth')}
        params = dict(petals=rng.choice(PETALS), twist=round(rng.uniform(-.33, .33), 2))
        if product == rainrace.PRODUCT:
            params['grade'] = rng.randint(3, 10)
        return dict(**sizes, parameters=params)
    if product == rainquay.PRODUCT:
        return dict(width=rng.randint(36, 44), height=rng.randint(18, 25), depth=rng.randint(32, 52),
                    parameters={'petals': rng.choice(PETALS), 'twist': round(rng.uniform(-.33, .33), 2),
                                'bridges': rng.randint(1, 3)})
    if product == rainkeep.PRODUCT:
        width = rng.randint(36, 46)
        depth = round(width * rng.uniform(1.02, 1.14))
        height = rng.randint(32, 42)
        return dict(width=width, height=height, depth=depth,
                    parameters={'petals': rng.choice(PETALS), 'twist': round(rng.uniform(-.33, .33), 2),
                                'hand': rng.choice(('east', 'west'))})
    elif product == PALACE:
        width = rng.randint(31, 40)
        depth = round(width * rng.uniform(.94, 1.04))
        height = rng.randint(28, 37)
    else:
        width, height, depth = rng.randint(38, 62), rng.randint(16, 23), rng.randint(14, 18)
    return dict(width=width, height=height, depth=depth,
                parameters={'petals': rng.choice(PETALS), 'twist': round(rng.uniform(-.33, .33), 2)})


def rule_checks(document, form):
    yield from castleworks.checks(document.placements)
    if form.name == rainrace.PRODUCT:
        yield from rainrace.checks(document.placements)
        seats = {p.parameters['buttress'] for p in document.placements if 'buttress' in p.parameters}
        yield from rainchecks.checks(document.placements, False, expected=1 + len(seats), feeder=rainrace.FEEDER)
        return
    if form.name in raincity.PROGRAMMES:
        yield from raincity.checks(document.placements, form.name)
        yield from rainchecks.checks(document.placements, False, expected=raincity.COLLECTORS[form.name])
        return
    if form.name == rainkeep.PRODUCT:
        yield from rainkeep.checks(document.placements)
        if document.metadata['rainwright_rules'].get('foregate'):
            from .siege_gate import intact as siege_intact
            yield ('foregate', siege_intact(document.placements, document.request.depth),
                   'Siege galleries accessible.', 'Broken siege gate or blocked route.', [])
        if document.metadata['rainwright_rules'].get('north_range'):
            from .mural import intact
            yield ('north_range', intact(document.placements, document.request.depth/2-.5),
                   'North hall has open flues, drains and loops.', 'Broken north range.', [])
    if form.name == rainquay.PRODUCT:
        yield from rainquay.checks(document)
    yield from rainchecks.checks(document.placements, form.name in (CROSSING, rainquay.PRODUCT),
                                 form.name == rainquay.PRODUCT)
