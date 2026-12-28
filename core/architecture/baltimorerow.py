"""Baltimore brick rowhouses with marble stoops and a continuous street cornice."""
from math import ceil
from random import Random
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('baltimorerow', '1.0.0', 'Baltimore Marble Stoop Row Architect')
PRODUCT = STYLE = 'baltimore-marble-stoop-row'
VARIANTS = ('red-brick-and-ivory', 'plum-brick-and-cream')
CORNICES = ('bracketed-timber', 'corbelled-brick')
KINDS = dict(brick='wall', stoop='foundation', lintel='beam', sill='wall', sash='window',
             glass='panel', joist='beam', roof='roof', cornice='wall', accent='wall')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(stoop='marble', lintel='limestone', sill='marble', sash='softwood',
                  glass='window-glass', joist='softwood', roof='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Attached brick houses with marble stoops and a continuous street cornice.',
                       (12., 7.2, 9.), VARIANTS, KINDS, lines={'cornice': CORNICES},
                       size=dict(width=(7.2, 24.), height=(6.7, 10.3), depth=(7., 12.)))}
random_controls = controls_for(sys.modules[__name__])

DOOR = .94
LANDING = .54
DOOR_HEAD = LANDING + 2.16
WALL = .24


def spans(a, b, pitch, stagger=False):
    if b-a > 1e-7:
        yield from _bond(a, b, ceil((b-a)/pitch), stagger)


class BaltimoreRow(Poem):
    module = sys.modules[__name__]
    SIZE = (6.7, 24.)

    def bays(self):
        count = max(2, min(int(self.w/3.45), round(self.w/(3.96*self.vary('lot-width', .05)))))
        return list(_bond(-self.w/2, self.w/2, count, False))

    def substance(self, role, kind):
        if role in ('cornice', 'accent'):
            return 'softwood' if self.line('cornice') == CORNICES[0] else DEFAULT_SUBSTANCE
        return super().substance(role, kind)

    def compose(self):
        plum = self.variant == VARIANTS[1]
        brick = (111, 66, 63, 255) if plum else (151, 68, 49, 255)
        trim = (224, 198, 156, 255) if plum else (232, 223, 197, 255)
        timber = self.line('cornice') == CORNICES[0]
        self.PALETTE = dict(brick=brick, stoop=(225, 222, 215, 255), lintel=trim, sill=trim,
                            sash=trim, glass=(65, 96, 104, 210), joist=(111, 83, 59, 255),
                            roof=(51, 54, 54, 255), cornice=trim if timber else brick,
                            accent=trim if timber else brick)
        front, rear = -self.d/2+1.28, self.d/2
        roof_front = self.h-.51
        drop = self.vary('roof-fall', .12)*(rear-front)*.028
        levels = 2 if self.h < 9.35 else 3
        story = (roof_front-LANDING)/levels
        bays = self.bays()
        tones = Random(f"{self.request.seed}:baltimore-brick-tones")

        def roof_y(z):
            return roof_front-drop*(z-front)/(rear-front)

        def brickwork(x0, x1, y0, y1, z0, z1, **params):
            for k, (s, t) in enumerate(spans(y0, y1, .08)):
                for l, r in spans(x0, x1, .24, bool(k%2)):
                    self.member('brick', l, r, s, t, z0, z1, course=k, **params)
                    tone = tones.choice((-11, -5, 0, 4, 8))
                    self.placements[-1].material = tuple(c+tone for c in brick[:3]) + (255,)

        def elevation(a, b, holes, z0, z1, top, lot):
            cuts = sorted({0., top, *(y for _, _, lo, hi in holes for y in (lo, hi))})
            for lo, hi in zip(cuts, cuts[1:]):
                x = a
                for l, r, foot, head in sorted(holes):
                    if foot <= lo and hi <= head:
                        brickwork(x, l, lo, hi, z0, z1, lot=lot)
                        x = r
                brickwork(x, b, lo, hi, z0, z1, lot=lot)

        def window(x, y, z, lot):
            l, r, top = x-.40, x+.40, y+1.46
            self.member('glass', l, r, y, top, z-.008, z+.008, lot=lot)
            for t in (l+.023, x, r-.023):
                self.member('sash', t-.023, t+.023, y, top, z-.027, z+.027, lot=lot)
            for t in (y+.023, y+.73, top-.023):
                self.member('sash', l, r, t-.023, t+.023, z-.027, z+.027, lot=lot)
            return l, r, y, top

        for i, (a, b) in enumerate(bays):
            door, middle, outer = a+.87, (a+b)/2+.14, b-.66
            holes = [(door-DOOR/2, door+DOOR/2, LANDING, DOOR_HEAD)]
            backs = []
            for j in range(levels):
                y = LANDING+j*story+.70
                for x in ((middle, outer) if j == 0 else (door, middle, outer)):
                    holes.append(window(x, y, front+.08, i))
                for x in (door, outer):
                    backs.append(window(x, y, rear-.08, i))
            elevation(a, b, holes, front, front+WALL, roof_front, i)
            elevation(a, b, backs, rear-WALL, rear, roof_front-drop, i)
            for openings, z0, z1 in ((holes, front-.055, front+.09), (backs, rear-.12, rear)):
                for l, r, lo, hi in openings:
                    self.member('lintel', l-.07, r+.07, hi, hi+.13, z0, z1, lot=i)
                    if lo != LANDING:
                        self.member('sill', l-.06, r+.06, lo-.085, lo, z0, z1, lot=i)
            for j in range(3):
                start = -self.d/2+j*.29
                self.member('stoop', door-.60, door+.60, 0., (j+1)*LANDING/3,
                            start, front if j == 2 else start+.29, lot=i, step=j)
            for z0, z1 in spans(front+WALL, rear-WALL, .49):
                z = (z0+z1)/2
                for j in range(levels):
                    y = LANDING+j*story
                    self.member('joist', a, b, y-.18, y, z-.04, z+.04, lot=i)

                self.mesh('joist', hull([(x, roof_y(t)+offset, t) for x in (a, b)
                                         for t in (z-.04, z+.04) for offset in (-.24, -.06)]), lot=i)

            for l, r in spans(a, b, .20):
                for z0, z1 in spans(front, rear, 3.6):
                    self.mesh('roof', hull([(x, roof_y(z)+offset, z) for x in (l, r)
                                            for z in (z0, z1) for offset in (-.06, 0.)]), lot=i)
            for x in (a+.22, b-.22, *(t for t in (door, middle, outer))):
                self.member('accent', x-.055, x+.055, roof_front+.055, self.h-.13,
                            front-.15 if timber else front-.075, front+.055, lot=i)
            for j, (lo, hi) in enumerate(spans(roof_front, self.h, .13)):
                reach = (.06 if j == 0 else .10 if j < 3 else .19) if timber else .035*(j+1)
                for l, r in spans(a, b, 1.8 if timber else .24, bool(j%2)):
                    self.member('cornice', l, r, lo, hi, front-reach, front+WALL, lot=i)

        # Each interior party line is built once, not as two overlapping side walls.
        lines = [(-self.w/2, -self.w/2+WALL), *((b-WALL/2, b+WALL/2) for _, b in bays[:-1]),
                 (self.w/2-WALL, self.w/2)]
        for index, (a, b) in enumerate(lines):
            for j, (lo, hi) in enumerate(spans(0., roof_front-drop-.08, .12)):
                for z0, z1 in spans(front+WALL, rear-WALL, .32, bool(j%2)):
                    self.member('brick', a, b, lo, hi, z0, z1, party=index, course=j)
            for z0, z1 in spans(front+WALL, rear-WALL, .32):
                self.mesh('brick', hull([(x, y, z) for x in (a, b) for z in (z0, z1)
                                         for y in (roof_front-drop-.08, roof_y(z))]), party=index)
        return self.document(dict(lots=len(bays), stories=levels, door_width=DOOR, cornice=self.line('cornice')))


def build_document(request):
    return BaltimoreRow(request).compose()


def rule_checks(document, _form):
    row = BaltimoreRow(document.request)
    front = -row.d/2+1.28
    blocked = [p.id for p in document.placements if p.role == 'brick'
               and p.position[2]-p.dimensions[2]/2 < front+WALL/2
               and p.position[1]+p.dimensions[1]/2 > LANDING+1e-6
               and p.position[1]-p.dimensions[1]/2 < DOOR_HEAD-1e-6
               and any(abs(p.position[0]-a-.87) < (p.dimensions[0]+DOOR)/2-1e-6
                       for a, _ in row.bays())]
    yield ('stoop_entries', not blocked, 'The marble stoops lead to clear entry openings.',
           'Brickwork obstructs a stoop entry.', blocked)
