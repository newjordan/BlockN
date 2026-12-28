"""North Welsh slate-quarry workers' cottages, built as a shared-wall row."""
from math import ceil
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('quarryrow', '1.0.0', 'Welsh Slate Quarry Row Architect')
PRODUCT = STYLE = 'welsh-slate-quarry-row'
VARIANTS = ('grey-rubble-and-blue-slate', 'buff-stone-and-purple-slate')
STACKS = ('shared-stack', 'individual-stack')
KINDS = dict(sill='foundation', wall='wall', lintel='beam', sash='window',
             glass='panel', rafter='beam', slate='roof', ridge='roof', stack='wall')
DEFAULT_SUBSTANCE = 'sandstone'
SUBSTANCES = dict(slate='slate', ridge='slate', sash='softwood', glass='window-glass', rafter='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'A continuous slate roof over a row of one-door quarry cottages.',
                       (14., 5.8, 5.8), VARIANTS, KINDS, lines={'chimneys': STACKS},
                       size=dict(width=(7., 28.), height=(5.4, 6.5), depth=(5., 7.)))}
random_controls = controls_for(sys.modules[__name__])


def courses(lo, hi, size, stagger=False):
    return _bond(lo, hi, ceil((hi-lo)/size), stagger)


class QuarryRow(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 28.)

    def layout(self):
        count = max(2, round(self.w/(3.55*self.vary('cottage-width', .025))))
        return list(_bond(-self.w/2, self.w/2, count, False))

    def compose(self):
        buff = self.variant == VARIANTS[1]
        stone = (157, 132, 103, 255) if buff else (112, 111, 106, 255)
        slate = (91, 76, 99, 255) if buff else (63, 78, 91, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(slate=slate, ridge=slate, rafter=(91, 66, 46, 255),
                            sash=(220, 213, 190, 255), glass=(95, 133, 146, 150))
        bays = self.layout()
        d, wall = self.d/2, .34
        zface = d-.13
        crest = self.h-.85
        rise = min(d*.67*self.vary('pitch', .08), crest-2.40)

        def roof(z):
            return crest-rise*abs(z)/d

        def stonework(role, x0, x1, y0, y1, z0, z1, **extra):
            for i, (lo, hi) in enumerate(courses(y0, y1, .24)):
                for a, b in courses(x0, x1, .53, bool(i%2)):
                    for c, f in courses(z0, z1, .53, bool(i%2)):
                        self.member(role, a, b, lo, hi, c, f, **extra)

        for i, (a, b) in enumerate(bays):
            door, window = a+.82, b-.87
            for side in (-1, 1):
                z0, z1 = sorted((side*zface, side*(zface-wall)))
                holes = [(window-.49, window+.49, .93, 1.99)]
                if side == -1:
                    holes.insert(0, (door-.42, door+.42, .12, 2.07))
                stonework('sill', a, b, 0, .12, z0, z1, cottage=i)
                cursor = a
                for l, r, foot, head in holes:
                    stonework('wall', cursor, l, .12, roof(zface)-.055, z0, z1, cottage=i)
                    if foot > .12:
                        stonework('wall', l, r, .12, foot, z0, z1, cottage=i)
                    self.member('lintel', l-.07, r+.07, head, head+.15, z0-.012, z1+.012)
                    stonework('wall', l, r, head+.15, roof(zface)-.055, z0, z1, cottage=i)
                    cursor = r
                stonework('wall', cursor, b, .12, roof(zface)-.055, z0, z1, cottage=i)
                z = side*(zface-.09)
                self.member('glass', window-.49, window+.49, .93, 1.99, z-.008, z+.008)
                for x in (window-.465, window, window+.465):
                    self.member('sash', x-.022, x+.022, .93, 1.99, z-.035, z+.035)
                for y in (.953, 1.46, 1.967):
                    self.member('sash', window-.49, window+.49, y-.022, y+.022, z-.035, z+.035)
                self.member('sill', window-.57, window+.57, .84, .93,
                            z0-.04, z1+.04)

        # Shared transverse walls terminate at the underside of the same roof.
        for x in [bays[0][0]+wall/2, *(b for _, b in bays[:-1]), bays[-1][1]-wall/2]:
            for side in (-1, 1):
                for a, b in courses(0., zface-wall, .46):
                    z0, z1 = sorted((a*side, b*side))
                    top = roof(b)-.25
                    stonework('wall', x-wall/2, x+wall/2, 0., top, z0, z1)
                    self.mesh('wall', hull([(u, y, z) for u in (x-wall/2, x+wall/2)
                                           for z in (z0, z1) for y in (top, roof(z)-.055)]))

        def sloped(role, x0, x1, z0, z1, bottom, top, kick=0., **extra):
            outer = max(abs(z0), abs(z1))
            self.mesh(role, hull([(x, roof(z)+y+(kick if abs(z) == outer else 0.), z) for x in (x0, x1)
                                  for z in (z0, z1) for y in (bottom, top)]), **extra)

        for side in (-1, 1):
            for a, b in courses(-self.w/2, self.w/2, .62):
                x = (a+b)/2
                sloped('rafter', x-.035, x+.035, *sorted((0., side*d)), -.14, -.035)
            for i, (a, b) in enumerate(courses(0., d, .27)):
                z0, z1 = sorted((side*max(0., a-.075), side*b))
                for l, r in courses(-self.w/2, self.w/2, .32, bool(i%2)):
                    sloped('slate', l+.002, r-.002, z0, z1, -.018, 0., kick=.026, course=i,
                           slope=side)
            for a, b in courses(-self.w/2, self.w/2, .43):
                sloped('ridge', a, b, *sorted((0., side*.19)), .003, .044)

        shared = self.line('chimneys') == STACKS[0]
        centers = [(b, 0.) if i+1 < len(bays) else ((a+b)/2, 0.)
                   for i, (a, b) in enumerate(bays) if i%2 == 0] if shared else [
                       ((a+b)/2, .64) for a, b in bays]
        for i, (x, z) in enumerate(centers):
            stonework('stack', x-.34, x+.34, roof(z+.24)-.08, self.h-.12,
                      z-.24, z+.24, chimney=i)
            self.member('stack', x-.40, x+.40, self.h-.12, self.h, z-.30, z+.30, chimney=i)
        return self.document(dict(cottages=len(bays), chimneys=self.line('chimneys')))


def build_document(request):
    return QuarryRow(request).compose()


def rule_checks(document, _form):
    row = QuarryRow(document.request)
    bays = row.layout()
    mouths = [(a+.41, a+1.23) for a, _ in bays]
    blocked = [p.id for p in document.placements if p.role in ('wall', 'lintel', 'sill')
               and p.position[2] < -row.d/2+.50
               and p.position[1]+p.dimensions[1]/2 > .121
               and p.position[1]-p.dimensions[1]/2 < 2.069
               and any(p.position[0]+p.dimensions[0]/2 > l and
                       p.position[0]-p.dimensions[0]/2 < r for l, r in mouths)]
    yield ('cottage_entrances', not blocked, 'Each cottage retains an open front entrance.',
           'A cottage entry is obstructed.', blocked)
