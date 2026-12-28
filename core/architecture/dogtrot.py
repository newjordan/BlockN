"""Southern Appalachian double-pen cabin with an open, roofed dogtrot."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .smokesauna import lap_profile
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('dogtrot', '1.0.0', 'Appalachian Dogtrot Cabin Architect')
PRODUCT = STYLE = 'appalachian-dogtrot-cabin'
SIZE = dict(width=(8., 14.), height=(4.2, 6.), depth=(4., 6.5))
PROFILES = ('narrow-passage', 'wide-passage')
VARIANTS = ('weathered-oak', 'warm-chestnut')
KINDS = dict(pier='foundation', step='foundation', sill='beam', joist='beam', floor='floor', log='wall',
             jamb='column', glass='window', gable='wall', plate='beam', tie='beam',
             rafter='beam', shake='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(pier='sandstone', step='sandstone', shake='softwood', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Two notched log rooms under one gable, with a clear breezeway.',
                       (11., 5.1, 5.5), VARIANTS, KINDS, size=SIZE, lines={'passage': PROFILES})}
FLOOR = .54
LOG = .20
TAIL = .19


class Dogtrot(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 14.)
    TIMBER_KINDS = frozenset({'beam', 'wall', 'floor', 'column', 'roof'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        passage = (1.60, 2.30)[verse(self.request)['passage'] == PROFILES[1]]
        inner = passage / 2 + TAIL
        outer = self.w / 2 - .44
        end = self.d / 2 - .42
        pitch = min(.63 * self.vary('roof-pitch', .12), (self.h - 3.12) / end)
        plate = self.h - pitch * end - .24
        return inner, outer, end, pitch, plate

    def compose(self):
        inner, outer, end, pitch, plate = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (124, 82, 52, 255) if warm else (119, 108, 94, 255))
        self.PALETTE.update(pier=(131, 124, 111, 255), step=(131, 124, 111, 255), jamb=(95, 64, 45, 255),
                            shake=(80, 67, 55, 255), glass=(69, 103, 114, 255), gable=(101, 81, 65, 255))
        pens = ((-outer, -inner), (inner, outer))
        spans = (*pens, (-inner, inner))
        # Stacks of dry-laid stones under the three transverse sill lines.
        for z in (-end, 0., end):
            for x in (-outer, -inner, inner, outer):
                for i in range(3):
                    inset = i * .025
                    self.member('pier', x-.23+inset, x+.23-inset, i*.085, (i+1)*.085,
                                z-.23+inset, z+.23-inset)
            for a, b in spans:
                self.member('sill', a, b, .255, .37, z-.095, z+.095)
        for a, b in spans:
            bays = ceil((b-a)/(.56*self.vary('joist-spacing', .10)))
            runs = [a+(b-a)*i/bays for i in range(bays+1)]
            for x in runs[:-1]:
                self.member('joist', x-.04, x+.04, .37, .49, -end-.08, end+.08)
            # Board ends meet at joists; the passage deck runs through to both fronts.
            for i, (lo, hi) in enumerate(_bond(-end-.08, end+.08, ceil((2*end+.16)/.17), False)):
                # At most four joist bays to a board; stagger butt joints by course.
                cuts = [a, *runs[2 if i % 2 else 4:-1:4], b]
                for x, u in zip(cuts, cuts[1:]):
                    self.member('floor', x, u, .49, FLOOR, lo, hi-.002)
        self.member('joist', outer-.04, outer+.04, .37, .49, -end-.08, end+.08)

        # Two stone treads at each mouth meet the floor without closing the passage.
        clear = inner-TAIL
        for side in (-1, 1):
            for i in range(2):
                for a, b in ((-clear, 0.), (0., clear)):
                    self.member('step', a,b,i*.18,(i+1)*.18,
                                side*(end+.075),side*(self.d/2-i*.15))

        courses = ceil((plate-.16-FLOOR)/.22)
        dy = (plate-.16-FLOOR)/courses
        openings = ceil(1.86/dy)
        door = .45

        def log(axis, a, b, cross, y, corners, upper, **tags):
            laps = [(c-LOG/2, c+LOG/2) for c in corners if a < c < b]
            self.mesh('log', oriented_profile(lap_profile(a, b, y, dy, laps, upper),
                                               LOG, axis, 0, cross), **tags)

        for pen, (a, b) in enumerate(pens):
            centre = (a+b)/2
            left, right = centre-.39, centre+.39
            sill_row, head_row = ceil(.86/dy), ceil(1.77/dy)
            for i in range(courses):
                y = FLOOR+i*dy
                for z in (-end, end):
                    reaches = [(a-TAIL, b+TAIL)]
                    if z < 0 and sill_row <= i < head_row:
                        reaches = [(a-TAIL, left), (right, b+TAIL)]
                    for lo, hi in reaches:
                        log('x', lo, hi, z, y, (a,b), i%2 == 0, pen=pen, course=i)
                for x in (a, b):
                    reaches = [(-end-TAIL, end+TAIL)]
                    if abs(x) == inner and i < openings:
                        reaches = [(-end-TAIL, -door), (door, end+TAIL)]
                    for lo, hi in reaches:
                        log('z', lo, hi, x, y, (-end, end), i%2 != 0, pen=pen, course=i)
            sill, head = FLOOR+sill_row*dy, FLOOR+head_row*dy
            for x in (left+.03, centre, right-.03):
                self.member('jamb', x-.03,x+.03,sill,head,-end-.12,-end+.10)
            for y in (sill, (sill+head)/2, head-.055):
                self.member('jamb', left,right,y,y+.055,-end-.12,-end+.10)
            self.member('glass',left+.06,right-.06,sill+.055,head-.055,-end-.025,-end+.025)
            for z in (-door-.035, door+.035):
                x = -inner if pen == 0 else inner
                self.member('jamb', x-.115, x+.115, FLOOR, FLOOR+openings*dy, z-.035, z+.035)

        # The eave plates bridge the gap between pens, not the clear passage below.
        for z in (-end, end):
            for a, b in spans:
                self.member('plate', a, b, plate-.16, plate+.08, z-.12, z+.12)
        frames = ceil(self.w/.58)
        for i in range(1, frames):
            x = -self.w/2+self.w*i/frames
            self.member('tie', x-.05,x+.05,plate-.07,plate+.08,-end-.06,end+.06)
        for x in (-outer, outer):
            for a, b in _bond(-end, end, ceil(2*end/.15), False):
                # No board crosses the ridge: its upper edge follows one roof slope.
                for lo, hi in ((a, min(b, 0.)), (max(a, 0.), b)):
                    if hi-lo < 1e-6:
                        continue
                    points = [(lo, plate-.16), (hi, plate-.16),
                              (hi, self.h-pitch*abs(hi)-.12), (lo, self.h-pitch*abs(lo)-.12)]
                    self.mesh('gable', oriented_profile(points, .055, 'z', 0, x))
        for side in (-1, 1):
            x, z = self.w/2, side*self.d/2
            eave = self.h-pitch*abs(z)
            self.roof_plane('shake', [(-x,self.h,0), (x,self.h,0), (x,eave,z), (-x,eave,z)],
                            thickness=.045, course=.23, piece=.32, rafter='rafter',
                            spacing=.58, section=(.075,.18), side=side)
        return self.document(dict(passage_width=2*(inner-TAIL), log_courses=courses, roof_pitch=pitch))


def build_document(request):
    return Dogtrot(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = Dogtrot(document.request)
    inner, _, end, _, plate = model.layout()
    clear = inner-TAIL
    blocked = [p.id for p in document.placements if all(
        min(c+d/2, hi)-max(c-d/2, lo)>1e-6 for c,d,(lo,hi) in zip(
            p.position, p.dimensions, ((-clear,clear), (FLOOR,FLOOR+2.05), (-end-TAIL,end+TAIL))))]
    yield ('dogtrot_through_passage', not blocked, 'The breezeway stays open from front to back.',
           'A member blocks the breezeway.', blocked)
    plates = [p for p in document.placements if p.role == 'plate'
              and abs(p.position[0]) < 1e-6 and abs(p.dimensions[0]-2*inner) < 1e-6]
    connected = len(plates) == 2 and all(abs(p.position[2]-z)<1e-6 and abs(p.position[1]-(plate-.04))<1e-6
                                         for p,z in
                                         zip(sorted(plates, key=lambda p: p.position[2]), (-end,end)))
    yield ('dogtrot_spanning_plates', connected, 'Both eave plates bridge the two pens.',
           'A spanning eave plate is missing or displaced.', [p.id for p in plates])
