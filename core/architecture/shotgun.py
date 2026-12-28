"""New Orleans single shotgun: a raised porch and a hall-less chain of rooms."""
import math
import sys
from collections import Counter

from .historic import Composer, number, oriented_profile
from .masonry import _clip_horizontal_band
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('shotgun', '1.0.0', 'New Orleans Shotgun Architect')
PRODUCT = STYLE = 'new-orleans-shotgun'
SIZE = {'width': (3.8, 5.8), 'height': (4.8, 6.4), 'depth': (11., 32.)}
VARIANTS = ('cypress-and-cream', 'blue-and-white')
KINDS = {'pier': 'foundation', 'deck': 'floor', 'tread': 'floor', 'weatherboard': 'wall',
         'gable': 'wall', 'partition': 'wall', 'post': 'beam', 'sash': 'window',
         'casing': 'beam', 'shutter': 'beam', 'rafter': 'beam', 'joist': 'beam', 'plate': 'beam', 'roof': 'roof'}
DEFAULT_SUBSTANCE = 'painted-timber'
SUBSTANCES = {'pier': 'fired-clay-brick', 'deck': 'softwood', 'sash': 'window-glass', 'roof': 'slate'}
MAX_ROOM = 4.6
OVERHANG = .22
STAIR_RUN = .84
FORMS = {PRODUCT: form(PRODUCT, 'Raised timber street house with single-file rooms and no hall.',
                       (4.8, 5.5, 18), VARIANTS, KINDS, lines={}, size=SIZE, max_room_run=MAX_ROOM)}


def spans(start, end, limit):
    count = math.ceil((end-start)/limit)
    return [(start+(end-start)*i/count, start+(end-start)*(i+1)/count) for i in range(count)]


def room_grid(front, rear):
    count = math.ceil((rear-front)/MAX_ROOM)
    return [front+(rear-front)*i/count for i in range(count+1)]


class Shotgun(Composer):
    module = sys.modules[__name__]
    SIZE = (3.8, 32.)
    PALETTE = {'pier': (138, 75, 58, 255), 'deck': (130, 106, 83, 255),
               'tread': (125, 102, 80, 255), 'sash': (78, 113, 123, 255),
               'roof': (61, 68, 74, 255), 'partition': (219, 202, 171, 255),
               'rafter': (133, 106, 78, 255)}

    def wall(self, axis, station, start, end, bottom, top, openings):
        def put(role, a, b, lo, hi, depth):
            box = (a, b, lo, hi, station-depth/2, station+depth/2)
            self.member(role, *(box if axis == 'x' else (*box[4:], lo, hi, a, b)))

        cuts = sorted({bottom, top, *(bottom+i*.18 for i in range(1, math.ceil((top-bottom)/.18))),
                       *(y for _, _, lo, hi, _ in openings for y in (lo, hi))})
        for lo, hi in zip(cuts, cuts[1:]):
            cursor = start
            for a, b, _, _, _ in sorted(o for o in openings if o[2] <= (lo+hi)/2 < o[3]):
                for left, right in spans(cursor, a, 4.8):
                    put('weatherboard', left, right, lo, hi, .16)
                cursor = b
            for left, right in spans(cursor, end, 4.8):
                put('weatherboard', left, right, lo, hi, .16)
        for a, b, lo, hi, window in openings:
            put('casing', a-.055, a, lo, hi, .20)
            put('casing', b, b+.055, lo, hi, .20)
            put('casing', a-.055, b+.055, hi, hi+.065, .20)
            if window:
                put('sash', a, b, lo, hi, .055)
                put('casing', a-.05, b+.05, lo-.06, lo, .22)

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        x, edge = w/2-OVERHANG, -d/2
        front = edge+STAIR_RUN+1.65*self.vary('porch', .13)
        rear = d/2-OVERHANG
        stations = room_grid(front, rear)
        deck = .64*self.vary('deck', .13)
        eave = max(h-w/2*.60*self.vary('roof-pitch', .17), deck+2.34)
        wall_top = eave+(w/2-x)*(h-eave)/(w/2)-.10
        door = .46*x
        half, head = .46, deck+2.16
        self.PALETTE = {**self.PALETTE, 'weatherboard': (194, 161, 106, 255),
                        'gable': (194, 161, 106, 255), 'post': (243, 230, 202, 255),
                        'casing': (243, 230, 202, 255), 'shutter': (60, 98, 75, 255)}
        if self.variant == VARIANTS[1]:
            self.PALETTE.update(weatherboard=(105, 163, 176, 255), gable=(105, 163, 176, 255),
                                post=(245, 242, 225, 255), casing=(245, 242, 225, 255),
                                shutter=(44, 71, 91, 255))

        porch = edge+STAIR_RUN
        for z in [porch+.13, *stations[:-1], rear-.13]:
            for cx in (-x+.17, x-.17):
                self.member('pier', cx-.15, cx+.15, 0, deck-.43, z-.13, z+.13)
        for _, z in spans(porch, rear, .65):
            self.member('joist', -x, x, deck-.31, deck-.16, z-.075, z)
        for side in (-1, 1):
            cx = side*(x-.17)
            for a, b in zip([porch, *stations[:-1]], stations):
                self.member('joist', cx-.09, cx+.09, deck-.43, deck-.31, a, b)
        for a, b in zip([porch, *stations[:-1]], stations):
            for left, right in spans(-x, x, .32):
                self.member('deck', left, right, deck-.16, deck, a, b)
        for i in range(4):
            self.member('tread', door-.58, door+.58, 0, deck*(i+1)/4,
                        edge+STAIR_RUN*i/4, edge+STAIR_RUN*(i+1)/4)
        for cx in (-x+.17, x-.17):
            self.member('post', cx-.075, cx+.075, deck, wall_top+.06, porch+.055, porch+.205)

        opening = (door-half, door+half, deck, head, False)
        light = (-door-.35, -door+.35, deck+.85, deck+2.08, True)
        self.wall('x', front, -x, x, deck, wall_top, [opening, light])
        self.wall('x', rear, -x, x, deck, wall_top, [opening])
        for a, b in ((light[0]-.29, light[0]-.06), (light[1]+.06, light[1]+.29)):
            self.member('shutter', a, b, light[2], light[3], front-.12, front-.08)
        for z in stations[1:-1]:
            for a, b, lo in ((-x, door-half, deck), (door+half, x, deck), (door-half, door+half, head)):
                for left, right in spans(a, b, 1.35):
                    self.member('partition', left, right, lo, wall_top, z-.055, z+.055)
        side_lights = [((a+b)/2-.39, (a+b)/2+.39, deck+.85, deck+2.08, True)
                       for a, b in zip(stations, stations[1:])]
        for side in (-1, 1):
            self.wall('z', side*(x-.08), front+.08, rear-.08, deck, wall_top, side_lights)

        def top(cx):
            return h-abs(cx)*(h-eave)/(w/2)

        gable = [(-x, wall_top), (x, wall_top), (0, h-.10)]
        for lo, hi in spans(wall_top, h-.10, .18):
            board = _clip_horizontal_band(gable, lo, hi)
            for z in (porch+.13, rear):
                self.mesh('gable', oriented_profile(board, .16, 'x', 0, z))
        for side in (-1, 1):
            cx = side*(x-.17)
            for a, b in spans(porch+.055, rear+.08, 6.):
                self.member('plate', cx-.075, cx+.075, wall_top-.07, wall_top+.06, a, b)
        for z in [porch+.13, *(b for _, b in spans(porch+.13, rear, .85))]:
            for a, b in ((-x, 0), (0, x)):
                shape = [(a, top(a)-.22), (b, top(b)-.22), (b, top(b)-.10), (a, top(a)-.10)]
                self.mesh('rafter', oriented_profile(shape, .10, 'x', 0, z))
        runs = math.ceil(d/1.25)
        for a, b in ((-w/2, 0), (0, w/2)):
            shape = [(a, top(a)-.10), (b, top(b)-.10), (b, top(b)), (a, top(a))]
            for i in range(runs):
                self.mesh('roof', oriented_profile(shape, d/runs, 'x', 0, edge+d*(i+.5)/runs))
        return self.document({'rooms': len(stations)-1, 'room_run': stations[1]-front, 'porch_depth': front-porch})


def build_document(request):
    return Shotgun(request).compose()


def random_controls(product, rng):
    return {key: rng.randint(math.ceil(bounds[0]), math.floor(bounds[1])) for key, bounds in SIZE.items()}


def rule_checks(document, form):
    parts = document.placements
    boards = [p for p in parts if p.role == 'deck']
    decks = sorted({p.position[2]: p for p in boards}.values(), key=lambda p: p.position[2])
    x = max((p.position[0]+p.dimensions[0]/2 for p in boards), default=0.)
    door = .46*x
    partition_members = math.ceil((x+door-.46)/1.35)+math.ceil((x-door-.46)/1.35)+1
    expected = Counter({round(p.position[2]+p.dimensions[2]/2, 6): partition_members for p in decks[1:-1]})
    partitions = [p for p in parts if p.role == 'partition']
    observed = Counter(round(p.position[2], 6) for p in partitions)
    side_windows = Counter((round(p.position[2], 6), math.copysign(1, p.position[0]))
                           for p in parts if p.role == 'sash' and p.dimensions[2] > p.dimensions[0])
    windows = Counter((round(p.position[2], 6), side) for p in decks[1:] for side in (-1, 1))
    runs = bool(decks) and len(decks) >= 3 and all(p.dimensions[2] <= MAX_ROOM+1e-7 for p in decks[1:])
    yield ('room_chain', runs and expected == observed and windows == side_windows,
           'Single-file rooms follow a repeated daylit bay grid.', 'Room divisions or side lights are missing.', [])
    blocked = []
    if decks:
        ref = decks[0]
        y = ref.position[1]+ref.dimensions[1]/2
        for p in parts:
            if p.role not in {'partition', 'weatherboard', 'casing'}:
                continue
            px, py, _ = p.position
            dx, dy, _ = p.dimensions
            if abs(px-door) < dx/2+.40 and py+dy/2 > y+1e-6 and py-dy/2 < y+2.10:
                blocked.append(p.id)
    yield ('aligned_passage', bool(decks) and not blocked, 'Doors align without a separate hall.',
           'A member blocks the aligned doorway strip.', blocked)
