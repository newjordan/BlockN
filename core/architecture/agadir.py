"""Anti-Atlas agadir study: stacked storage cells off an open court."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('agadir', '1.0.0', 'Anti-Atlas Agadir Architect')
PRODUCT = STYLE = 'anti-atlas-agadir-granary'
SIZE = dict(width=(8., 12.), height=(5.8, 7.2), depth=(12., 20.))
PROFILES = ('two-storey', 'three-storey')
VARIANTS = ('ochre-sandstone-and-cedar', 'grey-limestone-and-dark-cedar')
KINDS = dict(paving='floor', enclosure='wall', partition='wall', frontage='wall',
             lintel='beam', step='stair', joist='beam', board='floor', cap='roof', coping='trim')
FORMS = {PRODUCT: form(PRODUCT, 'Fortified communal granary inspired by Morocco’s Anti-Atlas.',
                       (10., 6.4, 16.), VARIANTS, KINDS, size=SIZE, lines={'cells': PROFILES})}
BASE, WALL, GATE, DOOR = .20, .50, 1.6, .70


def substances_for(form):
    return {'sandstone', 'limestone', 'cedar'}


class Agadir(Composer):
    module = sys.modules[__name__]
    SIZE = (5.8, 20.)

    def substance(self, role, kind):
        if role in {'joist', 'board', 'lintel'}:
            return 'cedar'
        return 'sandstone' if self.variant == VARIANTS[0] else 'limestone'

    def compose(self):
        w, h, d = (number(getattr(self, name[0]), name, *bounds) for name, bounds in SIZE.items())
        grey = self.variant == VARIANTS[1]
        stone = (138, 134, 118, 255) if grey else (174, 128, 83, 255)
        wood = (66, 48, 39, 255) if grey else (112, 73, 46, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(dict.fromkeys(('joist', 'board', 'lintel'), wood))
        self.PALETTE.update(dict.fromkeys(('coping', 'step', 'cap'), (176, 170, 153, 255)
                                         if grey else (201, 158, 112, 255)))
        floors = PROFILES.index(verse(self.request)['cells']) + 2
        level = (h - BASE - .47) / floors
        bank = 2.15 + (w-8.)*.23
        court = w/2-bank
        front, rear = -d/2+WALL, d/2-WALL
        bays = ceil((rear-front)/(2.60*self.vary('bay-pitch', .05)))
        pitch = (rear-front)/bays

        def box(role, x0, x1, y0, y1, z0, z1, **tags):
            self.member(role, x0, x1, y0, y1, z0, z1, **tags)

        def stonework(role, x0, x1, y0, y1, z0, z1, axis='x', **tags):
            lo, hi = (x0, x1) if axis == 'x' else (z0, z1)
            for row, (a, b) in enumerate(_bond(y0, y1, ceil((y1-y0)/.27), False)):
                for c, e in _bond(lo, hi, ceil((hi-lo)/.78), row % 2):
                    # Subtle piece-to-piece tone, stable for a given seed.
                    original = self.PALETTE[role]
                    shade = self.vary(f'{role}:{self.counts[role]}', .09)
                    self.PALETTE[role] = (*[round(v*shade) for v in original[:3]], 255)
                    bounds = (c,e,a,b,z0,z1) if axis == 'x' else (x0,x1,a,b,c,e)
                    box(role, *bounds, construction='ashlar running bond', course=row, **tags)
                    self.PALETTE[role] = original

        for a, b in _bond(-d/2, d/2, ceil(d/.80), False):
            stonework('paving', -w/2, w/2, 0, BASE, a, b)
        for a, b in ((-w/2, -GATE/2), (GATE/2, w/2)):
            stonework('enclosure', a, b, BASE, 2.30, -d/2, front)
        for a, b in ((-w/2, -GATE/2-.19), (GATE/2+.19, w/2)):
            stonework('enclosure', a, b, 2.30, 2.49, -d/2, front)
        box('lintel', -GATE/2-.19, GATE/2+.19, 2.30, 2.49, -d/2, front)
        # The spanning lintel bears on the jambs; keep its end volumes free of stone.
        stonework('enclosure', -w/2, w/2, 2.49, h-.17, -d/2, front)
        stonework('enclosure', -w/2, w/2, BASE, h-.17, rear, d/2)
        for a, b in ((-d/2, front), (rear, d/2)):
            stonework('coping', -w/2, w/2, h-.17, h, a, b)

        for side in (-1, 1):
            def bank_box(role, x0, x1, y0, y1, z0, z1, masonry=False, **tags):
                a, b = sorted((side*x0, side*x1))
                emit = stonework if masonry else box
                emit(role, a,b,y0,y1,z0,z1, **tags)

            bank_box('enclosure', w/2-WALL, w/2, BASE, h-.17, front, rear, True, axis='z')
            bank_box('coping', w/2-WALL, w/2, h-.17, h, front, rear, True, axis='z')
            bank_box('coping', court, court+WALL, h-.17, h, front, rear, True, axis='z')
            bank_box('frontage', court, court+WALL, h-.47, h-.17, front, rear, True, axis='z')
            for bay in range(bays):
                a, b = front+bay*pitch, front+(bay+1)*pitch
                clear_end = b if bay == bays-1 else b-.30
                mid = (a+clear_end)/2+.16
                left, right = mid-DOOR/2, mid+DOOR/2
                for storey in range(floors):
                    bottom = BASE+storey*level
                    top = bottom+level
                    head = bottom+min(1.56, level-.44)
                    tags = dict(bank=side, bay=bay, storey=storey)
                    for lo, hi in ((a,left), (right,b)):
                        bank_box('frontage', court,court+WALL,bottom,head,lo,hi,True,axis='z',**tags)
                    for lo, hi in ((a,left-.12), (right+.12,b)):
                        bank_box('frontage', court,court+WALL,head,head+.13,lo,hi,True,axis='z',**tags)
                    bank_box('lintel', court,court+WALL,head,head+.13,left-.12,right+.12,**tags)
                    bank_box('frontage', court,court+WALL,head+.13,top-.23,a,b,True,axis='z',**tags)
                    if bay != bays-1:
                        bank_box('partition', court+WALL,w/2-WALL,bottom,top-.23,clear_end,b,True,**tags)
                    for lo, _ in _bond(a,b,ceil(pitch/.49),False):
                        bank_box('joist', court,w/2-WALL+.12,top-.23,top-.09,lo,lo+.14,**tags)
                    bank_box('joist', court,w/2-WALL+.12,top-.23,top-.09,b-.14,b,**tags)
                    for lo, hi in _bond(court,w/2-WALL,ceil((bank-WALL)/.23),False):
                        bank_box('board',lo,hi,top-.09,top,a,b,**tags)
                    if storey < floors-1:
                        # Corbelled footholds rise up the solid jamb, then turn toward the sill.
                        steps = ceil(level/.35)
                        for i in range(1,steps+1):
                            z = left-.39 + (.27 if i == steps else .09*(i%2))
                            y = bottom+level*i/steps
                            bank_box('step',court-.29,court+.17,y-.12,y,z-.12,z+.12,**tags)
                for lo, hi in _bond(a,b,ceil(pitch/.65),False):
                    bank_box('cap',court+WALL,w/2-WALL,h-.47,h-.32,lo,hi,True,bay=bay,bank=side)
        return self.document(dict(storeys=floors, bays_per_bank=bays, cell_count=2*bays*floors,
                                  clear_court=2*(court-.29), storey_height=level))


def build_document(request):
    return Agadir(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    def geometry(p):
        return p.role, p.position, p.dimensions, p.block_type, p.substance

    expected = {p.id: geometry(p) for p in build_document(document.request).placements}
    actual = {p.id: geometry(p) for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('agadir_cell_assembly', not bad and len(actual) == len(document.placements),
           'Stacked cells, stone access and open court match the granary plan.',
           'A granary member is missing, duplicated or displaced.', bad)
