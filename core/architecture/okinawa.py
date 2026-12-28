"""Okinawan courtyard house with a freestanding hinpun entrance screen."""
from math import ceil
import sys

from trimesh.creation import box

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('okinawa', '1.0.0', 'Okinawan Hinpun Courtyard House Architect')
PRODUCT = STYLE = 'okinawan-hinpun-courtyard-house'
SIZE = dict(width=(8., 16.), height=(3.8, 6.), depth=(9., 15.))
GATES = ('east-gate', 'west-gate')
VARIANTS = ('red-tile-pale-stone', 'aged-tile-grey-stone')
KINDS = dict(boundary='wall', screen='wall', plinth='foundation', post='beam', lintel='beam',
             deck='floor', shutter='wall', infill='wall', plaster='wall', tile='roof', rafter='beam', ridge='roof')
DEFAULT_SUBSTANCE = 'coral-limestone'
SUBSTANCES = dict.fromkeys(('post', 'lintel', 'deck', 'shutter', 'rafter'), 'softwood')
SUBSTANCES.update(plaster='lime-plaster', tile='clay-roof-tile', ridge='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Red-tile hipped house behind a coral-stone courtyard and hinpun screen.',
                       (12., 4.6, 11.), VARIANTS, KINDS, size=SIZE, lines={'gate': GATES})}


class HinpunHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (3.8, 16.)
    TIMBER_KINDS = frozenset({'beam'})

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        direction = -1 if verse(self.request)['gate'] == GATES[1] else 1
        gate = direction*min(w*.195*self.vary('gate-offset', .08), w/2-2.45)
        rx, rz = w/2-.83, min(w/2-1.25, (d-4.6)/2)
        z = d/2-1.02-rz
        rise = min(h-2.8, rz*.66*self.vary('hip-pitch', .15))
        return w/2, d/2, gate, rx, rz, z, h-rise, h-.12

    def compose(self):
        x, z, gate, rx, rz, cz, eave, apex = self.layout()
        aged = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (185, 174, 150, 255) if aged else (218, 205, 176, 255))
        self.PALETTE.update(post=(77, 48, 31, 255), lintel=(77, 48, 31, 255),
                            rafter=(82, 53, 35, 255), shutter=(118, 77, 46, 255),
                            deck=(145, 101, 64, 255), plaster=(233, 222, 198, 255),
                            tile=(128, 81, 62, 255) if aged else (175, 83, 52, 255),
                            ridge=(224, 206, 179, 255))

        def stone(role, l, r, a, b, height, axis):
            self.ashlar(role, ((l+r)/2, height/2, (a+b)/2), (r-l, height, b-a), axis=axis)

        stone('boundary', -x, gate-.78, -z, -z+.42, 1.48, 'x')
        stone('boundary', gate+.78, x, -z, -z+.42, 1.48, 'x')
        stone('boundary', -x, x, z-.42, z, 1.48, 'x')
        for l, r in ((-x, -x+.42), (x-.42, x)):
            stone('boundary', l, r, -z+.42, z-.42, 1.48, 'z')
        stone('screen', gate-1.17, gate+1.17, -z+1.76, -z+2.18, 1.62, 'x')
        # The entry turns around the screen before crossing the unroofed yard.
        hx, front, back = rx-.48, cz-rz+.65, cz+rz-.44
        self.slab('plinth', -hx, hx, front-.30, back, 0, .29, module=.84)
        self.slab('deck', -hx, hx, front-.30, back, .29, .36, module=.82)
        bays = _bond(-hx, hx, ceil(2*hx/(1.81*self.vary('post-spacing', .10))), False)
        header = eave-.34
        for level in (front, back-.09):
            for station in [bays[0][0]+.09, *(b for _, b in bays[:-1]), bays[-1][1]-.09]:
                self.member('post', station-.09, station+.09, .36, header, level-.09, level+.09)
            for a, b in bays:
                self.member('lintel', a, b, header, eave+.02, level-.09, level+.09)
        def rendered_wall(l, r, a, b, axis, sign):
            y = (header+.36)/2
            self.ashlar('infill', ((l+r)/2, y, (a+b)/2), (r-l, header-.36, b-a), axis=axis)
            if axis == 'x':
                center, size = ((l+r)/2, y, b+.009), (r-l, header-.36, .018)
            else:
                center = (l-.009 if sign < 0 else r+.009, y, (a+b)/2)
                size = (.018, header-.36, b-a)
            self.mesh('plaster', box(size).apply_translation(center))

        rendered_wall(-hx, hx, back-.16, back, 'x', 1)
        rendered_wall(-hx, -hx+.14, front+.09, back-.16, 'z', -1)
        rendered_wall(hx-.14, hx, front+.09, back-.16, 'z', 1)
        entry = (len(bays)-1)//2
        for i, (a, b) in enumerate(bays):
            if i == entry:
                continue
            for l, r in _bond(a+.09, b-.09, ceil((b-a-.18)/.47), False):
                self.member('shutter', l, r-.008, .36, header, front-.052, front+.01)

        ridge = rx-rz
        front_eave, back_eave = cz-rz, cz+rz
        for face, corners in enumerate((
                ((-rx, eave, front_eave), (rx, eave, front_eave), (ridge, apex, cz), (-ridge, apex, cz)),
                ((rx, eave, back_eave), (-rx, eave, back_eave), (-ridge, apex, cz), (ridge, apex, cz)),
                ((-rx, eave, back_eave), (-rx, eave, front_eave), (-ridge, apex, cz)),
                ((rx, eave, front_eave), (rx, eave, back_eave), (ridge, apex, cz)))):
            start = len(self.placements)
            self.roof_plane('tile', corners, thickness=.065, course=.34, piece=.52,
                            rafter='rafter', spacing=.72, face=face)
            for j, p in enumerate(self.placements[start:]):
                if p.role == 'tile':
                    shade = (0, 6, -7, 3, -3)[(j+face)%5]
                    p.material = tuple(c+shade for c in self.PALETTE['tile'][:3])+(255,)
        for a, b in _bond(-ridge, ridge, ceil(2*ridge/.44), False):
            self.member('ridge', a, b, apex-.07, self.h, cz-.11, cz+.11)
        return self.document({'gate_center': gate, 'front_entry': entry, 'post_bays': len(bays),
                              'tile_counts': [sum(p.role == 'tile' and p.parameters['face'] == i
                                                  for p in self.placements) for i in range(4)]})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return HinpunHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, z, gate, *_ = HinpunHouse(document.request).layout()
    screen = [p for p in document.placements if p.role == 'screen']
    # At eye level, the union of screen stones must interrupt the whole gate sightline.
    spans = sorted((p.position[0]-p.dimensions[0]/2, p.position[0]+p.dimensions[0]/2)
                   for p in screen if abs(p.position[1]-1.30) <= p.dimensions[1]/2+1e-6
                   and abs(p.position[2]+z-1.97) <= p.dimensions[2]/2+1e-6)
    edge = gate-.78
    for l, r in spans:
        if l <= edge+1e-6:
            edge = max(edge, r)
    yield ('screened_gate', edge >= gate+.78-1e-6, 'The hinpun interrupts the gate sightline.',
           'The freestanding screen no longer covers the gate sightline.', [p.id for p in screen])

    # Both flanks must retain an uninterrupted .8 m lane between screen and side wall.
    passages = (((gate-.40, gate+.40), (-z-.1, -z+1.3)),
                ((gate-1.98, gate+1.98), (-z+.86, -z+1.66)),
                ((gate-1.98, gate-1.18), (-z+1.66, -z+2.27)),
                ((gate+1.18, gate+1.98), (-z+1.66, -z+2.27)))
    blocked = [p.id for p in document.placements if any(
        all(min(c+s/2, hi)-max(c-s/2, lo)>1e-6
            for c, s, (lo, hi) in zip(p.position, p.dimensions, (lane, (.02, 2.), run)))
        for lane, run in passages)]
    yield ('clear_turns', not blocked, 'Both routes around the screen stay open.',
           'A member blocks a route around the screen.', blocked)
    tiles = [p for p in document.placements if p.role == 'tile']
    counts = [sum(p.parameters.get('face') == i for p in tiles) for i in range(4)]
    yield ('tiled_hips', sum(counts) == len(tiles) and counts == document.metadata['okinawa_rules']['tile_counts'],
           'All four hips retain their tile members.', 'A hip has missing or excess tiles.', [p.id for p in tiles])
