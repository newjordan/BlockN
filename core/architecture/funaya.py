"""Ine-inspired waterfront boat sheds with living rooms above the slips."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('funaya', '1.0.0', 'Ine Funaya Boathouse Architect')
PRODUCT = STYLE = 'ine-funaya-boathouse'
SIZE = dict(width=(4.4, 15.), height=(5.7, 7.6), depth=(6., 10.))
VARIANTS = ('cedar-and-charcoal-tile', 'silver-cedar-and-brown-tile')
SCREENS = ('timber-lattice', 'glazed-sashes')
SLIP_WIDTH = 2.65
DECK = 2.36
KINDS = dict(footing='wall', post='post', sill='beam', joist='beam', decking='floor',
             board='wall', lintel='beam', screen='beam', pane='window', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(footing='granite', tile='clay-roof-tile', pane='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Open waterfront slips beneath cedar rooms and a tiled roof.',
                      (9.4, 6.4, 7.6), VARIANTS, KINDS.keys()-{'pane'}, size=SIZE, lines={'screen': SCREENS})}


class Funaya(Composer):
    module = sys.modules[__name__]
    SIZE = (4.4, 15.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        count = 1 if self.w < 8.6 else 2 if self.w < 12.6 else 3
        pitch = (self.w-.56)/count
        edges = tuple(-self.w/2+.28+i*pitch for i in range(count+1))
        front, back = -self.d/2+.33, self.d/2-.33
        stations = ceil((back-front)/(1.85*self.vary('frame-spacing', .09)))
        rise = min(self.h-4.52, self.d*.215*self.vary('roof-pitch', .12))
        return edges, front, back, stations, rise

    def compose(self):
        edges, front, back, stations, rise = self.layout()
        left, right = edges[0], edges[-1]
        eave = self.h-rise
        xf, zf = self.w/2, self.d/2
        glazed = verse(self.request)['screen'] == SCREENS[1]
        silver = self.variant == VARIANTS[1]
        wood = (132, 129, 117) if silver else (101, 69, 48)
        self.PALETTE = dict.fromkeys(KINDS, wood+(255,))
        self.PALETTE.update(footing=(112, 114, 109, 255),
                            tile=(91, 73, 64, 255) if silver else (54, 64, 69, 255),
                            screen=(158, 128, 94, 255), pane=(97, 140, 151, 205))
        m = self.member

        def roof_y(z):
            return self.h-rise*abs(z)/zf

        def boards(a, b, low, top, z, face):
            for x0, x1 in _bond(a, b, ceil((b-a)/.24), False):
                tone = self.pick(f'{face}:{x0:.3f}', (-9, -4, 0, 4, 9))
                self.PALETTE['board'] = tuple(c+tone for c in wood)+(255,)
                m('board', x0, x1-.006, low, top, z-.047, z+.047)

        for x in edges:
            for i in range(stations+1):
                z = front+(back-front)*i/stations
                m('footing', x-.19, x+.19, 0, .32, z-.18, z+.18)
                m('post', x-.10, x+.10, .32, roof_y(z)-.12, z-.10, z+.10)
            m('sill', x-.11, x+.11, DECK-.31, DECK-.055, front-.10, back+.10)

        for a, b in zip(edges, edges[1:]):
            center = (a+b)/2
            for z0, z1 in _bond(front-.05, back+.05, ceil((back-front)/.44), False):
                z = (z0+z1)/2
                m('joist', a, b, DECK-.23, DECK-.055, z-.046, z+.046)
                m('decking', a, b, DECK-.055, DECK, z0, z1)
            lo, hi = center-SLIP_WIDTH/2, center+SLIP_WIDTH/2
            # Front return boards flank, but never narrow, the boat mouth.
            for x0, x1 in ((a, lo), (hi, b)):
                boards(x0, x1, .32, DECK, front, 'return')
            m('lintel', a, b, DECK-.26, DECK, front-.11, front+.11)
            boards(a, b, .32, roof_y(back)-.10, back, 'land')
            top = roof_y(front)-.10
            sill, head = DECK+.64, DECK+1.78
            wl, wr = center-.94, center+.94
            boards(a, b, DECK, sill, front, 'apron')
            boards(a, b, head, top, front, 'frieze')
            boards(a, wl, sill, head, front, 'left')
            boards(wr, b, sill, head, front, 'right')
            for y in (sill, head):
                m('screen', wl-.03, wr+.03, y-.035, y+.035, front-.075, front+.027)
            bars = 4 if glazed else 11
            for i in range(bars+1):
                x = wl+(wr-wl)*i/bars
                m('screen', x-.019, x+.019, sill, head, front-.074, front+.012)
            if glazed:
                for i in range(bars):
                    x0, x1 = wl+(wr-wl)*i/bars, wl+(wr-wl)*(i+1)/bars
                    self.add('pane', ((x0+x1)/2, (sill+head)/2, front-.013),
                             (x1-x0, head-sill, .016))
                m('screen', wl, wr, (sill+head)/2-.023, (sill+head)/2+.023, front-.074, front+.012)

        for x in (left, right):
            for a, b in _bond(front, back, ceil((back-front)/.22), False):
                b -= .005
                cuts = [a, 0., b] if a < 0 < b else [a, b]
                # Separate lower wall boards from the gable infill.
                m('board', x-.047, x+.047, .32, eave, a, b)
                self.mesh('board', oriented_profile([(a, eave), (b, eave),
                          *((z, roof_y(z)-.06) for z in reversed(cuts))], .094, 'z', 0., x))
        for sign in (-1, 1):
            self.roof_plane('tile', [(-xf, eave, sign*zf), (xf, eave, sign*zf),
                            (xf, self.h, 0), (-xf, self.h, 0)], thickness=.057,
                            course=.27, piece=.42, rafter='rafter', spacing=.57,
                            section=(.105, .16))
        return self.document(dict(slips=len(edges)-1, slip_width=SLIP_WIDTH,
                                  screen=verse(self.request)['screen'], roof_rise=rise))

def build_document(request):
    return Funaya(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    edges, front, back, stations, _ = Funaya(document.request).layout()
    posts = [p for p in document.placements if p.role == 'post']
    observed = sorted((round(p.position[0], 6), round(p.position[2], 6)) for p in posts)
    expected = sorted((round(x, 6), round(front+(back-front)*i/stations, 6))
                      for x in edges for i in range(stations+1))
    yield ('slip_frame_grid', observed == expected, 'Each slip has its full frame grid.',
           'The slip frame grid is incomplete.', [p.id for p in posts])
    blocked = []
    for p in document.placements:
        x, y, z = p.position
        dx, dy, dz = (v/2 for v in p.dimensions)
        if y-dy >= DECK-.31-1e-8 or z-dz >= back-.047-1e-8:
            continue
        if any(abs(x-(a+b)/2) < SLIP_WIDTH/2+dx-1e-8 for a, b in zip(edges, edges[1:])):
            blocked.append(p.id)
    yield ('open_boat_slips', not blocked, 'Every slip has a clear water approach below its lintel.',
           'A member obstructs the boat approach.', blocked)
