"""Valais grain barn on mushroom stones, with a sheltered drying gallery."""
from collections import Counter
from math import ceil
import sys

import trimesh

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('raccard', '1.0.0', 'Valais Raccard Granary Architect')
PRODUCT = STYLE = 'valais-raccard-granary'
SIZE = dict(width=(4.8, 8.), height=(4.6, 7.2), depth=(5., 10.))
VARIANTS = ('dark-larch-and-stone', 'silver-larch-and-shingle')
GALLERIES = ('left-gallery', 'right-gallery')
KINDS = dict(plinth='wall', pedestal='post', capstone='wall', sill='beam', joist='beam',
             decking='floor', log='wall', door='door', strap='beam', jamb='beam', gable='wall',
             rail='beam', baluster='beam', rafter='beam', covering='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='granite', capstone='slate', strap='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Raised Alpine log granary with rodent-disc supports and drying gallery.',
                       (6., 5.7, 7.), VARIANTS, KINDS, size=SIZE, lines={'gallery': GALLERIES})}
DOOR_WIDTH, DOOR_HEIGHT = .86, 1.56
CAP_RADIUS, POST_HALF = .34, .125
CAP_TOP, FLOOR = .98, 1.36


class Raccard(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 10.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        side = -1 if verse(self.request)['gallery'] == GALLERIES[0] else 1
        half = w/2
        # Gallery lies inside the eave and steals width from the log chamber.
        left, right = -half+.38, half-.38
        if side < 0:
            left += .94
        else:
            right -= .94
        z = d/2-.39
        bays = ceil((2*z-.54)/(2.05*self.vary('support-spacing', .12)))
        rise = min(h-3.45, half*.49*self.vary('roof-pitch', .14))
        return side, left, right, z, bays, rise

    def substance(self, role, kind):
        if role == 'covering' and self.variant == VARIANTS[0]:
            return 'slate'
        return super().substance(role, kind)

    def compose(self):
        side, left, right, z, bays, rise = self.layout()
        half, depth, h = self.w/2, self.d/2, self.h
        silver = self.variant == VARIANTS[1]
        wood = (144, 130, 108) if silver else (106, 68, 39)
        self.PALETTE = dict.fromkeys(KINDS, wood+(255,))
        self.PALETTE.update(plinth=(135, 133, 124, 255), capstone=(104, 109, 107, 255),
                            door=(86, 58, 38, 255), strap=(53, 54, 49, 255), covering=(116, 103, 82, 255)
                            if silver else (75, 81, 85, 255))
        xs = (left+.25, right-.25)
        for i in range(bays+1):
            t = -z+.27+(2*z-.54)*i/bays
            for j, x in enumerate(xs):
                tags = dict(station=i, line=j)
                self.member('plinth', x-.25,x+.25,0,.27,t-.24,t+.24, **tags)
                self.member('pedestal', x-POST_HALF,x+POST_HALF,.27,CAP_TOP-.10,
                            t-POST_HALF,t+POST_HALF, **tags)
                self.mesh('capstone', trimesh.creation.cylinder(radius=CAP_RADIUS, sections=14,
                          segment=((x,CAP_TOP-.10,t),(x,CAP_TOP,t))), **tags)
        for x in xs:
            self.member('sill', x-.11,x+.11,CAP_TOP,1.14,-z,z)
        deck_l, deck_r = (left-.94,right) if side < 0 else (left,right+.94)
        next_x = deck_l+.06 if side < 0 else deck_r-.06
        joists = ceil(2*z/.57)
        for i in range(joists+1):
            t = -z+.055+(2*z-.11)*i/joists
            self.member('joist', deck_l,deck_r,1.14,FLOOR-.045,t-.055,t+.055)
        for a,b in _bond(deck_l,deck_r,ceil((deck_r-deck_l)/.23),False):
            self.member('decking', a,b-.003,FLOOR-.045,FLOOR,-z,z)
        # The raised loading door faces the drying walk, not the undercroft.
        edge = left if side < 0 else right
        def roof(x):
            return h-rise*abs(x)/half
        eave = min(roof(left), roof(right))-.11
        head = FLOOR+DOOR_HEIGHT
        row = 0
        for bottom, top in ((FLOOR,head),(head,eave)):
            for lo,hi in _bond(bottom,top,ceil((top-bottom)/.195),False):
                self.PALETTE['log'] = tuple(c+self.pick(f'log-{row}', (0,-8,10,4,-4)) for c in wood)+(255,)
                for x in (left,right):
                    spans = ((-z,-DOOR_WIDTH/2-.045),(DOOR_WIDTH/2+.045,z)) if x == edge and lo < head else ((-z,z),)
                    for a,b in spans:
                        self.member('log', x-.065,x+.065,lo,hi,a,b,course=row,wall_x=x)
                for t in (-z,z):
                    self.member('log', left-.10,right+.10,lo,hi,t-.065,t+.065,course=row)
                row += 1
        for sign in (-1,1):
            t = sign*(DOOR_WIDTH/2+.0225)
            self.member('jamb',edge-.082,edge+.082,FLOOR,head,t-.0225,t+.0225)
        for a,b in _bond(-DOOR_WIDTH/2,DOOR_WIDTH/2,5,False):
            self.member('door',edge-.043,edge+.043,FLOOR+.008,head-.012,a+.003,b-.003)
        for y in (FLOOR+.28, head-.28):
            a,b = sorted((edge+side*.041,edge+side*.057))
            self.member('strap',a,b,y-.026,y+.026,-DOOR_WIDTH/2-.031,DOOR_WIDTH/2-.04)
        for x in (left,right):
            self.member('gable',x-.065,x+.065,eave,roof(abs(x)+.065)-.065,-z,z)
        for t in (-z,z):
            for a,b in _bond(left,right,ceil((right-left)/.22),False):
                cuts = [a,0,b] if a < 0 < b else [a,b]
                self.mesh('gable', oriented_profile([(a,eave),(b,eave),
                          *((x,roof(x)-.065) for x in reversed(cuts))],.13,'x',0,t))
        ticks = ceil(2*z/.32)
        for i in range(ticks+1):
            t = -z+.045+(2*z-.09)*i/ticks
            self.member('baluster', next_x-.035,next_x+.035,FLOOR,FLOOR+.90,t-.035,t+.035)
        self.member('rail',next_x-.05,next_x+.05,FLOOR+.87,FLOOR+.95,-z,z)
        # End openings are intentional: a removable ladder can reach either landing.
        for s in (-1,1):
            self.roof_plane('covering', [(s*half,h-rise,-depth),(s*half,h-rise,depth),
                            (0,h,depth),(0,h,-depth)], thickness=.045 if silver else .065,
                            course=.30, piece=.45 if silver else .62, rafter='rafter',
                            spacing=.66, section=(.10,.15), slope=s)
        return self.document(dict(gallery=verse(self.request)['gallery'], support_bays=bays,
                                  door_clear_width=DOOR_WIDTH, roof_rise=rise))


def build_document(request):
    return Raccard(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    barn = Raccard(document.request)
    side, left, right, _, bays, _ = barn.layout()
    expected = Counter((role,i,j) for i in range(bays+1) for j in range(2)
                       for role in ('plinth','pedestal','capstone'))
    supports = [p for p in document.placements if p.role in ('plinth','pedestal','capstone')]
    got = Counter((p.role,p.parameters.get('station'),p.parameters.get('line')) for p in supports)
    yield ('paired_mushroom_supports', got == expected,
           'Every support has a footing, stem and overhanging disc.', 'Incomplete support grid.', [])
    edge = left if side < 0 else right
    blocked = [p.id for p in document.placements if p.role == 'log'
               and p.parameters.get('wall_x') == edge
               and p.position[1]-p.dimensions[1]/2 < FLOOR+DOOR_HEIGHT-1e-8
               and abs(p.position[2])-p.dimensions[2]/2 < DOOR_WIDTH/2-1e-8]
    yield ('gallery_loading_opening', not blocked, 'The log courses leave a fixed-size loading opening.',
           'Log obstructs the gallery loading opening.', blocked)
