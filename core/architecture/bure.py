"""Fijian-inspired bure: a raised stone yavu, woven walls and a deep thatched hip."""
from math import ceil, hypot
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('bure', '1.0.0', 'Fijian Bure Architect')
PRODUCT = STYLE = 'fijian-yavu-bure'
SIZE = dict(width=(5.4, 8.), height=(5.4, 8.), depth=(8., 15.))
VARIANTS = ('gold-thatch-and-grey-stone', 'weathered-thatch-and-dark-stone')
PROFILES = ('low-yavu', 'high-yavu')
KINDS = dict(yavu='foundation', floor='floor', step='stair', post='column', plate='beam',
             mat='wall', batten='trim', jamb='column', lintel='beam', thatch='roof', rafter='beam')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(yavu='granite', step='granite', mat='thatch', thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Steep thatched hip on woven walls and a raised stone yavu.',
                       (6.6, 6.4, 10.4), VARIANTS, KINDS, size=SIZE, lines={'platform': PROFILES})}
ENTRY = .49
OVERHANG = .65
FACES = ('front', 'right', 'back', 'left')


class Bure(Composer):
    module = sys.modules[__name__]
    SIZE = (5.4, 15.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        deck = .84 if verse(self.request)['platform'] == PROFILES[1] else .48
        half, end = w/2, d/2
        eave = deck + 2.14
        hip = min(half*self.vary('hip-run', .10), end-.40)
        # The shallower of the elevations sets the wall-head cut so no wall
        # crosses the exterior thatch. At corners both roof slopes fit over it.
        slope = (h-eave)/max(half, hip)
        head = eave + OVERHANG*slope - .13*hypot(1, slope)
        return half, end, h, deck, eave, hip, head

    def compose(self):
        half, end, h, deck, eave, hip, head = self.layout()
        weathered = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (96, 65, 43, 255))
        self.PALETTE.update(yavu=(72, 72, 69, 255) if weathered else (119, 117, 105, 255),
                            mat=(142, 124, 95, 255) if weathered else (183, 147, 89, 255),
                            thatch=(128, 113, 87, 255) if weathered else (170, 133, 72, 255))
        self.PALETTE['step'] = self.PALETTE['yavu']
        a, b = half-OVERHANG, end-OVERHANG
        px, pz = a+.23, b+.23
        for s in (-1, 1):
            self.ashlar('yavu', (0, (deck-.09)/2, s*(pz-.14)), (2*px, deck-.09, .28), axis='x')
            self.ashlar('yavu', (s*(px-.14), (deck-.09)/2, 0), (.28, deck-.09, 2*(pz-.28)), axis='z')
        self.slab('floor', -px, px, -pz, pz, deck-.09, deck, module=.62)
        steps = ceil(deck/.18)
        for i in range(steps):
            z = -pz-(steps-i)*.25
            self.member('step', -.59, .59, 0, deck*(i+1)/steps, z, z+.25, index=i)

        def stick(role, axis, lo, hi, fixed, y0, y1, thick, **tags):
            t = thick/2
            if axis == 'x':
                self.member(role, lo, hi, y0, y1, fixed-t, fixed+t, **tags)
            else:
                self.member(role, fixed-t, fixed+t, y0, y1, lo, hi, **tags)

        pitch = 1.47*self.vary('wall-bay', .08)
        def elevation(axis, face, radius, fixed):
            # The entry is an independent fixed-size bay; the wings grow outward.
            spans = [(-radius, radius)] if face != 'front' else [(-radius, -ENTRY-.07), (ENTRY+.07, radius)]
            for lo, hi in spans:
                bays = _bond(lo, hi, ceil((hi-lo)/pitch), False)
                for i, (l, r) in enumerate(bays):
                    if i or axis == 'x':
                        stick('post', axis, l-.055,l+.055,fixed,deck,head,.11,face=face)
                    stick('plate', axis,l,r,fixed,head-.12,head,.145,face=face)
                    for j, (y0,y1) in enumerate(_bond(deck, head-.12, ceil((head-.12-deck)/.13), False)):
                        stick('mat', axis,l,r,fixed+(.006 if j%2 else -.006),y0,y1,.032,face=face)
                    for u,v in _bond(l,r,ceil((r-l)/.24),False):
                        c = (u+v)/2
                        stick('batten',axis,c-.013,c+.013,fixed,deck,head-.12,.058,face=face)
                if axis == 'x':
                    stick('post', axis,hi-.055,hi+.055,fixed,deck,head,.11,face=face)
            if face == 'front':
                stick('plate',axis,-ENTRY-.07,ENTRY+.07,fixed,head-.12,head,.145,face=face)
                for l,r in ((-ENTRY-.07,-ENTRY),(ENTRY,ENTRY+.07)):
                    stick('jamb',axis,l,r,fixed,deck,deck+1.86,.13,face=face)
                stick('lintel',axis,-ENTRY-.07,ENTRY+.07,fixed,deck+1.86,deck+1.99,.15,face=face)
                stick('mat',axis,-ENTRY-.07,ENTRY+.07,fixed,deck+1.99,head-.12,.045,face=face)

        elevation('x', 'front', a, -b)
        elevation('z', 'right', b, a)
        elevation('x', 'back', a, b)
        elevation('z', 'left', b, -a)
        edge = [(-half,eave,-end),(half,eave,-end),(half,eave,end),(-half,eave,end)]
        ridge = [(0,h,-end+hip),(0,h,end-hip)]
        for i, face in enumerate(FACES):
            top = ([ridge[0]], ridge[::-1], [ridge[1]], ridge)[i]
            self.roof_plane('thatch', [edge[i],edge[(i+1)%4],*top], thickness=.13,
                            course=.37, piece=.32, rafter='rafter', spacing=.64,
                            section=(.075,.13), face=face)
        return self.document(dict(platform_height=deck, clear_entry_width=2*ENTRY,
                                  ridge_length=2*(end-hip), wall_bay_pitch=pitch))


def build_document(request):
    return Bure(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, end, _, deck, _, _, _ = Bure(document.request).layout()
    for role in ('thatch', 'rafter'):
        faces = {p.parameters.get('face') for p in document.placements if p.role == role}
        yield (f'four_hip_{role}_faces', faces == set(FACES), 'Each hip face has members.',
               'A hip face is missing members.', [])
    z = -end+OVERHANG
    blocked = [p.id for p in document.placements
               if abs(p.position[2]-z)-p.dimensions[2]/2 < .03
               and abs(p.position[0])-p.dimensions[0]/2 < ENTRY-1e-6
               and p.position[1]+p.dimensions[1]/2 > deck+1e-6
               and p.position[1]-p.dimensions[1]/2 < deck+1.86-1e-6]
    yield ('open_yavu_entry', not blocked, 'The framed entry is open.', 'Members obstruct the entry.', blocked)
