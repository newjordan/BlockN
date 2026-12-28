"""Læsø longhouse with a timber frame and rolled eelgrass eaves."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('laesoe', '1.0.0', 'Læsø Eelgrass Longhouse Architect')
PRODUCT = STYLE = 'laesoe-eelgrass-longhouse'
SIZE = dict(width=(8., 16.), height=(5., 7.), depth=(5., 8.))
VARIANTS = ('silver-grass-whitewash', 'brown-grass-ochre')
PROFILES = ('rolled-eaves', 'deep-eaves')
KINDS = dict(plinth='wall', sill='beam', post='column', plate='beam', tie='beam',
             rafter='beam', lath='beam', panel='infill', sash='beam', light='window', gable='infill',
             grass='roof', roll='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(plinth='granite', panel='lime-plaster', gable='lime-plaster',
                  light='window-glass', grass='thatch', roll='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Danish timber longhouse with tied eelgrass rolls and a layered roof.',
                       (12., 5.8, 6.), VARIANTS, KINDS, size=SIZE, lines={'eaves': PROFILES})}


class Laesoe(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 16.)
    TIMBER_KINDS = frozenset({'column', 'beam'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        long = self.w/2-.22
        radius = .22 if verse(self.request)['eaves'] == PROFILES[0] else .34
        radius *= self.vary('roll-bulk', .08)
        side = self.d/2-2*radius-.16
        bays = max(3, 2*ceil(long/(2.55*self.vary('bent-spacing', .06))-.5)+1)
        marks = [-long+2*long*i/bays for i in range(bays+1)]
        door = self.passage(1.02)/2
        head = max(2.03, self.player.clearances().door_height) if self.player else 2.03
        wall = max(2.62, head+.32, self.h*.46)
        ridge = self.h-.22
        if door+.18 >= long/bays or wall+.55 > ridge:
            raise ValueError('Requested entrance does not fit the central frame bay')
        return marks, side, radius, wall, ridge, door, head

    def roll_pieces(self, radius):
        eave = self.d/2-radius
        for side in (-1, 1):
            for i,(a,b) in enumerate(_bond(-self.w/2,self.w/2,ceil(self.w/.56),False)):
                yield side, i, [(x, y, side*(eave+z)) for x, scale in ((a,.94),(a+(b-a)*.46,1.),(b,.94))
                                for j in range(12) for y,z in [(radius*scale*sin(j*pi/6),radius*scale*cos(j*pi/6))]]

    def compose(self):
        marks, side, radius, wall, ridge, door, head = self.layout()
        left, right = marks[0], marks[-1]
        silver = self.variant == VARIANTS[0]
        wood = (81,59,45,255) if silver else (100,54,36,255)
        plaster = (228,218,197,255) if silver else (200,153,82,255)
        tones = ((126,116,91,255),(142,132,108,255),(154,145,122,255)) if silver else (
                 (93,73,49,255),(111,86,56,255),(126,99,64,255))
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(plinth=(119,111,101,255),panel=plaster,gable=plaster,light=(99,123,122,255))
        center = (len(marks)-2)//2
        for sign in (-1, 1):
            outer, inner = sign*side, sign*(side-.17)
            for i,(a,b) in enumerate(zip(marks, marks[1:])):
                entrance = sign == -1 and i == center
                runs = ((a,-door),(door,b)) if entrance else ((a,b),)
                for l,r in runs:
                    for u,v in _bond(l,r,ceil((r-l)/.48),False):
                        self.member('plinth',u,v,0,.28,outer,inner)
                    self.member('sill',l,r,.28,.42,outer,inner)
                self.member('plate',a,b,wall-.17,wall,outer,inner)
                l,r = a+.075,b-.075
                if entrance:
                    self.member('post',-door-.09,-door,.42,head,outer,inner)
                    self.member('post',door,door+.09,.42,head,outer,inner)
                    self.member('sash',-door-.09,door+.09,head,head+.12,outer,inner)
                    panels = [(l,-door-.09,.42,head+.12),(door+.09,r,.42,head+.12),
                              (l,r,head+.12,wall-.17)]
                else:
                    u,v = (a+b)/2-.37,(a+b)/2+.37
                    panels = [(l,r,.42,1.10),(l,r,1.94,wall-.17),
                              (l,u,1.10,1.94),(v,r,1.10,1.94)]
                    for f in (u+.03,(a+b)/2,v-.03):
                        self.member('sash',f-.03,f+.03,1.10,1.94,outer,inner)
                    for y in (1.10,1.49,1.88):
                        self.member('sash',u,v,y,y+.06,outer,inner)
                    for f,g in ((u+.06,(a+b)/2-.03),((a+b)/2+.03,v-.06)):
                        for y0,y1 in ((1.16,1.49),(1.55,1.88)):
                            self.member('light',f,g,y0,y1,sign*(side-.064),sign*(side-.052))
                for u,v,y0,y1 in panels:
                    self.member('panel',u,v,y0,y1,sign*(side-.03),inner)
            for i,m in enumerate(marks):
                self.member('post',m-.075,m+.075,.28,wall-.17,outer,inner,bent=i,side=sign)

        def structure(z):
            return ridge-(ridge-wall)*z/side

        for i,m in enumerate(marks):
            self.member('tie',m-.075,m+.075,wall-.16,wall,-side,side,bent=i)
            for sign in (-1,1):
                self.mesh('rafter',hull([(m+dx,structure(z)-dy,sign*z)
                                         for dx in (-.06,.06) for z in (0.,self.d/2-radius)
                                         for dy in (0.,.16)]),bent=i,side=sign)
        for m in (left,right):
            for a,b in _bond(-side+.17,side-.17,ceil((2*side-.34)/.58),False):
                self.member('plinth',m-.075,m+.075,0,.28,a,b)
                self.member('sill',m-.075,m+.075,.28,.42,a,b)
                self.member('post',m-.075,m+.075,.42,structure(abs(a))-.16,a,a+.07)
                self.member('panel',m-.045,m+.045,.42,wall,a+.07,b)
                for c,d in ([(a,0.),(0.,b)] if a < 0 < b else [(a,b)]):
                    if d-c < 1e-7:
                        continue
                    self.mesh('gable',hull([(m+dx,y,z) for dx in (-.045,.045) for z in (c,d)
                                            for y in (wall,structure(abs(z)))]))

        eave = self.d/2-radius
        seat = structure(eave)
        for side_sign, i, points in self.roll_pieces(radius):
            self.PALETTE['roll'] = tones[(i+int(side_sign > 0))%3]
            self.mesh('roll',hull([(x,y+seat,z) for x,y,z in points]),side=side_sign,bundle=i,
                      construction='rolled eelgrass at rafter tails')
        for sign in (-1,1):
            for row,(a,b) in enumerate(_bond(0,eave,ceil(eave/.29),False)):
                # Lap each upper course over the downhill course. The thicker
                # skirt swells toward the tied eave rolls, not toward the ridge.
                c = min(a+.065,b)
                for u,v in zip(marks,marks[1:]):
                    self.mesh('lath',hull([(x,structure(z)-dy,sign*z) for x in (u,v)
                                           for z in (a,c) for dy in (0.,.05)]),side=sign,course=row)
                b = min(eave,b+.055)
                for i,(u,v) in enumerate(_bond(-self.w/2,self.w/2,ceil(self.w/.64),row%2)):
                    self.PALETTE['grass'] = tones[(i+2*row+int(sign>0))%3]
                    self.mesh('grass',hull([(x,structure(z)+t,sign*z) for x in (u,v) for z in (a,b)
                                            for t in (0.,.22+(radius-.18)*(z/eave)**2)]),
                              side=sign,course=row,bundle=i,construction='lapped eelgrass packing')
        return self.document(dict(bays=len(marks)-1,eave_roll_diameter=2*radius))


def build_document(request):
    return Laesoe(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = Laesoe(document.request)
    _, side, radius, wall, ridge, door, head = model.layout()
    eave = model.d/2-radius
    seat = ridge-(ridge-wall)*eave/side
    for sign,i,points in model.roll_pieces(radius):
        model.mesh('roll',hull([(x,y+seat,z) for x,y,z in points]),side=sign,bundle=i)
    rolls = [p for p in document.placements if p.role == 'roll']

    def signature(placements):
        return {p.id: (p.position,p.dimensions,p.parameters.get('vertices'),p.parameters.get('faces'))
                for p in placements}

    yield ('eelgrass_eaves', len(rolls) == len(model.placements) and signature(rolls) == signature(model.placements),
           'Tied bundles fill both eaves.', 'An eave bundle is missing or displaced.', [p.id for p in rolls])
    opening = ((-door,door),(0.,head),(-side,-side+.17))
    blocked = [p.id for p in document.placements if all(
        min(c+d/2,hi)-max(c-d/2,lo)>1e-6 for c,d,(lo,hi) in zip(p.position,p.dimensions,opening))]
    yield ('clear_entry', not blocked, 'The central door bay is clear.', 'The door bay is obstructed.', blocked)
