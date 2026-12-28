"""Kaiping diaolou: a narrow concrete tower with a projecting lookout crown."""
from math import ceil
import sys


from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('diaolou', '1.0.0', 'Kaiping Diaolou Architect')
PRODUCT = STYLE = 'kaiping-diaolou'
VARIANTS = ('ivory-and-jade', 'grey-and-oxblood')
PROFILES = ('open-loggia', 'shuttered-loggia')
KINDS = dict(plinth='foundation', wall='wall', floor='floor', cornice='beam', pier='column',
             balustrade='railing', shutter='window', roof='roof', rafter='beam')
SUBSTANCES = dict(shutter='softwood', roof='terracotta', rafter='softwood')
DEFAULT_SUBSTANCE = 'cast-concrete'
FORMS = {PRODUCT: form(PRODUCT, 'Concrete tower with slit windows and a projecting lookout loggia.',
                       (7., 16., 8.), VARIANTS, set(KINDS)-{'shutter'},
                       size=dict(width=(5., 10.), height=(12., 24.), depth=(5., 11.)),
                       ratios={'height/width': (1.55, 4.8), 'height/depth': (1.45, 4.8)},
                       lines={'lookout': PROFILES})}
random_controls = controls_for(sys.modules[__name__])
ENTRY, HEAD = 1.12, 2.12
BASE = .24


class Diaolou(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 24.)

    def layout(self):
        deck = self.h-3.85
        return self.w/2-.64, self.d/2-.64, deck, max(3, ceil((deck-BASE)/3.25))

    def compose(self):
        x, z, deck, floors = self.layout()
        w, d = self.w/2, self.d/2
        warm = self.variant == VARIANTS[0]
        stone = (206, 190, 160, 255) if warm else (157, 161, 156, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(cornice=(232, 218, 187, 255) if warm else (194, 193, 183, 255),
                            plinth=(116, 109, 95, 255), roof=(56, 96, 77, 255) if warm else (121, 63, 52, 255),
                            shutter=(46, 75, 60, 255) if warm else (95, 46, 40, 255))
        self.slab('plinth', -x-.17, x+.17, -z-.17, z+.17, 0, BASE)
        pitch = (deck-BASE)/floors
        for level in range(floors):
            low = BASE+level*pitch
            high = low+pitch
            if level:
                self.slab('floor', -x, x, -z, z, low-.15, low, storey=level)
            for face, span, edge, sign in self.faces(x, z):
                def wall(a, b, y0, y1):
                    self.strip('wall', face, a, b, y0, y1, edge, sign, .26, storey=level)

                entry = face == 'front' and level == 0
                count = 1 if entry else ceil(2*span/(2.6*self.vary('window-pitch', .12)))
                half = ENTRY/2 if entry else .20
                sill, head = (low, low+HEAD) if entry else (low+.88, low+1.87)
                for i in range(count):
                    a = -span+2*span*i/count
                    b = -span+2*span*(i+1)/count
                    mid = (a+b)/2
                    wall(a, mid-half, low, high)
                    wall(mid+half, b, low, high)
                    if not entry:
                        wall(mid-half, mid+half, low, sill)
                    wall(mid-half, mid+half, head, high)
        for y0, y1, overhang in ((deck-.40, deck-.26, .14), (deck-.26, deck-.13, .30), (deck-.13, deck, .46)):
            for face, span, edge, sign in self.faces(x+overhang, z+overhang):
                self.strip('cornice', face, -span, span, y0, y1, edge, sign, overhang+.10)
        self.slab('floor', -x-.46, x+.46, -z-.46, z+.46, deck-.13, deck)
        eave = self.h-1.08
        for face, span, edge, sign in self.faces(x+.44, z+.44):
            count = max(2, ceil(2*span/1.85))
            joints = [-span+2*span*i/count for i in range(count+1)]
            for i, u in enumerate(joints):
                # End piers share the corner with the perpendicular façade.
                if face in ('front', 'back') or i not in (0, count):
                    self.strip('pier', face, max(-span,u-.16), min(span,u+.16), deck, eave, edge, sign, .30)
            for bay, (a, b) in enumerate(zip(joints, joints[1:])):
                self.strip('balustrade', face, a+.16, b-.16, deck, deck+.74, edge, sign, .17, bay=bay)
                if self.line('lookout') == PROFILES[1]:
                    for i in range(6):
                        top = deck+.96+i*.25
                        self.strip('shutter', face, a+.16, b-.16, top-.16, top, edge-sign*.07, sign,
                                   .08, bay=bay, slat=i)
            self.strip('cornice', face, -span, span, eave-.22, eave, edge, sign, .33)
        # Four tile planes over rafters, with a shortened ridge on the long axis.
        ridge = max(0.10, (d-w)*.85)
        for s in (-1, 1):
            self.roof_plane('roof', [(s*w,eave,-d),(s*w,eave,d),(0,self.h,ridge),(0,self.h,-ridge)],
                            piece=.48, course=.32, rafter='rafter')
            self.roof_plane('roof', [(-w,eave,s*d),(w,eave,s*d),(0,self.h,s*ridge)],
                            piece=.48, course=.32, rafter='rafter')
        return self.document(dict(storeys=floors, lookout=self.line('lookout')))

    @staticmethod
    def faces(x, z):
        return (('front', x, -z, 1), ('back', x, z, -1),
                ('left', z, -x, 1), ('right', z, x, -1))

    def strip(self, role, face, a, b, y0, y1, edge, sign, depth, **tags):
        c, d = sorted((edge, edge+sign*depth))
        coords = (a,b,y0,y1,c,d) if face in ('front','back') else (c,d,y0,y1,a,b)
        self.member(role, *coords, face=face, **tags)


def build_document(request):
    return Diaolou(request).compose()


def rule_checks(document, _form):
    model = Diaolou(document.request)
    _, z, _, _ = model.layout()
    blocked = [p.id for p in document.placements if p.role == 'wall'
               and abs(p.position[0])-p.dimensions[0]/2 < ENTRY/2-1e-6
               and abs(p.position[2]+z-.13) < p.dimensions[2]/2-1e-6
               and p.position[1]-p.dimensions[1]/2 < BASE+HEAD-1e-6]
    yield ('clear_entry', not blocked, 'The fixed entry is open.', 'The entry is obstructed.', blocked)
    bays = {(p.parameters['face'],p.parameters['bay']) for p in document.placements if p.role == 'balustrade'}
    slats = {(p.parameters['face'],p.parameters['bay'],p.parameters['slat'])
             for p in document.placements if p.role == 'shutter'}
    expected = {(face,bay,i) for face,bay in bays for i in range(6)} if model.line('lookout') == PROFILES[1] else set()
    yield ('lookout_bays', {face for face,_ in bays} == {'front','back','left','right'} and slats == expected,
           'All four lookout faces follow the selected profile.', 'The lookout bays do not match the profile.', [])
