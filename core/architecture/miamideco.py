"""Miami Beach Deco hotel: tripartite street front with projecting window eyebrows."""
from math import ceil
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('miamideco', '1.0.0', 'Miami Beach Deco Hotel Architect')
PRODUCT = STYLE = 'miami-beach-deco-hotel'
VARIANTS = ('shell-pink-and-teal', 'ivory-and-coral')
EYEBROWS = ('ribbon-eyebrows', 'individual-eyebrows')
DOOR, HEAD = 1.40, 2.24
KINDS = dict(base='foundation', pier='column', spandrel='wall', sash='window',
             frame='beam', eyebrow='beam', deck='slab', coping='roof', flute='ornament')
DEFAULT_SUBSTANCE = 'cast-concrete'
SUBSTANCES = dict(sash='window-glass', frame='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Pastel hotel with a fluted central blade and shaded window bays.',
                       (15., 11., 13.), VARIANTS, KINDS, lines={'eyebrows': EYEBROWS},
                       size=dict(width=(10., 24.), height=(8., 19.), depth=(9., 22.)))}
random_controls = controls_for(sys.modules[__name__])


class Hotel(Poem):
    module = sys.modules[__name__]
    SIZE = (8., 24.)

    def compose(self):
        ivory = self.variant == VARIANTS[1]
        plaster = (241, 226, 197, 255) if ivory else (238, 178, 173, 255)
        accent = (186, 80, 64, 255) if ivory else (52, 127, 122, 255)
        self.PALETTE = dict.fromkeys(KINDS, plaster)
        self.PALETTE.update(base=(124, 120, 115, 255), sash=(55, 92, 105, 218),
                            eyebrow=accent, flute=accent, coping=accent, frame=(50, 52, 54, 255))
        a, b = self.w/2, self.d/2
        front = -b+.62
        parapet = self.h-.85*self.vary('blade-rise', .15)
        roof = parapet-.38
        levels = max(2, round(roof/3.25))
        storey = (roof-.12)/levels
        centre = 1.27
        wings = ceil((a-centre)/2.85)
        ribbons = self.line('eyebrows') == EYEBROWS[0]

        def panel(axis, plane, l, r, y, top, face):
            def part(role, u, v, bottom, high, n0=0., n1=.24, **tags):
                coords = (u,v,bottom,high,plane+n0,plane+n1) if axis == 'x' else (
                    plane+n0,plane+n1,bottom,high,u,v)
                self.member(role, *coords, face=face, **tags)

            mid = (l+r)/2
            entry = face == 'blade' and y == .12
            half = DOOR/2 if entry else min(.80, (r-l)*.35)
            sill, head = (y,y+HEAD) if entry else (y+.80,y+2.08)
            u,v = mid-half,mid+half
            part('pier', l,u,y,top)
            part('pier', v,r,y,top)
            if not entry:
                part('spandrel', u,v,y,sill)
                part('sash', u,v,sill,head,.10,.13)
                part('frame', mid-.023,mid+.023,sill,head,.075,.14)
                part('frame', u,v,head-.30,head-.255,.075,.14)
            part('spandrel', u,v,head,top, opening='entry' if entry else 'window')
            if face == 'front' and not ribbons:
                shade(u-.10,v+.10,head+.08)

        def shade(l, r, y):
            # Chamfer the outer tips of the projecting cast slab in plan.
            outline = [(l,front+.07),(l,front-.43),(l+.19,-b),
                       (r-.19,-b),(r,front-.43),(r,front+.07)]
            self.mesh('eyebrow', hull([(x,t,z) for x,z in outline for t in (y,y+.14)]))

        slabs = ceil(self.w/3.)
        for i in range(slabs):
            self.member('base', -a+self.w*i/slabs,-a+self.w*(i+1)/slabs,0.,.12,front,b)
        for level in range(levels):
            y, top = .12+level*storey,.12+(level+1)*storey
            self.member('deck', -a+.24,a-.24,top-.16,top,front+.24,b-.24)
            panel('x',front-.21,-centre,centre,y,top,'blade')
            for l,r in ((-a,-centre),(centre,a)):
                for i in range(wings):
                    panel('x',front,l+(r-l)*i/wings,l+(r-l)*(i+1)/wings,y,top,'front')
                if ribbons:
                    shade(l+.025,r-.025,y+2.16)
            for i in range(2*wings+1):
                panel('x',b-.24,-a+self.w*i/(2*wings+1),-a+self.w*(i+1)/(2*wings+1),y,top,'rear')
            side_bays = ceil((b-front-.48)/2.85)
            for plane in (-a,a-.24):
                for i in range(side_bays):
                    length = b-front-.48
                    panel('z',plane,front+.24+length*i/side_bays,
                          front+.24+length*(i+1)/side_bays,y,top,'side')
        for l,r,z in ((-a,-centre,front),(centre,a,front),(-a,a,b-.24)):
            self.member('coping',l,r,roof,parapet,z,z+.24)
        for l,r in ((-a,-a+.24),(a-.24,a)):
            self.member('coping',l,r,roof,parapet,front+.24,b-.24)
        self.member('coping',-centre,centre,roof,self.h,front-.21,front+.24)
        for x in (-1.14,-.96,-.78,.78,.96,1.14):
            self.member('flute',x-.036,x+.036,.12+HEAD,self.h-.10,front-.29,front-.21)
        return self.document(dict(eyebrows=self.line('eyebrows'), storeys=levels, wing_bays=wings))


def build_document(request):
    return Hotel(request).compose()


def rule_checks(document, _form):
    hotel = Hotel(document.request)
    a = hotel.w/2
    wings = ceil((a-1.27)/2.85)
    roof = hotel.h-.85*hotel.vary('blade-rise', .15)-.38
    levels = max(2, round(roof/3.25))
    parts = document.placements
    shades = [p for p in parts if p.role == 'eyebrow']
    ribbons = hotel.line('eyebrows') == EYEBROWS[0]
    ok = len(shades) == 2*levels*(1 if ribbons else wings)
    yield ('hotel_eyebrows', ok, 'Both wings are shaded on every storey.',
           'Incorrect number of projecting eyebrows.', [])
    lintels = [p for p in parts if p.parameters.get('opening') == 'entry']
    ok = len(lintels) == 1 and abs(lintels[0].dimensions[0]-DOOR) < 1e-6 and abs(
        lintels[0].position[1]-lintels[0].dimensions[1]/2-.12-HEAD) < 1e-6
    yield ('hotel_entry', ok, 'The central entry preserves its human-scale opening.',
           'Missing or incorrectly sized central entry.', [])
