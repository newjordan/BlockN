"""Alsatian-inspired market hall: an open oak arcade below a framed upper room."""
import math
import sys
from collections import Counter

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('alsatian', '1.0.0', 'Alsatian Timber Market Hall Architect')
PRODUCT = STYLE = 'alsatian-timber-market-hall'
SIZE = {'width': (6, 11), 'height': (7.6, 11), 'depth': (9, 40)}
VARIANTS = ('cream-and-terracotta', 'ochre-and-smoked-oak')
KINDS = dict(plinth='foundation', post='column', knee='beam', tie='beam', sill='beam',
             joist='beam', board='floor', stud='column', brace='beam', infill='wall',
             casement='window', gable_board='wall', rafter='beam', purlin='beam', tile='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(plinth='sandstone', infill='fired-clay-brick', casement='window-glass', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'An open market arcade carrying a lime-plastered timber hall.',
                       (8, 9, 18), VARIANTS, KINDS, lines={}, size=SIZE)}


class MarketHall(Composer):
    module = sys.modules[__name__]

    def layout(self):
        for label, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, label, *SIZE[label])
        wall = self.w/2-.38
        end = self.d/2-.42
        bays = math.ceil(2*end/(3.35*self.vary('bay-length', .08)))
        frames = [-end+2*end*i/bays for i in range(bays+1)]
        deck = 2.95*self.vary('arcade-height', .055)
        plate = max(deck+2.08, self.h-(self.w/2)*self.vary('roof-slope', .12)*.84)
        return wall, frames, deck, plate

    def compose(self):
        wall, frames, deck, plate = self.layout()
        span = self.w/2
        pitch = (self.h-plate)/span
        self.PALETTE = dict(plinth=(159, 123, 102, 255), infill=(239, 223, 193, 255),
                            casement=(77, 109, 118, 255), tile=(158, 72, 49, 255),
                            gable_board=(124, 84, 58, 255))
        oak = (93, 58, 39, 255)
        if self.variant == VARIANTS[1]:
            oak = (55, 42, 36, 255)
            self.PALETTE.update(infill=(225, 174, 99, 255), tile=(120, 56, 43, 255))
        self.PALETTE.update({r: oak for r in KINDS if r not in self.PALETTE})

        def face(role, a, b, lo, hi, cross, thick, axis='z', **tags):
            bounds = (cross-thick/2, cross+thick/2, lo, hi, a, b)
            if axis == 'x':
                bounds = (a, b, lo, hi, cross-thick/2, cross+thick/2)
            self.member(role, *bounds, **tags)

        def profile(role, polygon, thickness, cross, axis='x', **tags):
            self.mesh(role, oriented_profile(polygon, thickness, axis, 0, cross), **tags)

        def slope_member(role, a, b, y, top, thick, cross, axis='x', **tags):
            profile(role, [(a,y-thick),(b,top-thick),(b,top),(a,y)], cross[1], cross[0], axis, **tags)

        for i, z in enumerate(frames):
            for side in (-1, 1):
                x = side*wall
                face('plinth', z-.19,z+.19,0,.25,x,.38)
                face('post', z-.135,z+.135,.25,deck,x,.27, frame=i, side=side)
                face('stud', z-.10,z+.10,deck,plate,x,.20)
                a, b = sorted((x, x-side*.65))
                y, top = (deck-.77, deck-.18) if side < 0 else (deck-.18, deck-.77)
                slope_member('knee', a,b,y,top,.16,(z,.16))
            face('tie', -wall-.13,wall+.13,deck-.22,deck,z,.25,'x', frame=i)
            for side in (-1, 1):
                a,b = sorted((0, side*span))
                roof = lambda x: self.h-pitch*abs(x)
                slope_member('rafter', a,b,roof(a)-.06,roof(b)-.06,.20,(z,.16), frame=i, side=side)
            face('tie', -wall-.12,wall+.12,plate-.05,plate+.12,z,.19,'x')

        def panel(a,b,cross,axis):
            center = (a+b)/2
            half = min(.48, (b-a)*.23)
            l,r = center-half,center+half
            sill,head = deck+.81,deck+1.72
            for u,v,lo,hi in ((a,l,deck,plate-.075),(r,b,deck,plate-.075),(l,r,deck,sill),(l,r,head,plate-.075)):
                # Model the lime-rendered brick nogging as laid panels, not one slab.
                rows = math.ceil((hi-lo)/.65)
                columns = math.ceil((v-u)/1.4)
                for i in range(rows):
                    y0, y1 = (lo+(hi-lo)*k/rows for k in (i,i+1))
                    for j in range(columns):
                        x0, x1 = (u+(v-u)*k/columns for k in (j,j+1))
                        face('infill', x0,x1,y0,y1,cross,.106,axis)
            face('casement',l,r,sill,head,cross,.035,axis)
            for u in (l,center,r):
                face('stud',u-.04,u+.04,sill-.06,head+.06,cross,.17,axis)
            for y in (deck+.1,sill,head,plate):
                face('sill',a,b,y-.085,y+.055,cross,.185,axis)
            for u,v,y,top in ((a,l,deck+.20,plate-.10),(r,b,plate-.10,deck+.20)):
                slope_member('brace',u,v,y,top,.13,(cross,.164),axis)

        for j,(a,b) in enumerate(zip(frames,frames[1:])):
            for side in (-1,1):
                panel(a,b,side*wall,'z')
            joists = math.ceil((b-a)/.55)
            for k in range(joists):
                z = a+(k+.5)*(b-a)/joists
                face('joist',-wall,wall,deck,deck+.15,z,.10,'x')
            boards = math.ceil(2*wall/.22)
            for k in range(boards):
                x = -wall+2*wall*(k+.5)/boards
                face('board',a,b,deck+.15,deck+.185,x,2*wall/boards)
            for x in (-wall,-wall/2,0,wall/2,wall):
                y = self.h-pitch*abs(x)-.19
                face('purlin',a,b,y-.12,y,x,.13)
            z0 = -self.d/2 if j == 0 else a
            z1 = self.d/2 if j == len(frames)-2 else b
            courses = math.ceil(span/.32)
            for k in range(courses):
                n = math.ceil((z1-z0)/.58)
                cuts = sorted({z0,z1,*(z0+(l+.5*(k%2))*(z1-z0)/n for l in range(1-k%2,n))})
                for u,v in zip(cuts,cuts[1:]):
                    for side in (-1,1):
                        x1,x2 = sorted((side*k*span/courses,side*(k+1)*span/courses))
                        slope_member('tile',x1,x2,self.h-pitch*abs(x1),self.h-pitch*abs(x2),
                                     .065,((u+v)/2,v-u))

        for z in (frames[0],frames[-1]):
            n = math.ceil(2*wall/2.75)
            for i in range(n):
                a,b = (-wall+2*wall*j/n for j in (i,i+1))
                panel(a,b,z,'x')
                if i:
                    face('stud',a-.07,a+.07,deck,plate,z,.17,'x')
            gable_top = lambda x: self.h-pitch*abs(x)-.063
            for side in (-1,1):
                count = math.ceil(wall/.19)
                for i in range(count):
                    a,b = sorted(side*wall*j/count for j in (i,i+1))
                    profile('gable_board', [(a,plate),(b,plate),(b,gable_top(b)),(a,gable_top(a))], .08, z)
            for x in (-wall,-wall/2,0,wall/2,wall):
                face('stud',x-.07,x+.07,plate,gable_top(abs(x)+.07),z,.17,'x')
        return self.document({'arcade_bays': len(frames)-1, 'clear_aisle': 2*(wall-.66),
                              'arcade_soffit': deck-.22, 'wall_plate': plate})


def build_document(request):
    return MarketHall(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    wall, frames, deck, _ = MarketHall(document.request).layout()
    for role in ('post','rafter'):
        members = [p for p in document.placements if p.role == role]
        expected = Counter((i,side) for i in range(len(frames)) for side in (-1,1))
        actual = Counter((p.parameters.get('frame'),p.parameters.get('side')) for p in members)
        yield (f'{role}_pairs', actual == expected, f'Every transverse frame has paired {role}s.',
               f'The transverse grid is missing or duplicates {role}s.', [p.id for p in members])
    blockers = [p.id for p in document.placements
                if abs(p.position[0])-p.dimensions[0]/2 < wall-.66
                and p.position[1]-p.dimensions[1]/2 < deck-.22-1e-6
                and p.position[1]+p.dimensions[1]/2 > 0]
    yield ('open_market_aisle', not blockers, 'The open end portals share a clear central aisle.',
           'A member blocks the central market aisle.', blockers)
