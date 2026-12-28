"""Alcázar of the Two Rills — five barrel vaults beneath a garden belvedere."""
from collections import Counter
from math import sqrt
import sys

from .andalusi import ASHLAR, BRICK_RED, MARBLE, STONE_PALE
from .coursed import Coursed, Lights, hull
from .grammar import Bounds, paved_below
from .historic import Form
from .schema import ArchitectInfo, BuildRequest

ARCHITECT = ArchitectInfo('water-palace','1.0.0','Andalusi water palace')
PRODUCT = 'alcazar'
FORMS = {PRODUCT: Form(PRODUCT,'Fortified irrigation garden',(30,16,32),('rills',),
                       frozenset({'vault','race','wall','arcade'}))}
KINDS = dict(wall='wall', pier='pier', vault='vault', arcade='arch', tile='slab',
             race='slab', bed='slab', step='slab', dome='roof', coping='wall')
PALETTE = dict(wall=(200,150,105,255), pier=ASHLAR, vault=STONE_PALE, arcade=BRICK_RED,
               tile=MARBLE, race=(43,157,165,255), bed=(95,128,65,255), step=ASHLAR,
               dome=(51,113,105,255), coping=(191,96,58,255))
SUBSTANCES = dict(tile='marble', wall='sandstone', race='glazed-tile', bed='earth-fill',
                  coping='terracotta', dome='glazed-tile')
BAYS = range(-10,11,5)


class Alcazar(Coursed):
    module = sys.modules[__name__]
    PALETTE = PALETTE
    y_f, pitch, stretch = 0, .32, .88

    def block(self, role, a,b,c,d, low,high, **tags):
        self.ashlar(role, ((a+b)/2,(low+high)/2,(c+d)/2), (b-a,high-low,d-c), **tags)

    def screen(self, axis, cross, along, length, centers, base, top, radius, thickness=1):
        self.T = thickness
        lights = Lights(base)
        for u in centers:
            sill = -1.2 if axis=='x' and u==0 and base<0 else max(0,base)
            lights.arch(u-along,radius,sill,max(base,0)+(2.32 if base>0 else 2.24),.28,
                        f'{axis}:{cross}:{base}:{u}','arcade',lift=.38)
        self.wall('wall',axis,along,cross,length,base,top,lights)

    def sluices(self):
        for z in (6.5,15.5):
            self.screen('x',z,0,26,BAYS,-1.2,5.6,1.55)
        for j in range(6):
            x = -12.5+5*j
            self.T = 1
            opening = Lights(0)
            if j not in (0,5):
                opening.arch(0,.62,0,2.24,.24,f'cross:{j}','arcade')
            self.wall('pier','z',11,x,8,0,3.1,opening)
            if j in (0,5):
                self.block('wall',x-.5 if j==0 else x,x if j==0 else x+.5,7,15,3.1,5.6)
        for x in BAYS:
            for i in range(16):
                self.arch('vault','x',x,7.25+i*.5,2,3.1,.5,f'barrel:{x}:{i}',thick=.5)
        self.block('tile',-13,13,6,16,5.6,6)
        for s in (-1,1):
            a,b = sorted((s*.8,s*13))
            self.block('tile',a,b,7,15,-1.2,0)
            for z in (6,15):
                for x in (5,10):
                    self.block('tile',s*x-sqrt(1.55**2-.38**2),s*x+sqrt(1.55**2-.38**2),z,z+1,-1.2,0)
        self.block('tile',-.8,.8,10,12,-.32,0)

    def garden(self):
        self.screen('x',-15.5,0,28,[-10,-5,0,5,10],-1.2,5,1.2)
        self.block('race',-.8,.8,-16,16,-1.2,-.9)
        self.block('tile',-.8,.8,-14,-12,-.32,0)
        for s in (-1,1):
            def parcel(role,a,b,z,w,y,h,**tags):
                self.block(role,*sorted((s*a,s*b)),z,w,y,h,**tags)
            parcel('wall',14,15,-16,16,-1.2,5.6)
            parcel('wall',13,14,6,16,-1.2,5.6)
            parcel('tile',13,15,6,16,5.6,6)
            parcel('tile',.8,14,-15,-12,-1.2,0)
            for x in (5,10):
                parcel('tile',x-sqrt(1.2**2-.38**2),x+sqrt(1.2**2-.38**2),-16,-15,-1.2,0)
            parcel("tile",8,14,-12,6,-1.2,0)
            for z in (-12,-3):
                parcel("tile",.8,2,z,z+8,-1.2,0)
                parcel('bed',2,8,z,z+8,-1.2,-.55)
            parcel('tile',.8,8,5,6,-1.2,0)
            # Transverse distributaries pass under the promenade flags.
            parcel('race',.8,8,-4,-3,-1.2,-.9)
            parcel('tile',.8,8,-4,-3,-.32,0)
            for i in range(30):
                z = -3+.3*i
                parcel('step',9,11,z,z+.3,0,.2*(i+1),rise=(s,i))
            for i in range(20):
                z = -15.7+1.6*i
                y = 6 if z>=6 else 5.6
                parcel('coping',14,15,z,z+.8,y,y+1)
            for z in (-12,-5,2,12):
                parcel('wall',15,17,z-2,z+2,-1.2,8)
                parcel('coping',14.8,17.2,z-2.2,z+2.2,8,8.35)

    def mirador(self):
        for s in (-1,1):
            self.screen('x',11+s*4.5,0,10,[-3,0,3],6,10.25,1.15)
            self.screen('z',s*4.5,11,8,[8.5,11,13.5],6,10.25,.92)
        # Diagonal squinches bridge the corners of the square to an octagonal eye.
        for s in (-1,1):
            self.block('tile',-5,5,11+4.4*s-.6,11+4.4*s+.6,10.25,10.65)
            self.block('tile',4.4*s-.6,4.4*s+.6,7.2,14.8,10.25,10.65)
            for t in (-1,1):
                for i in range(5):
                    u = 1.6+.44*i
                    v = u+.44
                    # x + z = 5.4 is just inside the intrados at 45 degrees.
                    poly = [(u,5.4-u),(v,5.4-v),(v,3.8),(u,3.8)]
                    if not i:
                        poly.pop()
                    self.mesh('tile',hull([(s*x,y,11+t*z) for x,z in poly for y in (10.25,10.65)]))
        self.dome('dome',(0,11),10.65,4.6,.38)

    def compose(self):
        self.sluices()
        self.garden()
        self.mirador()
        for p in self.placements:
            if p.role in ('arcade','vault'):
                red = p.parameters.get('unit')=='voussoir' and p.parameters['course']%2
                p.material = BRICK_RED if red else STONE_PALE
                p.substance = 'fired-clay-brick' if red else 'limestone'
        return self.document({'typology':'Andalusi water palace'})


def build_document():
    return Alcazar(BuildRequest(product=PRODUCT, detail='standard')).compose()


def intact(parts):
    keys = Counter(p.parameters['opening_id'] for p in parts
                   if p.role=='vault' and p.parameters.get('keystone'))
    return keys == Counter(f'barrel:{x}:{i}' for x in BAYS for i in range(16))


def routes():
    yield -.65,.65,-.9,-.34,-16,16
    yield -7.9,7.9,-.9,-.34,-3.9,-3.1
    yield -11,11,0,2,10.65,11.35
    yield -12,12,0,2,-13.8,-12.2
    yield -10.5,10.5,6,8,10.6,11.4
    for s in (-1,1):
        x = 10*s
        yield x-.45,x+.45,0,2,-16,-3
        yield 5*s-.45,5*s+.45,0,2,-16,-12.5
        yield 1.4*s-.4,1.4*s+.4,0,2,-13,5.9
        yield min(1.4*s,5*s)-.4,max(1.4*s,5*s)+.4,0,2,5.1,5.9
        yield 5*s-.4,5*s+.4,0,2,5.2,16
        for i in range(30):
            h = .2*(i+1)
            yield x-.5,x+.5,h,h+2,-3+.3*i,-2.7+.3*i
        yield x-.5,x+.5,6,8,6,11


def faults(boxes):
    for a,b,y,h,c,d in routes():
        lane = Bounds((a,y,c),(b,h,d))
        local = [p for p in boxes if p.low[2]<d and p.high[2]>c and p.low[0]<b and p.high[0]>a]
        if not paved_below(lane,local) or any(lane.intersects(p) for p in local):
            yield lane
