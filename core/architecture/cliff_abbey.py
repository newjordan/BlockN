"""Saint Orme: a pilgrimage stair through twin drums to a vaulted abbey rock."""
from dataclasses import replace
from math import pi, ceil
import sys

import numpy as np

from . import basilica, sea_cloister
from .citadel_bridge import Bridge
from .historic import _bond, sector_mesh
from .schema import ArchitectInfo, BuildRequest
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('cliffabbey', '1.0.0', 'Saint Orme Abbey Fortress')
PRODUCT = STYLE = 'cliff-abbey-fortress'
SIZE = dict(width=(49,51), height=(44,48), depth=(80,88))
KINDS = dict(basilica.KINDS, crag='foundation', tread='stair', curb='wall', drum='wall',
             key='wall', ring='wall', haunch='wall', merlon='wall', needle='roof',
             breast='wall', vault_pier='wall', landing='floor', sea_step='stair', arcade='wall')
MASSIVE = {'crag': 'In situ granite including the rock-cut spine of the stair.'}
SUBSTANCES = dict(basilica.SUBSTANCES, crag='granite', tread='granite')
FORMS = {PRODUCT: form(PRODUCT, 'A citadel basilica above five barrel-vaulted cellars.',
                       (50,46,84), basilica.VARIANTS, KINDS, size=SIZE, lines={})}
DECK = 112*.18


class Abbey(Poem):
    module = sys.modules[__name__]
    SIZE = (32,88)
    arch = Bridge.arch

    def member(self, role, x0,x1,y0,y1,z0,z1, **tags):
        if KINDS[role] != 'wall':
            return super().member(role,x0,x1,y0,y1,z0,z1,**tags)
        for a,b in _bond(x0,x1,ceil(abs(x1-x0)/1.6),False):
            for c,d in _bond(y0,y1,ceil((y1-y0)/.8),False):
                for e,f in _bond(z0,z1,ceil((z1-z0)/1.6),False):
                    super().member(role,a,b,c,d,e,f,**tags)

    def rock(self):
        # Split the outcrop along transverse faults, leaving a level quarry bench.
        for j in range(20):
            for k in range(4):
                spread = ((self.w-33)-13)*(1-k/4)
                l,r = [-13-spread*self.rng.uniform(.42,1), 13+spread*self.rng.uniform(.42,1)]
                if j<10:
                    l = -13
                if j == 10 and not k:
                    l,r = -(self.w-33),(self.w-33)
                self.PALETTE['crag'] = self.rng.choice([(98,94,90,255),(112,106,96,255),(126,119,110,255)])
                self.member('crag', l,r,3*k,3*k+3,2*j,2*j+2)
        # Vertical outer abutments and springer shoulders bound five clear passages.
        spring = DECK-2.42
        for i in range(6):
            x = 5*i-12.5
            for bottom,top,half in [(12,spring,.9),(spring,DECK,.5)]:
                l,r = max(-13,x-half), min(13,x+half)
                for k in range(ceil((top-bottom)/.8)):
                    h = (top-bottom)/ceil((top-bottom)/.8)
                    for a,b in _bond(0,40,26,k%2):
                        self.member('vault_pier',l,r,bottom+k*h,bottom+(k+1)*h,a,b)
            if i < 5:
                self.arch('x',x+2.5,20,40,spring,DECK,2,.4,13,32)
        for side in (-1,1):
            for j in range(40):
                if 4<=j<10:
                    continue
                self.member('breast',side*12.48,side*13,DECK,DECK+1,j,j+1)
                if j%2:
                    self.member('merlon',side*12.48,side*13,DECK+1,DECK+1.7,j,j+1)

    def tower(self,x,z,base,radius,courses,spire=False):
        # Offset alternate courses by half a joint. The high stage has four belfry slots.
        for j in range(courses):
            for k in range(16):
                if spire and courses-7<=j<courses-1 and k%4==0:
                    continue
                a = (k+.5*(j%2))*pi/8
                self.mesh('drum',sector_mesh(x,z,radius-.65,radius,a,a+pi/8,
                                              base+j*.5,base+(j+1)*.5))
        y = base+courses*.5
        if not spire:
            for k in range(8):
                self.mesh('merlon',sector_mesh(x,z,radius-.65,radius,k*pi/4,k*pi/4+pi/8,y,y+.84))
            return
        n = ceil((self.h-y)/.68)
        for j in range(n):
            lo,hi = [y+(self.h-y)*i/n for i in (j,j+1)]
            r,s = [radius-(radius-.09)*i/n for i in (j,j+1)]
            for k in range(12):
                self.mesh('needle',sector_mesh(x,z,.82*r,r,k*pi/6,(k+1)*pi/6,lo,hi,.82*s,s))

    def stair(self):
        for step,(a,b) in enumerate(flights(self)):
            top = .18*(step+1)
            if step:
                self.member('crag',-2.5,2.5,0,top-.18,a,b)
            for side in (-1,1):
                self.member('tread',0,side*2,top-.18,top,a,b,step=step)
                self.member('curb',side*2,side*2.5,top-.18,top+.94,a,b)
        self.member('crag',-2.5,2.5,0,17.6,-8,-4)
        for side in (-1,1):
            for j in range(2):
                self.member('landing',0,side*2.5,17.6,18,-8+2*j,-6+2*j)
            self.tower(side*5.5,-6,0,3,50)
            for j in range(10):
                self.member('breast',side*2,side*2.5,18+.3*j,18.3+.3*j,-7,-5)
        self.arch('x',0,-6,2,21,23.85,2.5,.5,15,2)
        for j in range(5):
            self.member('merlon',j-2.5,j-2,23.85,24.6,-7,-6.5)

    def compose(self):
        self.PALETTE = dict(wall=(183,163,132,255), drum=(203,186,155,255),
                            key=(172,91,62,255),ring=(228,211,181,255),
                            needle=(69,86,98,255),tread=(174,158,133,255),
                            landing=(182,164,137,255))
        self.rock()
        self.stair()
        sea_cloister.range_house(self,DECK)
        self.tower(10.5,7,DECK,2.45,29,True)
        church = basilica.Basilica(BuildRequest(product=basilica.PRODUCT, variant=self.variant,
                                  width=16,height=14,depth=34,seed=self.request.seed,
                                  parameters={'variation':self.variation},detail=self.detail))
        for p in church.compose().placements:
            x,y,z = p.position
            self.placements.append(replace(p,position=(x,y+DECK,z+20)))
        return self.document(dict(sea_rises=112, cloister_bays=24, cellars=9, rises=112, summit=DECK))


def flights(c):
    for start,end,n in [(40-c.d,-8,100),(-4,0,12)]:
        yield from _bond(start,end,n,False)


def clear(c, boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    def open_run(x,z0,z1,y):
        return not np.any((lo[:,0]<x+.85) & (hi[:,0]>x-.85) & (lo[:,1]<y+2.2) &
                          (hi[:,1]>y+.001) & (lo[:,2]<z1-.001) & (hi[:,2]>z0+.001))
    return (sea_cloister.accessible(boxes,DECK) and all(open_run(0,a,b,.18*(i+1)) for i,(a,b) in enumerate(flights(c))) and
            open_run(0,-8,-4,18) and open_run(0,0,40,DECK) and
            all(open_run(x,0,40,12) for x in range(-10,11,5)))


def build_document(request):
    return Abbey(request).compose()


def random_controls(product,rng):
    return roll(FORMS[product],rng)


def substances_for(form):
    return basilica.substances_for(form) | {'granite'}


def rule_checks(document,form):
    c = Abbey(document.request)
    actual = {p.id:p for p in document.placements}
    missing = [p.id for p in c.compose().placements if actual.get(p.id)!=p]
    yield ('abbey_bond',not missing and len(actual)==len(document.placements),
           'Abbey fabric complete.', 'Broken vault, approach or basilica.',missing)
    boxes = [(np.subtract(p.position,np.array(p.dimensions)/2),
              np.add(p.position,np.array(p.dimensions)/2)) for p in document.placements]
    yield ('pilgrimage',bool(boxes) and clear(c,boxes),'Stairs, nave and cellars open.',
           'Blocked pilgrimage route or cellar.',[])
