"""Prokonnesos: water saws and a marble mart above the island quays."""
from math import pi, sin, cos
import numpy as np
from trimesh.creation import cylinder
from .gnapheion import wheel
from .sinai import station
from .stone_routes import blocked


WATER = (47,146,164,255)
BRONZE = (186,109,45,255)


def prokonnesos(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,v,w,d,a,b,role='pier',color=None):
        start = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),marble=tag)
        if color:
            for p in c.placements[start:]:
                p.material = color

    def bar(tag,a,b,r,color=BRONZE):
        n = int(np.ceil(np.linalg.norm(np.subtract(a,b))/3))
        points = np.linspace(a,b,n+1)+[0,0,z]
        for start,end in zip(points,points[1:]):
            m = cylinder(r,segment=[start,end],sections=12)
            c.mesh('cornice',m,marble=tag)
            c.placements[-1].material = color

    ivory = (244,230,209,255)
    iron = (62,75,88,255)
    bed('court',0,-5,26,10,0,.4,'floor')
    bed('quay',0,-18,84,16,0,.4,'floor')
    for s in (-1,1):
        bed('sea',s*28,-50,28,48,0,.22,'floor',WATER)
        bed('rampart',s*28,-10.6,28,1.2,.4,6)
        for k in range(14):
            bed('tooth',s*(15+2*k),-10.6,1,1.2,6,7.3)
        # Open gate through the end tower; paired flanks carry transverse orders.
        for t in (-1,1):
            bed(('flank',s,t),38*s,-18+t*5.5,8,5,.4,10)
            for k in range(4):
                bed('tooth',s*(35+2*k),-18+t*7.4,1,1.2,10,11.4)
        for k in range(8):
            c.arch('window_arch','z',z-18,s*(34.5+k),3,6.5,.5,f'port.gate.{s}.{k}',1)
        bed('roof',38*s,-18,8,6,10,10.4,'roof')
        for k in range(6):
            x = s*(15.5+3.2*k)
            for i in range(5):
                bed(('cargo',s,k,i),x,-22+i*.45,2.6,.41,.4,2.2,'floor',ivory)
            bar('bollard',(x,.4,-25),(x,1.4,-25),.25)
            bar('horn',(x-.55,1.3,-25),(x+.55,1.3,-25),.15)

    for j in range(2):
        y,v = .4+4*j,-36-16*j
        h = y+2.15
        if j:
            bed('wall',0,v+3.6,4,12.8,0,y-.4)
        bed('invert',0,v+3.6,4,12.8,y-.4,y)
        bed(('pool',j),0,v+3.6,3,12.8,y,y+.25,'floor',WATER)
        bed('weir',0,v-4.6,4,2.8,0,y+4)
        bed(('feed',j),0,v-4.6,3,2.8,y+4,y+4.25,'floor',WATER)
        bed(('fall',j),0,v-3.05,3,.5,y+.25,y+4.25,'floor',WATER)
        bed(('jet',j),0,v-2.15,3,1.3,y+3.95,y+4.25,'floor',WATER)
        bar(('axle',j),(-8,h,v),(8,h,v),.2)
        wheel(bar,j,h,v)
        for s in (-1,1):
            if j:
                for x in range(3,14,2):
                    bed('web',s*x,v+2,1,16,0,y-.4)
            bed(('shop',j,s),8*s,v+2,12,16,y-.4,y,'floor')
            bed('curtain',13.5*s,v+2,1,16,y,y+5)
            for k in range(8):
                bed('tooth',13.5*s,v+9-2*k,1,1,y+5,y+6)
            for x in (2.6,5.25,7.9):
                bed(('bearing',j,s,x),s*x,v,.65,1,y,h)
            for k in range(2):
                # Opposed throws, equal four-metre rods, horizontal slider guides.
                tag = j,s,k
                x = s*(3.9+2.65*k)
                a = pi*(k+.25+.5*j)
                dy,dv = .7*cos(a),.7*sin(a)
                pin = x,h+dy,v+dv
                slider = v+dv+(16-dy**2)**.5
                bar(('throw',*tag),(x,h,v),pin,.18)
                bar(('rod',*tag),pin,(x,h,slider),.11,iron)
                bed(('block',*tag),x,v+5.7,1.56,2.3,y,y+1.55,'floor',ivory)
                for t in (-1,1):
                    bar(('cross',*tag,t),(x-.95,h,slider+1.7+t*1.7),
                        (x+.95,h,slider+1.7+t*1.7),.1)
                    for q in (5,6.4):
                        bed('guide',x+t*.99,v+q,.28,.42,y,h-.11)
                for i in range(-2,3):
                    u = x+i*.45
                    bed(('blade',*tag,i),u,slider+1.7,.065,3.4,y+1.55,h,'cornice',iron)
    for s in (-1,1):
        for j in range(3):
            y,v = .4+4*j,-28-16*j
            for k in range(20):
                bed(('step',s,j,k),11*s,v-.15-.3*k,4,.3,y,y+.2*(k+1),'floor')
            if j<2:
                bed(('landing',s,j),11*s,v-10,4,8,y,y+4)
        bed('rock',11*s,-62,4,8,0,8.4)
        bed('watch',13.5*s,-66,1,16,0,14)
        bed('base',11.25*s,-70,3.5,8,0,12)
    # High conduit pierces the auction undercroft and crosses four open spans.
    for x in (-9,-3,3,9):
        bed('spring',x,-70,1,8,0,9)
    for x in (-6,0,6):
        for k in range(8):
            c.arch('window_arch','x',x,z-66.5-k,2.5,9,.5,f'port.shop.{x}.{k}',1)
    for k in range(5):
        bed(('pier',k),0,-58.5-8*k,4,1,0,4)
        if k<4:
            for i in range(4):
                c.arch('window_arch','z',z-62.5-8*k,i-1.5,3.5,4,.5,f'port.race.{k}.{i}',1)
    bed('invert',0,-74.5,4,33,8,8.4)
    bed(('water',),0,-74.5,3,33,8.4,8.65,'floor',WATER)
    for s in (-1,1):
        bed('lip',1.75*s,-74.5,.5,33,8.4,9)
    bed('deck',0,-70,26,8,12,12.4,'floor')
    bed('rail',0,-73.7,26,.6,12.4,13.6)
    for i,x in enumerate((-8,0,8)):
        station(c,x,z-70,12.4,i)
        for s in (-1,1):
            bed(('dais',i,s),x,-70+s*1.85,4,1,12.4,13.1)
            for k in range(7):
                u = x-1.65+.55*k
                bar(('sample',i,s,k),(u,13.1,-70+s*1.85),(u,14.55,-70+s*1.85),
                    .23,[ivory,(144,58,53,255),(62,115,99,255)][(i+k)%3])


def route():
    for x in np.arange(-41,41.1,.5):
        yield x,-18,.4
    for x in np.arange(-12,12.1,.5):
        yield x,-70,12.4
    for s in (-1,1):
        for j in range(3):
            y,v = .4+4*j,-28-16*j
            for d in np.arange(-10,0,.5):
                yield s*12,v-d,y
            for k in range(20):
                yield s*12,v-.15-.3*k,y+.2*(k+1)
            if j<2:
                for x in np.arange(3,12,.5):
                    yield s*x,v+1,y
        for d in np.arange(66.25,70,.5):
            yield s*12,-d,12.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())


def required():
    yield 'water',
    for k in range(5):
        yield 'pier',k
    for s in (-1,1):
        for t in (-1,1):
            yield 'flank',s,t
        for k in range(6):
            for i in range(5):
                yield 'cargo',s,k,i
        for j in range(3):
            yield 'dais',j,s
            for k in range(7):
                yield 'sample',j,s,k
            for k in range(20):
                yield 'step',s,j,k
    for j in range(2):
        for key in ('pool','fall','jet','feed','axle'):
            yield key,j
        for k in range(24):
            for q in range(3):
                yield 'bucket',j,k,q
            for s in (-1,1):
                yield 'rim',j,k,s
                if not k%3:
                    yield 'spoke',j,k,s
        for s in (-1,1):
            yield 'landing',s,j
            yield 'shop',j,s
            for x in (2.6,5.25,7.9):
                yield 'bearing',j,s,x
            for k in range(2):
                for key in ('throw','rod','block'):
                    yield key,j,s,k
                for t in (-1,1):
                    yield 'cross',j,s,k,t
                for i in range(-2,3):
                    yield 'blade',j,s,k,i


def intact(parts):
    tags,keys = set(),set()
    caps = [0]*3
    for p in parts:
        d = p.parameters
        tag = d.get('marble')
        if tag:
            tags.add(tuple(tag))
        if d.get('sinai')=='cap':
            caps[d['station']] += 1
        if d.get('keystone') and str(d.get('opening_id')).startswith(('sinai.','port.')):
            keys.add(d['opening_id'])
    return caps==[288]*3 and len(keys)==68 and tags.issuperset(required())
