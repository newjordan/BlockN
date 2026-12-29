"""Gnapheion: descending fulling batteries under the wool merchants' bridge."""
from math import pi, sin, cos
import numpy as np
from trimesh.creation import cylinder
from .sinai import station
from .stone_routes import blocked


WATER = (47,146,164,255)
BRONZE = (186,109,45,255)


def wheel(bar,j,h,v):
    for k in range(24):
        a,b = k*pi/12,(k+1)*pi/12
        def rim(x,t,r=2):
            return x,h+r*cos(t),v+r*sin(t)
        for s in (-1,1):
            bar(('rim',j,k,s),rim(s,a),rim(s,b),.105)
            if k%3==0:
                bar(('spoke',j,k,s),(s,h,v),rim(s,a),.1)
        for q in range(3):
            bar(('bucket',j,k,q),rim(-1.2,a,1.8+q*.16),rim(1.2,a,1.8+q*.16),.1)


def gnapheion(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,v,w,d,a,b,role='pier',color=None):
        start = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),fuller=tag)
        if color:
            for p in c.placements[start:]:
                p.material = color

    def bar(tag,a,b,r,color=BRONZE):
        n = int(np.ceil(np.linalg.norm(np.subtract(a,b))/3))
        points = np.linspace(a,b,n+1)+[0,0,z]
        for start,end in zip(points,points[1:]):
            m = cylinder(r,segment=[start,end],sections=12)
            c.mesh('cornice',m,fuller=tag)
            c.placements[-1].material = color

    bed('court',0,-5,28,10,0,.4,'floor')
    for j in range(3):
        y,v = .4+4*j,-17-16*j
        # Tailwater extends to the next fall. Transverse walls carry the trough.
        for k in range(11):
            if y>.4:
                bed('web',0,v+6.5-k,4,.55,0,y-.4)
        bed('invert',0,v+1.5,4,11,y-.4,y,'floor')
        bed(('pool',j),0,v+1.5,3,11,y,y+.25,'floor',WATER)
        bed('weir',0,v-6.5,4,5,0,y+4)
        bed(('feed',j),0,v-6.5,3,5,y+4,y+4.25,'floor',WATER)
        bed(('fall',j),0,v-3.86,2.8,.28,y+.25,y+4.25,'floor',WATER)
        h = y+2.15
        bar(('shaft',j),(-9,h,v),(9,h,v),.24)
        wheel(bar,j,h,v)
        for s in (-1,1):
            # Shop floors span longitudinal foundation walls.
            if j:
                for x in (2.5,5.5,8.5,11.5,13.5):
                    bed('foundation',s*x,v-1,1,16,0,y-.4)
            bed(('shop',j,s),8*s,v-1,12,16,y-.4,y,'floor')
            bed('lip',1.75*s,v+1.5,.5,11,y,y+.85)
            bed('lip',1.75*s,v-6.5,.5,5,y+4,y+4.85)
            for x in (2.5,8.5):
                bed(('bearing',j,s,x),x*s,v,1,1.5,y,h)
                bed('cap',x*s,v,1.2,1.7,h+.2,h+.6,'cornice')
            bar(('pivot',j,s),(s*3,h+.9,v-3),(s*8,h+.9,v-3),.17)
            for x in (3,8):
                bed('post',s*x,v-3,.48,.7,y,h+.9)
            for i in range(4):
                x = s*(3.7+i*1.2)
                a = i*pi/2
                tag = j,s,i
                bar(('cam',*tag),(x,h,v),(x,h+.78*cos(a),v+.78*sin(a)),.15)
                lift = .51*(1-cos(a))
                bar(('lever',*tag),(x,h+.9-lift,v+.55),(x,h+.9+lift,v-6.55),.15)
                bar(('mallet',*tag),(x,y+1+lift,v-6),(x,h+1.05+lift,v-6),.41)
                bed(('fleece',*tag),x,v-6,1,1.7,y,y+1,'floor',(242,217,164,255))
            for t in (-1,1):
                bed('vat',s*5.5,v-6+t*1.05,5.6,.4,y,y+1.3)
            # Battlement overlooking each flight.
            bed('curtain',13.5*s,v-1,1,16,y,y+5.2)
            for k in range(8):
                bed('tooth',13.5*s,v+6-2*k,1,1,y+5.2,y+6.4)
    for s in (-1,1):
        for j in range(4):
            y = .4+4*j
            for k in range(20):
                bed(('rise',j,s,k),11*s,-12.15-16*j-.3*k,4,.3,y,y+.2+.2*k,'floor')
            if j<3:
                bed(('landing',j,s),11*s,-22-16*j,4,8,y,y+4)
        bed('abutment',11*s,-62,4,8,0,12.4)
        bed('landing',11.25*s,-70,3.5,8,0,16)
        bed('watch',14*s,-66,2,16,0,21)
        for k in range(4):
            bed('tooth',14*s,-59-2*k,2,1,21,22.4)
    # The high race emerges from the central barrel beneath the trading floor.
    bed('head',0,-66,4,16,0,12.4)
    bed('source',0,-66,3,16,12.4,12.65,'floor',WATER)
    for x in (-6,0,6):
        for k in range(8):
            c.arch('window_arch','x',x,z-66.5-k,2.5,13,.5,f'gnapheion.{x}.{k}',1)
    for x in (-9,-3,3,9):
        bed('spring',x,-70,1,8,0,13)
    bed('deck',0,-70,26,8,16,16.4,'floor')
    bed('parapet',0,-73.7,26,.6,16.4,17.6)
    for i,x in enumerate((-8,0,8)):
        station(c,x,z-70,16.4,i)
        for s in (-1,1):
            for k in range(6):
                for q in range(3):
                    bar(('bolt',i,s,k,q),(x-1.8+.7*k,16.7+.59*q,-70+1.25*s),
                        (x-1.8+.7*k,16.7+.59*q,-70+2.25*s),.3,
                        [(137,44,54,255),BRONZE,(46,104,124,255)][(q+k)%3])


def required():
    for j in range(3):
        for name in ('pool','fall','feed','shaft'):
            yield name,j
        for k in range(24):
            for q in range(3):
                yield 'bucket',j,k,q
            for s in (-1,1):
                yield 'rim',j,k,s
                if k%3==0:
                    yield 'spoke',j,k,s
        for s in (-1,1):
            yield 'landing',j,s
            yield 'pivot',j,s
            yield 'shop',j,s
            for x in (2.5,8.5):
                yield 'bearing',j,s,x
            for i in range(4):
                for name in ('cam','lever','mallet','fleece'):
                    yield name,j,s,i
            for k in range(6):
                for q in range(3):
                    yield 'bolt',j,s,k,q
    for j in range(4):
        for s in (-1,1):
            for k in range(20):
                yield 'rise',j,s,k


def intact(parts):
    tags, keys = set(), set()
    caps = [0]*3
    for p in parts:
        d = p.parameters
        if 'fuller' in d:
            tags.add(tuple(d['fuller']) if isinstance(d['fuller'],list) else d['fuller'])
        if d.get('sinai')=='cap':
            caps[d['station']] += 1
        if d.get('keystone') and str(d.get('opening_id')).startswith(('sinai.','gnapheion.')):
            keys.add(d['opening_id'])
    return caps==[288]*3 and len(keys)==36 and tags.issuperset(required())


def route():
    for x in np.arange(-12,12.1,.5):
        yield x,-8,.4
        yield x,-70,16.4
    for s in (-1,1):
        for j in range(4):
            for k in range(20):
                yield s*12,-12.15-j*16-.3*k,.6+j*4+.2*k
            for v in np.arange(18.25,28 if j<3 else 22,.5):
                yield s*12,-v-j*16,4.4+j*4
            if j<3:
                for x in np.arange(3,12,.5):
                    yield s*x,-11-j*16,.4+j*4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())
