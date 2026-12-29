"""Metaxa — a silk basilica carried on three stone gorge spans."""
from collections import Counter
from copy import copy
from math import cos, sin, pi, ceil, dist
import numpy as np
from trimesh.creation import cylinder
from .gnapheion import wheel, BRONZE, WATER
from .historic import sector_mesh
from .stone_routes import blocked


DATUM = 12
DYES = ((158,32,64,255),(55,67,153,255),(234,158,34,255))


def metaxa(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,d,w,l,a,b,role='pier',color=None):
        start = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z-d),(w,b-a,l),silk=tag)
        if color:
            for p in c.placements[start:]:
                p.material = color

    def bar(tag,a,b,r,color=BRONZE):
        pts = np.linspace(a,b,1+ceil(dist(a,b)/3))+[0,0,z]
        for i,(u,v) in enumerate(zip(pts,pts[1:])):
            c.mesh('cornice',cylinder(r,segment=[u,v],sections=10),silk=(tag,i))
            c.placements[-1].material = color

    bed('threshold',0,2.25,11,4.5,0,.4,'floor')
    bed('deck',0,20,11,31,-.5,.4,'floor')
    for j in range(4):
        d = 5+10*j
        bed(('web',j),0,d,11,1,-12,-5.5)
        for s in (-1,1):
            bed(('post',j,s),5*s,d,1,1,.4,5.4)
        c.arch('window_arch','x',0,z-d,4.5,5.4,.5,f'metaxa.cross.{j}',1)
        if j==3:
            break
        d += 5
        for x in range(-5,6):
            c.arch('window_arch','z',z-d,x,4.5,-5.5,.5,f'metaxa.web.{j}.{x}',1)
        for s in (-1,1):
            c.arch('window_arch','z',z-d,5*s,4.5,5.4,.5,f'metaxa.long.{j}.{s}',1)
            bed('rail',s*5,d,1,9,.4,1.3,'cornice')
            for k in (-2,2):
                # A sloping warp between two transverse rollers.
                x,v = 3*s,k-d
                for t in (-1,1):
                    bed('loom',x+t,-v,.28,.6,.4,3.25)
                for h,u in ((1,-.55),(3,.55)):
                    bar(('roller',j,s,k,h),(x-1.2,h,v+u),(x+1.2,h,v+u),.13)
                    for t in (-1,1):
                        bar('lug',(x+t,h,v),(x+t,h,v+u),.1)
                for n in range(-9,10):
                    a = x+.095*n
                    bar(('warp',j,s,k,n),(a,1,v-.55),(a,3,v+.55),.045,
                        DYES[(j+(n%5==0))%3])
        crown(c,z-d,j)

    # The mill race cuts the east half of the yard, not the processional road.
    bed('yard',-6,43.75,25,16.5,0,.4,'floor')
    bed('shop',14,43.75,9,16.5,0,.4,'floor')
    bed('race',8,43.75,3,16.5,-.3,0)
    bed('tail',8,43.75,3,16.5,0,.18,'floor',WATER)
    wheel(lambda tag,a,b,r: bar(tag,(a[0]+8,*a[1:]),(b[0]+8,*b[1:]),r),0,2.5,-44)
    bar('axle',(5,2.5,-44),(18,2.5,-44),.19)
    for x in (5.5,10.5,17.5):
        bed(('bearing',x),x,44,1,1,.4,2.5)
    for i in range(6):
        x = 11.5+i
        for t in (-1,1):
            bar(('disc',i,t),(x+t*.36,2.5,-44),(x+t*.44,2.5,-44),.91)
        bar(('skein',i),(x-.36,2.5,-44),(x+.36,2.5,-44),.7,DYES[i%3])
    for i in range(-7,9):
        x = 5*i-2.5
        bed(('leg',i),x,47.5,1,2,.4 if abs(x)<19 else -6,2.5)
        if i<8:
            for lane in (47,48):
                c.arch('window_arch','x',x+2.5,z-lane,2,2.5,.5,f'metaxa.aqua.{i}.{lane}',1)
    bed('invert',0,47.5,76,2,5,5.4)
    bed('flow',0,47.5,76,1,5.4,5.7,'floor',WATER)
    bed('lip',0,48.25,76,.5,5.4,6)
    for a,b in [(-38,7),(9,38)]:
        bed('lip',(a+b)/2,46.75,b-a,.5,5.4,6)
    bed('spill',8,46.3,2,1.4,5.2,5.4)
    bed('feed',8,46.3,2,1.4,5.4,5.7,'floor',WATER)
    bed('fall',8,45.5,2,.2,4,5.7,'floor',WATER)
    for s in (-1,1):
        for k in range(42):
            for n in range(36):
                if k>=39 and n%2 or k%10 in (5,6,7) and n%6==2:
                    continue
                m = sector_mesh(42*s,z-47.5,3,4,n*pi/18,(n+1)*pi/18,-6+.5*k,-5.5+.5*k)
                c.mesh('pier' if k%10 else 'cornice',m,silk=('fort',s,k,n),course=k)
    for j in range(3):
        d,h = 52+j*12,-1.6-2*j
        for i in range(10):
            bed(('step',j,i),0,d+.2+.4*i,6,.4,h-.4,h+1.8-.2*i,'floor')
        bed(('walk',j),0,d+8,6,8,h-.4,h,'floor')
        for s in (-1,1):
            x = 8*s
            bed('liner',x,d+8,10,8,h-.4,h)
            bed(('dye',j,s),x,d+8,9,7,h,h+.48,'floor',DYES[(j+s)%3])
            for t in (-1,1):
                bed('sill',x+4.75*t,d+8,.5,8,h,h+.8,'cornice')
                bed('rim',x,d+8+3.75*t,9,.5,h,h+.8)
            for u in (4.5,11.5):
                bed('foot',x,d+u,10,1,-9,h-.4)
        for x in (-2,2):
            bed('spine',x,d+6,1,12,-9,h-.4)


    # Transverse ashlar walls carry both banks down to the gorge datum.
    end = c.z1+c.rb-z+1
    for v in np.linspace(-4,end,ceil((end+4)/4)+1):
        bed('abutment',0,-v,c.W+2*c.choir_radius,1,-DATUM,0)
    for d in (36,39,42,45,48,51):
        for x,w in [(-6,25),(14,9),(8,3)]:
            bed('bank',x,d,w,1,-DATUM,-.3 if x==8 else 0)
    for s in (-1,1):
        bed('shelf',28.5*s,47.5,20,2,-DATUM,-6)
        bed('bastion',42*s,47.5,8,8,-DATUM,-6)
    for d in range(54,89,4):
        bed('terrace',0,d,26,1,-DATUM,-9)
    for p in c.placements:
        x,y,v = p.position
        p.position = (x,y+DATUM,v)


def crown(c,z,j):
    bay = copy(c)
    bay.a,bay.r,bay.ys,bay.y_db,bay.rays = 5,4.5,5,10,12
    def fan(role,mesh,host,course,corner):
        c.stone('vault',mesh.apply_translation([0,.4,z]),host,course,silk=('fan',j,corner))
    bay.stone = fan
    bay.pendentives()
    rows = 6+8*(j==1)
    for i in range(48):
        def ring(tag,r,t,h,H,role):
            mesh = sector_mesh(0,z,r,r+.5,i*pi/24,(i+1)*pi/24,h,H,t,t+.5)
            c.mesh(role,mesh,silk=tag,course=round(h/c.pitch))
        for k in range(rows):
            if k%8 in (1,2,3,4) and i%4==1:
                continue
            ring('drum',4.5,4.5,10.4+.4*k,10.8+.4*k,'cornice' if k%8 in (0,5) else 'partition')
        h = 10.4+.4*rows
        for k in range(15):
            a,b = k*pi/32,(k+1)*pi/32
            ring(('shell',j,k,i),4.5*cos(a),4.5*cos(b),h+4.5*sin(a),h+4.5*sin(b),
                 'roof' if i%4 else 'cornice')
        ring('eye',4.5*cos(b),4.5*cos(b),h+4.5*sin(b),h+4.95,'cornice')


def route():
    for d in np.arange(.25,52,.5):
        for x in (-1,0,1):
            yield x,-d,.4
    for j in range(3):
        for i in range(10):
            yield 0,-52.2-12*j-.4*i,.2-2*j-.2*i
        for v in np.arange(.25,8,.5):
            yield 0,-56-12*j-v,-1.6-2*j


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],((x,v,y+DATUM) for x,v,y in route()))


def signature(p):
    d = p.parameters
    if d.get('keystone') and str(d.get('opening_id')).startswith('metaxa.'):
        return d['opening_id']
    return d.get('silk')


def required():
    yield from ('flow','spill','feed','fall','deck','race','tail')
    for i in range(5):
        yield 'axle',i
    for i in range(6):
        yield ('skein',i),0
    for i in range(24):
        for s in (-1,1):
            yield ('rim',0,i,s),0
        for q in range(3):
            yield ('bucket',0,i,q),0
    for i in range(-7,9):
        yield 'leg',i
    for i in range(4):
        yield 'web',i
    for j in range(3):
        yield 'walk',j
        for i in range(10):
            yield 'step',j,i
        for k in range(15):
            for i in range(48):
                yield 'shell',j,k,i
        for s in (-1,1):
            yield 'dye',j,s
            for t in (-1,1):
                yield 'fan',j,f'{s:+d}{t:+d}'
                for n in range(-9,10):
                    yield ('warp',j,s,2*t,n),0


def intact(parts):
    counts = Counter(map(signature,parts))
    return (sum(isinstance(k,str) and k.startswith('metaxa.') for k in counts)==73
            and all(counts[k] for k in required()))
