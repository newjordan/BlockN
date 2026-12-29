"""Pege — the three skins of the spring sanctuary and its furnace stair."""
from math import cos, sin, pi, ceil
import numpy as np
from trimesh.creation import cylinder
from .historic import sector_mesh
from .gnapheion import WATER, BRONZE
from .stone_routes import blocked

DATUM = 12
FLOOR = -5.6


def pege(c):
    z = c.z0-c.narthex-c.outer-2

    def bed(key,x,d,w,l,a,b,role='pier',color=None):
        first = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z-d),(w,b-a,l),springwork=key)
        if color:
            for p in c.placements[first:]:
                p.material = color

    def arc(key,x,d,n,N,r,R,a,b,t=None,role='partition',color=None):
        t = r if t is None else t
        m = sector_mesh(x,z-d,r,R,2*pi*n/N,2*pi*(n+1)/N,a,b,t,t+R-r)
        c.mesh(role,m,springwork=key,course=round(a/c.pitch))
        if color:
            c.placements[-1].material = color

    bed("landing",0,-1,6,2,0,.4,"floor")
    end = c.z1+c.rb-z+1
    for v in np.linspace(.5,end,ceil(end/4)+1):
        bed('bank',0,-v,c.W+2*c.choir_radius,1,-DATUM,0)
    for j in range(3):
        d,h = 12*j,-1.6-2*j
        for i in range(10):
            bed(('step',j,i),0,d+.2+.4*i,6,.4,h-2,h+1.8-.2*i,'floor')
        for v in (1,3,5,7,9,11):
            bed('foot',0,d+v,18,1,-DATUM,h-2.4)
        bed('sole',0,d+6,18,12,h-2.4,h-2)
        # Staggered brick pilae support a tiled suspensura, open to the furnace throats.
        for x in range(-8,9):
            for v in range(4,12):
                for k in range(5):
                    w = .68 if k in (0,4) else .38
                    bed(('pila',j,x,v,k),x,d+v+.5,w,w,h-2+.32*k,h-1.68+.32*k)
        bed(('table',j),0,d+8,17,8,h-.4,h,'floor')
        for s in (-1,1):
            x = 6*s
            bed('kiln',x,d+2,6,4,h-2,h-.4)
            bed('hearth',x,d+2,3.6,3.6,h-.4,h,'cornice')
            for n in range(24):
                for k,(r,t) in enumerate(((1,1.5),(1.5,1.7),(1.7,1.7),(1.7,1.4),(1.4,.5))):
                    arc(('boiler',j,s,k,n),x,d+2,n,24,r,r+.14,h-.4+.7*k,h+.3+.7*k,t,'cornice',BRONZE)
                for a,b in ((3.1,5.6),(5.6,8)):
                    arc('stack',x,d+2,n,24,.5,.64,h+a,h+b,role='cornice',color=BRONZE)
            for u in (0,1):
                v = d+4.5+6*u
                bed(('post',j,s,u),8*s,v,1,1,h,h+4)
                if s==1:
                    c.arch('window_arch','x',0,z-v,7.5,h+4,.5,f'pege.cross.{j}.{u}',1)
            c.arch('window_arch','z',z-d-7.5,8*s,2.5,h+4,.5,f'pege.side.{j}.{s}',1)
            bed('seat',6*s,d+8,1.5,6,h,h+.6,'cornice')
            # A bronze downpipe returns from each kettle into the hot-air void.
            for k,(a,b) in enumerate([((x,h+1,z-d-3.6),(x,h+1,z-d-4.98)),
                                       ((x,h+1,z-d-4.98),(x,h-1,z-d-4.98))]):
                c.mesh('cornice',cylinder(.16,segment=[a,b],sections=12),springwork=('pipe',j,s,k))
                c.placements[-1].material = BRONZE

    # Square spring well left clear through every foundation course.
    h = FLOOR
    for s in (-1,1):
        for x,v,w,l in [(7*s,48,10,24),(0,48+7*s,4,10)]:
            bed('stylobate',x,v,w,l,-DATUM,h-.4)
            bed('marble',x,v,w,l,h-.4,h,'floor')
    bed('spring',0,48,4,4,-DATUM,h,'floor',WATER)
    for i in range(64):
        arc(('curb',i),0,48,i,64,3,3.5,h,h+.65,role='cornice')
        arc('pool',0,48,i,64,.01,3,h,h+.5,color=WATER)
        # Three independent pressure rings; aligned doors and offset clerestory slits.
        for j in range(3):
            r = 8+j
            for k in range(22):
                if (i%32 in range(14,18) and k<8) or (i%4==j and 13<=k<20):
                    continue
                arc(('drum',j,k,i),0,48,i,64,r,r+.48,h+.5*k,h+.5*k+.5,
                    role='cornice' if k in (0,8,12,20,21) else 'partition')
            for k in range(20):
                a,b = k*pi/44,(k+1)*pi/44
                arc(('skin',j,k,i),0,48,i,64,r*cos(a),r*cos(a)+.48,
                    h+11+r*sin(a),h+11+r*sin(b),r*cos(b),'cornice' if i%8==0 else 'roof')
            t = r*cos(b)
            arc(('oculus',j,i),0,48,i,64,t,t+.48,h+11+r*sin(b),h+11.4+r*sin(b),role='cornice')

    # Spring guard: crenellated hollow turrets bookend a double-depth water arcade.
    for i in range(-6,7):
        bed(('leg',i),5*i,63,1,2,-DATUM,-1)
        if i<6:
            for lane in (62.5,63.5):
                c.arch('window_arch','x',5*i+2.5,z-lane,2,-1,.5,f'pege.water.{i}.{lane}',1)
    bed('invert',0,63,61,2,1.5,1.9)
    bed('flow',0,63,61,1,1.9,2.2,'floor',WATER)
    for s in (-1,1):
        bed('lip',0,63+.75*s,61,.5,1.9,2.5)
        for k in range(50):
            for i in range(40):
                if (k>=47 and i%2) or (k%12 in (5,6,7) and i%5==2):
                    continue
                arc(('guard',s,k,i),35*s,63,i,40,3.5,4.5,-12+.5*k,-11.5+.5*k,
                    role='cornice' if k%12==0 else 'pier')
    for p in c.placements:
        x,y,v = p.position
        p.position = x,y+DATUM,v


def route():
    for j in range(3):
        for i in range(10):
            yield 0,-12*j-.2-.4*i,.2-2*j-.2*i
        for v in np.arange(4.25,12,.5):
            for x in (-1,0,1):
                yield x,-12*j-v,-1.6-2*j
    for v in np.arange(36.25,43,.5):
        yield 0,-v,FLOOR
        yield 0,v-96,FLOOR
    for a in np.arange(128)*pi/64:
        yield 5*cos(a),-48+5*sin(a),FLOOR


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],((x,v,y+DATUM) for x,v,y in route()))


def signature(p):
    d = p.parameters
    if d.get('keystone') and str(d.get('opening_id')).startswith('pege.'):
        return d['opening_id']
    return d.get('springwork')


def required():
    yield from ('spring','pool','flow','invert')
    for i in range(-6,7):
        yield 'leg',i
    for j in range(3):
        yield 'table',j
        for i in range(10):
            yield 'step',j,i
        for x in range(-8,9):
            for v in range(4,12):
                for k in range(5):
                    yield 'pila',j,x,v,k
        for i in range(64):
            yield 'oculus',j,i
            for k in range(20):
                yield 'skin',j,k,i
        for s in (-1,1):
            for k in range(2):
                yield 'pipe',j,s,k
            for k in range(5):
                for i in range(24):
                    yield 'boiler',j,s,k,i


def intact(parts):
    keys = set(map(signature,parts))
    return (sum(isinstance(k,str) and k.startswith('pege.') for k in keys)==36
            and keys.issuperset(required()))
