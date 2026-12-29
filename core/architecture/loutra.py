"""Loutra — three thermal terraces rising to the imperial steam drum."""
from collections import Counter
from copy import copy
from math import pi, cos, sin
import numpy as np
from .historic import sector_mesh
from .stone_routes import blocked


WATER = (39, 151, 162, 255)


def loutra(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,d,w,l,a,b,role='pier'):
        first = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z-d),(w,b-a,l),thermal=tag)
        if tag == 'water':
            for p in c.placements[first:]:
                p.material = WATER

    def arc(tag,x,d,r,R,q,dq,h,H,top=None,role='partition'):
        t = r if top is None else top
        m = sector_mesh(x,z-d,r,R,q,q+dq,h,H,t,t+R-r)
        c.mesh(role,m,thermal=tag,course=round((h-c.y_f)/c.pitch))

    bed('entry',0,2,10,4,0,.4,'floor')
    for j in range(3):
        d,h = 20+26*j,3.4+3*j
        for i in range(15):
            bed(('step',j,i),0,d-15.8+i*.4,8,.4,0,h-2.8+.2*i,'floor')
        for s in (-1,1):
            for i in range(6):
                bed('cheek',s*4.5,d-15.5+i,1,1,0,h-1.4+.5*i)
            bed('parapet',s*11.5,d,1,20,h,h+1.2)
            for i in range(10):
                bed('merlon',s*11.5,d-9+2*i,1,1,h+1.2,h+2.2)
        # Fire passages beneath individual two-metre suspended floor tables.
        for x in range(-11,12,2):
            for v in range(-9,10,2):
                bed('base',x,d+v,1.3,1.3,0,h-3)
                for k in range(6):
                    w = 1.45 if k in (0,5) else .72
                    c.add('pier',(x,h-2.8+.4*k,z-d-v),(w,.4,w),thermal=('pila',j,x,v,k))
                bed(('table',j,x,v),x,d+v,2,2,h-.6,h,'floor')

    for s in (-1,1):
        # Cold basins: straight entry steps close the chord of each half disc.
        for i in range(4):
            bed('lip',s*(3.25+.5*i),20,.5,8,3.4,3.65+.25*i,'floor')
        for i in range(24):
            q = (i-12)*pi/24+(pi if s<0 else 0)
            for r in range(4):
                arc(('pool',s,i,r),5*s,20,max(.01,r),r+1,q,pi/24,3.4,4.2,role='floor')
                c.placements[-1].material = WATER
            for k in range(13):
                if 6<=k<11 and i%4==2:
                    continue
                arc('apse',5*s,20,4,4.75,q,pi/24,3.4+k*.4,3.8+k*.4,
                    role='cornice' if k in (2,12) else 'partition')
            for k in range(12):
                a,b = k*pi/25,(k+1)*pi/25
                r = 4*cos(a)
                arc(('conch',s,k,i),5*s,20,r,r+.75,q,pi/24,8.6+4*sin(a),
                    8.6+4*sin(b),4*cos(b),'roof' if i%4 else 'cornice')
        # Tepid benches beneath parallel colonnades.
        for x in (3,9):
            for i in range(5):
                bed('column',s*x,38+4*i,1,1,6.4,10.4)
                if i<4:
                    c.arch('window_arch','z',z-40-4*i,s*x,1.5,10.4,.5,f'loutra.row.{s}.{x}.{i}',1)
            bed('frieze',s*x,46,1,17,12.4,12.9,'cornice')
        for i in range(5):
            c.arch('window_arch','x',6*s,z-38-4*i,2.5,10.4,.5,f'loutra.tie.{s}.{i}',1)
        for i in range(4):
            bed(('couch',s,i),6*s,40+4*i,3,1.4,6.4,7.1,'cornice')
        for t in (-1,1):
            bed('buttress',5*s,72+5*t,1,1,9.4,14.4)
        for axis,u,v in [('x',0,z-72+5*s),('z',z-72,5*s)]:
            c.arch('window_arch',axis,u,v,4.5,14.4,.5,f'loutra.dome.{axis}.{s}',1)

    fan = copy(c)
    fan.a,fan.r,fan.ys,fan.y_db,fan.rays = 5,4.5,5,10,12
    def stone(role,mesh,host,course,corner):
        c.stone('vault',mesh.apply_translation([0,9.4,z-72]),host,course,thermal=('fan',corner))
    fan.stone = stone
    fan.pendentives()
    for i in range(48):
        q = i*pi/24
        for k in range(8):
            if 1<=k<=6 and i%4==1:
                continue
            arc('drum',0,72,4.5,5.25,q,pi/24,19.4+.4*k,19.8+.4*k,
                role='cornice' if k in (0,7) else 'partition')
        for k in range(15):
            a,b = k*pi/32,(k+1)*pi/32
            r = 4.5*cos(a)
            arc(('shell',k,i),0,72,r,r+.65,q,pi/24,22.6+4.5*sin(a),
                22.6+4.5*sin(b),4.5*cos(b),'roof' if i%4 else 'cornice')
        arc('vent',0,72,4.5*cos(b),4.5*cos(b)+.65,q,pi/24,22.6+4.5*sin(b),27.6,role='cornice')

    # Header channel between two crenellated water towers.
    for i in range(-5,6):
        x = 9*i+4.5
        bed(('leg',i),x,80,1,3,9.4 if abs(x)<12 else 0,14)
        for v in (-1,0,1):
            c.arch('window_arch','x',9*i,z-80-v,4,14,.5,f'loutra.feed.{i}.{v}',1)
    bed(('leg',-6),-49.5,80,1,3,0,14)
    bed('channel',0,80,100,3,18.5,19)
    bed('water',0,80,100,2,19,19.4,'floor')
    for s in (-1,1):
        bed('curb',0,80+s*1.25,100,.5,19,19.7)
        for k in range(54):
            for i in range(40):
                if (k>50 and i%2) or (k%13 in (7,8,9) and i%5==2):
                    continue
                arc(('tower',s,k,i),55*s,80,4,5,i*pi/20,pi/20,.45*k,.45*(k+1),
                    role='cornice' if k%13==0 else 'pier')


def route():
    for d in np.arange(.25,4,.5):
        yield 0,-d,.4
    for j in range(3):
        d,h = 20+26*j,3.4+3*j
        for i in range(15):
            yield 0,-d+15.8-.4*i,h-2.8+.2*i
        for v in np.arange(-9.75,10,.5):
            yield 0,-d-v,h
        for s in (-1,1):
            if not j:
                for i in range(4):
                    yield s*(3.25+.5*i),-d,3.65+.25*i
            for x in np.arange(.25,(3,10,9)[j],.5):
                yield s*x,-d+(1 if j==1 else 0),h


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())


def signature(p):
    d = p.parameters
    if d.get('keystone') and str(d.get('opening_id')).startswith('loutra.'):
        return d['opening_id']
    return d.get('thermal')


def required():
    yield from ('channel','water','entry','vent','drum')
    for j in range(3):
        for i in range(15):
            yield 'step',j,i
        for x in range(-11,12,2):
            for v in range(-9,10,2):
                yield 'table',j,x,v
                for k in range(6):
                    yield 'pila',j,x,v,k
    for s in (-1,1):
        for t in (-1,1):
            yield 'fan',f'{s:+d}{t:+d}'
        for i in range(24):
            for r in range(4):
                yield 'pool',s,i,r
            for k in range(12):
                yield 'conch',s,k,i
    for i in range(48):
        for k in range(15):
            yield 'shell',k,i
    for i in range(-6,6):
        yield 'leg',i


def intact(parts):
    counts = Counter(map(signature,parts))
    return (sum(isinstance(k,str) and k.startswith('loutra.') for k in counts)==63
            and all(counts[k] for k in required()))
