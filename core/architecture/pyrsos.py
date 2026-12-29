"""Pyrsos — a helical fire road above the harbour settling tanks."""
from collections import Counter
from copy import copy
from math import pi, cos, sin
import numpy as np
from .historic import sector_mesh
from .stone_routes import blocked
from .loutra import WATER


TURN = 64
DQ = 2*pi/TURN


def pyrsos(c):
    front = c.z0-c.narthex-c.outer
    z = front-54

    def bed(tag,x,d,w,l,a,b,role='pier'):
        first = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,front-d),(w,b-a,l),torch=tag)
        if tag in ('flow','pool'):
            for p in c.placements[first:]:
                p.material = WATER

    # The central clear span straddles the road. Every second upper leg
    # bears over a lower key, on a continuous load-distributing course.
    bed('road',0,21.5,8,43,0,.4,'floor')
    for tier,n,base,spring in [(0,9,0,6),(1,18,12.5,16.5)]:
        pitch = 108/n
        for i in range(n+1):
            x = pitch*i-54
            bed(('leg',tier,i),x,22,1,4,base,spring)
            if i<n:
                for lane in range(4):
                    c.arch('window_arch','x',x+pitch/2,front-20.5-lane,pitch/2-.5,
                           spring,.5,f'pyrsos.{tier}.{i}.{lane}',1)
        h = spring+pitch/2
        bed(('bond',tier),0,22,109,4,h,h+.5,'cornice')
    bed('flow',0,22,109,3,20,20.5,'floor')
    for s in (-1,1):
        bed('curb',0,22+1.75*s,109,.5,20,20.9)
        for k in range(52):
            for i in range(36):
                if k>=49 and i%2 or k%12 in (5,6,7) and i%6==1:
                    continue
                m = sector_mesh(59*s,front-22,3.5,4.5,i*pi/18,(i+1)*pi/18,.5*k,.5*k+.5)
                c.mesh('pier' if k%12 else 'cornice',m,torch=('fort',s,k,i),course=k)
        for j,d in enumerate((6,15,29,38)):
            h = 1+j
            x = 18*s
            if j:
                for u in range(-11,12,2):
                    for v in (-3,0,3):
                        bed('base',x+u,d+v,1,1,0,h-1)
            bed(('tank',s,j),x,d,24,9,h-1,h-.7)
            bed('pool',x,d,22,7,h-.7,h,'floor')
            for t in (-1,1):
                bed('rim',x+11.5*t,d,1,9,h-.7,h+.5)
                bed('sill',x,d+4*t,22,1,h-.7,h+.5,'cornice')

    def arc(tag,i,r,R,h,H,role='pier',top=None,rise=0):
        a = pi/2+i*DQ
        t = r if top is None else top
        m = sector_mesh(0,z,r,R,a,a+DQ,h,H,t,R if tag[0]=='corbel' else t+R-r)
        if rise:
            # Each radial joint shares its end elevation with the next stone.
            m.vertices[:,1] += np.tile(np.repeat([0,rise/2,rise],2),2)
        c.mesh(role,m,torch=tag,course=round(h/c.pitch))

    for i in range(TURN):
        for k in range(48):
            if k%12 in (6,7,8) and i%8==4:
                continue
            arc(('shaft',k,i),i,6.5,8,.5*k,.5*k+.5,'cornice' if k%12==0 else 'pier')
        # Corbel the hollow shaft shut under the signal floor.
        for k in range(16):
            r = 6.1-.38*k
            joints = np.linspace(r,6.5,2+k//5)
            for j,(a,b) in enumerate(zip(joints,joints[1:])):
                arc(('corbel',k,i,j),i,a,b,16+k*.5,16.5+k*.5,top=a if j else a-.38)
        for k in range(8):
            arc(('deck',k,i),i,max(.01,k),k+1,24,24.4,'floor')
    for i in range(4*TURN+3):
        h = .4+min(i,4*TURN)*6/TURN
        rise = 6/TURN if i<4*TURN else 0
        arc(('ramp',i),i,8,11,h-.4,h,'floor',rise=rise)
        if i>=3:
            arc(('guard',i),i,10.6,11,h,h+1,'cornice',rise=rise)

    for s in (-1,1):
        for t in (-1,1):
            bed('pier',5*s,54+5*t,1,1,24.4,29.4)
        for axis,u,v in [('x',0,z+5*s),('z',z,5*s)]:
            c.arch('window_arch',axis,u,v,4.5,29.4,.5,f'pyrsos.signal.{axis}.{s}',1)
    fan = copy(c)
    fan.a,fan.r,fan.ys,fan.y_db,fan.rays = 5,4.5,5,10,12
    def stone(role,mesh,host,course,corner):
        c.stone('vault',mesh.apply_translation([0,24.4,z]),host,course,torch=('fan',corner))
    fan.stone = stone
    fan.pendentives()
    for i in range(TURN):
        for k in range(8):
            if k in range(1,7) and i%4 in (1,2):
                continue
            arc('lantern',i,4.5,5.25,34.4+.4*k,34.8+.4*k,'cornice' if k in (0,7) else 'pier')
        for k in range(14):
            a,b = k*pi/32,(k+1)*pi/32
            r = 4.5*cos(a)
            arc(('cap',k,i),i,r,r+.65,37.6+4.5*sin(a),37.6+4.5*sin(b),
                'roof' if i%4 else 'cornice',4.5*cos(b))
        r = 4.5*cos(b)
        arc('flue',i,r,r+.65,37.6+4.5*sin(b),43,'cornice')
        arc('hearth',i,.01,1.4,24.4,25.4)
        arc('bowl',i,1,1.4,25.4,26.3,'cornice',1.7)
        arc('coal',i,.01,1.25,25.4,25.8)
        c.placements[-1].material = (255,104,21,255)


def route():
    for d in np.arange(.25,43,.5):
        yield -.46,-d,.4
    for i in range(4*TURN):
        q = pi/2+(i+.5)*DQ
        for r in (8.6,9.5,10.2):
            yield r*cos(q),r*sin(q)-54,.4+(i+.5)*6/TURN
    for v in np.arange(9.5,2,-.5):
        yield -.46,v-54,24.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())


def signature(p):
    d = p.parameters
    if d.get('keystone') and str(d.get('opening_id')).startswith('pyrsos.'):
        return d['opening_id']
    return d.get('torch')


def required():
    yield from ('flow','road','coal','flue','pool','lantern')
    for tier,n in enumerate((9,18)):
        yield 'bond',tier
        for i in range(n+1):
            yield 'leg',tier,i
    for s in (-1,1):
        for t in (-1,1):
            yield 'fan',f'{s:+d}{t:+d}'
        for j in range(4):
            yield 'tank',s,j
    for i in range(4*TURN+3):
        yield 'ramp',i
        if i>=3:
            yield 'guard',i
    for i in range(TURN):
        for k in range(16):
            for j in range(1+k//5):
                yield 'corbel',k,i,j
        for tag,n in [('deck',8),('cap',14)]:
            for k in range(n):
                yield tag,k,i


def intact(parts):
    counts = Counter(map(signature,parts))
    return (sum(isinstance(k,str) and k.startswith('pyrsos.') for k in counts)==112
            and all(counts[k] for k in required()))
