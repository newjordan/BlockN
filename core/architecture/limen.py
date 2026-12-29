"""Limen — sailors' hemicycle, naval header tanks and the sea lantern."""
from math import pi, sin, cos, sqrt, ceil
import numpy as np
from .historic import sector_mesh
from .gnapheion import WATER, BRONZE
from .stone_routes import blocked

DATUM = 8
AISLES = (-24,-12,0,12,24)


def limen(c):
    z = c.z0-c.narthex-c.outer-2

    def bed(tag,x,d,w,l,a,b,role='pier',paint=None):
        first = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z-d),(w,b-a,l),naval=tag)
        if paint:
            for p in c.placements[first:]:
                p.material = paint

    def stone(tag,m,h,role='pier',paint=None):
        c.mesh(role,m,naval=tag,course=round(h/c.pitch))
        if paint:
            c.placements[-1].material = paint

    end = c.z1+c.rb-z
    for d in np.linspace(.5,end,ceil(end/4)+1):
        bed('bank',0,-d,c.W+2*c.choir_radius,1,-DATUM,0)
    bed('quay',0,20,6,44,0,.4,'floor')
    for d in range(1,42,4):
        bed('quay foot',0,d,6,1,-DATUM,0)
    # The lower gallery bears two shorter spans per bay of the upper specus.
    for j,n,h,s in [(0,6,-DATUM,0),(1,12,4.5,8)]:
        pitch = 48/n
        for i in range(n+1):
            d = 4+pitch*i
            bed(('leg',j,i),-16,d,3,1,h,s)
            if i<n:
                for lane in range(3):
                    c.arch('window_arch','z',z-d-pitch/2,-17+lane,pitch/2-.5,s,.5,
                           f'limen.span.{j}.{i}.{lane}',1)
        bed(('bond',j),-16,28,3,49,s+pitch/2,s+pitch/2+.5,'cornice')
    bed('canal',-16,28,2,49,10.5,10.9,'floor',WATER)
    bed('lip',-17.25,28,.5,49,10.5,11.3)
    for d,l in [(6.75,6.5),(32.25,40.5)]:
        bed('lip',-14.75,d,.5,l,10.5,11.3)
    bed('spout',-13.75,11,2.5,2,10.5,10.9,'floor',WATER)
    bed('fall',-12.6,11,.2,2,6.4,10.5,'floor',WATER)
    for d in (0,56):
        for k in range(46):
            for i in range(32):
                if (k>=43 and i%2) or (k%10 in (5,6,7) and i%4==1):
                    continue
                a = -8+.5*k
                stone(('fort',d,k,i),sector_mesh(-16,z-d,2.5,3.5,i*pi/16,(i+1)*pi/16,a,a+.5),a,
                      'cornice' if k%10==0 else 'pier')
    # Three spill notches discharge onto successive pools. The outer stair
    # climbs against the flow from the lighthouse quay to the header.
    for j in range(3):
        d,h = 8+10*j,6.4-2*j
        for u in (1,5,9):
            bed('tank footing',-10,d+u,8,1,-8,h-1)
        bed(('tank',j),-10,d+5,8,10,h-1,h-.5)
        bed(('pool',j),-10,d+5,7,9,h-.5,h,'floor',WATER)
        for s in (-1,1):
            bed('rim',-10+s*3.75,d+5,.5,10,h-.5,h+.6)
            for v in (.25,9.75):
                bed('sill',-10+s*2.25,d+v,2.5,.5,h-.5,h+.6)
        if j==0:
            bed('stop',-10,d+.25,2,.5,h-.5,h+.6)
        if j<2:
            bed(('spill',j),-10,d+10,2,1,h-.5,h,'floor',WATER)
            bed(('fall',j),-10,d+10.55,2,.1,h-2,h,'floor',WATER)
        else:
            bed('stop',-10,d+9.75,2,.5,h-.5,h+.6)
        bed(('walk',j),-4.5,d+3,3,6,-8,h,'floor')
        for k in range(10):
            bed(('step',j,k),-4.5,d+6.2+.4*k,3,.4,-8,h-.2*k,'floor')
    bed('landing',-4.5,40,3,4,-8,.4,'floor')
    # Five radial stairs split each rank into six wedges of benches.
    bed('orchestra',6.5,21,7,12,0,.4,'floor')
    for x in (4,7,9):
        bed('stage foot',x,21,1,12,-8,0)
    for i in range(-30,30):
        a,b = i*pi/60,(i+1)*pi/60
        def wedge(tag,r,R,h,H,role='pier'):
            stone(tag,sector_mesh(10,z-21,r,R,a,b,h,H),h,role)
        for r in range(6):
            wedge('stage',max(.001,r),r+1,0,.4,'floor')
            if r%2:
                for k in range(-4,0):
                    wedge('arc foot',r,r+1,2*k,2*k+2)
        for j in range(12):
            r,h = 6+j,.4+.4*j
            for k in range(-4,0):
                wedge('substructure',r,r+1,2*k,2*k+2)
            for k in range(j+1):
                wedge(('rank',j,i,k),r,r+1,.4*k,.4*k+.4)
            if i in AISLES:
                for t in (0,1):
                    wedge(('tread',j,i,t),r+t*.5,r+.5+t*.5,h,h+.2+.2*t,'floor')
            else:
                wedge(('bench',j,i),r,r+1,h,h+.4,'cornice')
        for k in range(12):
            wedge('back',18,19,-8+1.1*k,-8+1.1*(k+1))
        if i%4==0 or i==29:
            for k in range(4):
                wedge('pilaster',18,19,5.2+.95*k,6.15+.95*k)
        wedge(('crown',i),18,19,9,9.5,'cornice')
    # Open square beacon. Spherical haunches are clipped to the arch
    # extrados in plan, converging on the circular lantern bed at y=19.
    bed('beacon base',0,50,16,16,-8,0)
    bed('beacon floor',0,50,16,16,0,.4,'floor')
    for s in (-1,1):
        for t in (-1,1):
            bed(('shaft',s,t),6*s,50+6*t,2,2,.4,14)
            for h in (1,5,9,13):
                bed('collar',6*s,50+6*t,2.5,2.5,h,h+.45,'cornice')
        for lane in range(2):
            f = s*(5.5+lane)
            for axis,u,v in [('x',0,z-50+f),('z',z-50,f)]:
                c.arch('window_arch',axis,u,v,5,14,.6,f'limen.fire.{axis}.{s}.{lane}',1)
    for i in range(64):
        a,b = i*pi/32,(i+1)*pi/32
        def ring(tag,r,R,h,H,role='pier',top=None,color=None):
            stone(tag,sector_mesh(0,z-50,r,R,a,b,h,H,top,None if top is None else top+R-r),h,role,color)
        for k in range(10):
            h = .5*k
            m = sector_mesh(0,z-50,5,6,a,b,14+h,14.5+h)
            for v in m.vertices:
                r = np.hypot(v[0],v[2]-z+50)
                edge = 6*r/max(abs(v[0]),abs(v[2]-z+50))
                radius = edge if r>5.5 else min(edge-.1,sqrt(50-(v[1]-14)**2))
                v[:] = [v[0]*radius/r,v[1],z-50+(v[2]-z+50)*radius/r]
            stone(('sail',i,k),m,14+h,'partition')
        ring(('belt',i),4.8,6.4,19,20,'cornice')
        for k in range(16):
            if 2<=k<14 and i%4 in (1,2):
                continue
            ring(('light',i,k),5,6,20+.5*k,20.5+.5*k,'cornice' if k in (1,14) else 'pier')
        for k in range(18):
            u,v = k*pi/38,(k+1)*pi/38
            r = 5*cos(u)
            ring(('cap',i,k),r,r+1,28+5*sin(u),28+5*sin(v),'roof',5*cos(v))
        ring('finial',.1,1.5,28+5*sin(v),34,'cornice',color=BRONZE)
        ring('hearth',.01,2,.4,2,'cornice')
        for h in range(2,21):
            ring('flue',.7,1,h,h+1,'partition')
        ring('bowl',.01,1,21,22,'cornice',.9,BRONZE)
        ring('bowl',.01,1.9,22,23,'cornice',.9,BRONZE)
        for h in (23,25):
            ring('flame',.01,2,h,h+2,'cornice',color=(255,154,37,255))
    for p in c.placements:
        x,y,v = p.position
        p.position = x,y+DATUM,v


def route():
    for d in np.arange(.25,57,.5):
        yield 3 if d>45 else 0,-d,.4
    for x in np.arange(-5.75,1,.5):
        yield x,-40,.4
    for j in range(3):
        for i in range(22):
            yield -4.5,-8.2-10*j-(.5*i if i<12 else 6+.4*(i-12)),6.4-2*j-.2*max(0,i-12)
    for x in np.arange(.25,16,.5):
        yield x,-21,.4
    for i in AISLES:
        a = (i+.5)*pi/60
        for k in range(24):
            r = 6.25+.5*k
            yield 10+r*cos(a),-21+r*sin(a),.6+.2*k


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],((x,v,y+DATUM) for x,v,y in route()))


def signature(p):
    d = p.parameters
    if d.get('keystone') and str(d.get('opening_id')).startswith('limen.'):
        return d['opening_id']
    return d.get('naval')


def required():
    yield from ('canal','spout','fall','beacon base','bowl','flue','flame')
    for j in range(2):
        yield 'bond',j
        yield 'spill',j
        yield 'fall',j
        for i in range(7+6*j):
            yield 'leg',j,i
    for j in range(3):
        for name in ('tank','pool','walk'):
            yield name,j
        for k in range(10):
            yield 'step',j,k
    for i in AISLES:
        for j in range(12):
            for t in (0,1):
                yield 'tread',j,i,t
    for i in range(64):
        yield 'belt',i
        for k in range(10):
            yield 'sail',i,k
        for k in range(18):
            yield 'cap',i,k


def intact(parts):
    keys = set(map(signature,parts))
    return (sum(isinstance(k,str) and k.startswith('limen.') for k in keys)==62
            and keys.issuperset(required()))
