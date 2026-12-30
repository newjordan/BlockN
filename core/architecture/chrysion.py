"""Chrysion — a stepped dyers' aqueduct and the silk exchange at its foot."""
from math import pi, sin, cos, sqrt, ceil
import numpy as np
from .historic import sector_mesh
from .gnapheion import WATER, BRONZE
from .metaxa import DYES
from .stone_routes import blocked

DATUM = 6


def chrysion(c):
    z = c.z0-c.narthex-c.outer-2

    def bed(tag,x,d,w,l,a,b,role='pier',paint=None):
        first = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z-d),(w,b-a,l),exchange=tag)
        if paint:
            for p in c.placements[first:]:
                p.material = paint

    def stone(tag,m,h,role='pier',paint=None):
        c.mesh(role,m,exchange=tag,course=round(h/c.pitch))
        if paint:
            c.placements[-1].material = paint

    end = c.z1+c.rb-z
    for d in np.linspace(.5,end,ceil(end/4)+1):
        bed('bank',0,-d,c.W+2*c.choir_radius,1,-DATUM,0)
    bed('street',0,21,13,46,0,.4,'floor')
    for d in range(1,45,4):
        bed('street rib',0,d,13,1,-6,0)
    # Four independent rinse troughs: fresh water flows past the vats,
    # never through the pigments. The overflows fall at the shared piers.
    for j in range(4):
        d,h = 6+10*j,6.4-2*j
        bed(('abutment',j),-14,d,3,1,-6,h-5.5)
        if j:
            bed('spring block',-14,d-.25,3,.5,h-5.5,h-3.5)
        for lane in range(3):
            c.arch('window_arch','z',z-d-5,-15+lane,4.5,h-5.5,.5,f'chrysion.rinse.{j}.{lane}',1)
        bed(('invert',j),-14,d+5,3,10,h-.5,h,'floor')
        bed(('water',j),-14,d+5,2,10,h,h+.3,'floor',WATER)
        for s in (-1,1):
            bed('curb',-14+1.25*s,d+5,.5,10,h,h+.65)
        if j<3:
            bed(('cascade',j),-14,d+10.1,2,.2,h-1.7,h+.3,'floor',WATER)
        bed(('terrace',j),-21.75,d+5,12.5,10,h-.6,h,'floor')
        bed(('edge',j),-29,d+3,2,6,-6,h,'floor')
        if j<3:
            for k in range(10):
                bed(('edge step',j,k),-29,d+6.2+.4*k,2,.4,-6,h-.2*k,'floor')
        for v in (1,5,9):
            bed('terrace rib',-21.75,d+v,12.5,1,-6,h-.6)
        for n in range(3):
            x = -18-4*n
            for i in range(24):
                a,b = i*pi/12,(i+1)*pi/12
                for k in range(3):
                    y = h+.45*k
                    stone(('vat',j,n,i,k),sector_mesh(x,z-d-4,1.4,1.8,a,b,y,y+.45),y,
                          'cornice' if k==2 else 'partition')
                stone(('dye',j,n,i),sector_mesh(x,z-d-4,.001,1.4,a,b,h,h+1.17),h,'floor',DYES[(n+j)%3])
        bed(('walk',j),-10,d+3,5,6,h-.6,h,'floor')
        for v in (1,5):
            bed('rib',-10,d+v,5,1,-6,h-.6)
        if j<3:
            for k in range(10):
                bed(('tread',j,k),-10,d+6.2+.4*k,5,.4,-6,h-.2*k,'floor')
        else:
            bed('crossing',-7,d+1,1,2,-6,h,'floor')
            bed('ford',-14,d+1,3,2,h+.65,h+.85,'floor')
            for s in (-1,1):
                for i in range(4):
                    bed(('ford',s,i),-14+s*(1.7+.4*i),d+1,.4,2,h,h+.68-.17*i,'floor')
    bed('outfall',-14,46,3,1,-6,-5.1)
    # Shop arches open into the central lane. Each hanging bolt folds
    # around a pair of gold borders, stopping clear of the counter.
    for s in (-1,1):
        for j in range(8):
            d = 2+5*j
            bed(('shop',s,j),s*5,d,1,1,.4,4)
            if j==7:
                break
            c.arch('window_arch','z',z-d-2.5,s*5,2,4,.5,f'chrysion.shop.{s}.{j}',1)
            if s==1 and j==3:
                continue
            bed('rail',s*5.55,d+2.5,.4,5,6,6.5,'cornice',BRONZE)
            bed('counter',s*4,d+2.5,1.5,4,.4,1.3,'cornice')
            for k in range(3):
                for t in range(5):
                    bed(('bolt',s,j,k,t),s*(5.5+.09*(t%2)),d+1.3+1.2*k+.21*(t-2),.13,.22,
                        1.55+.15*k,6,'partition',BRONZE if t in (0,4) else DYES[(k+j)%3])
        bed('fascia',s*5,19.5,2,36,6.5,7,'cornice')
        for i in range(18):
            bed('merlon',s*5,2.5+2*i,1,1,7,8)
    bed('landing',8.25,21,3.5,6,-6,.4,'floor')
    for k in range(40):
        bed(('rise',k),8,24.2+.4*k,3,.4,-6,.6+.2*k,'floor')
    # A pair of slotted bastions flank the open gate of the lower bourse.
    for s in (-1,1):
        for i in range(32):
            for k in range(39):
                if (k>=36 and i%2) or (k%9 in (4,5,6) and i%4==1):
                    continue
                y = -6+.5*k
                stone(('fort',s,i,k),sector_mesh(s*9,z-60,2.5,3.5,i*pi/16,(i+1)*pi/16,y,y+.5),y,
                      'cornice' if k%9==0 else 'pier')
    bed('hall',0,51,20,14,0,.4,'floor')
    for d in range(45,59,3):
        bed('hall rib',0,d,20,1,-6,0)
    bed('tribune',0,50,20,20,7.9,8.4,'floor')
    for s in (-1,1):
        for t in (-1,1):
            bed(('foot',s,t),6*s,51+6*t,2,2,.4,2.4)
            bed(('column',s,t),7*s,51+7*t,2,2,8.4,14.4)
            for h in (8.4,13.9):
                bed('capital',7*s,51+7*t,2.4,2.4,h,h+.5,'cornice')
        for level,r,h in [(0,5,2.4),(1,6,14.4)]:
            for lane in (0,1):
                f = s*(r+.5+lane)
                for axis,u,v in [('x',0,z-51+f),('z',z-51,f)]:
                    c.arch('window_arch',axis,u,v,r,h,.5,f'chrysion.hall.{level}.{axis}.{s}.{lane}',1)
    # Spherical sails trimmed at the four square faces. A pierced drum
    # bears twelve gold gores alternating with the blue roof fields.
    for i in range(72):
        a,b = i*pi/36,(i+1)*pi/36
        def ring(tag,r,R,h,H,role='pier',top=None,paint=None):
            stone(tag,sector_mesh(0,z-51,r,R,a,b,h,H,top,None if top is None else top+R-r),h,role,paint)
        for k in range(12):
            h = 14.4+.5*k
            m = sector_mesh(0,z-51,6,7,a,b,h,h+.5)
            for v in m.vertices:
                r = np.hypot(v[0],v[2]-z+51)
                edge = 7*r/max(abs(v[0]),abs(v[2]-z+51))
                radius = edge if r>6.5 else min(edge-.1,sqrt(72-(v[1]-14.4)**2))
                v[:] = [v[0]*radius/r,v[1],z-51+(v[2]-z+51)*radius/r]
            # Divide each haunch at mid-depth into inner and backing stones.
            inner,outer = m.copy(),m.copy()
            mid = (m.vertices[::2]+m.vertices[1::2])/2
            inner.vertices[::2] = mid
            outer.vertices[1::2] = mid
            stone(('sail',i,k),inner,h,'partition')
            stone(('back',i,k),outer,h,'partition')
        ring(('belt',i),5.8,7.4,20.4,21.4,'cornice')
        for k in range(10):
            if 1<=k<9 and i%6 in (1,2,3,4):
                continue
            ring(('drum',i,k),6,7,21.4+.5*k,21.9+.5*k,'cornice' if k in (0,9) else 'pier')
        for k in range(18):
            u,v = k*pi/38,(k+1)*pi/38
            r = 6*cos(u)
            ring(('gore',i,k),r,r+.8,26.4+6*sin(u),26.4+6*sin(v),'roof',6*cos(v),BRONZE if i%6==0 else None)
        ring('boss',.01,1.4,26.4+6*sin(v),33,'cornice',paint=BRONZE)
    for p in c.placements:
        x,y,v = p.position
        p.position = x,y+DATUM,v


def steps():
    for j in range(3):
        for k in range(10):
            for x,name in [(-10,'tread'),(-29,'edge step')]:
                yield (name,j,k),(x,-12.2-10*j-.4*k,6.4-2*j-.2*k)
    for k in range(40):
        yield ('rise',k),(8,-24.2-.4*k,.6+.2*k)
    for s in (-1,1):
        for k in range(4):
            yield ('ford',s,k),(-14+s*(1.7+.4*k),-37,1.08-.17*k)


def route():
    for _,sample in steps():
        yield sample
    for d in np.arange(.25,58,.5):
        yield 0,-d,.4
    for x in np.arange(.25,8.5,.5):
        yield x,-19.5,.4
        yield x,-41,8.4
    for d in np.arange(20,24,.5):
        yield 8,-d,.4
    for d in np.arange(41.25,59,.5):
        yield 0,-d,8.4
    for x in np.arange(-6.25,0,.5):
        yield x,-39,.4
    for d in np.arange(37,39,.5):
        yield -6,-d,.4
    for x in np.arange(-29.25,-6,.5):
        if abs(x+14)>3.1:
            yield x,-37,.4
        elif abs(x+14)<1.5:
            yield x,-37,1.25
    for j in range(4):
        for x in (-29,-10):
            for d in np.arange(6.25,12,.5):
                yield x,-d-10*j,6.4-2*j
        for x in np.arange(-29,-16,.5) if j<3 else ():
            yield x,-7-10*j,6.4-2*j


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],((x,v,y+DATUM) for x,v,y in route()))


def signature(p):
    d = p.parameters
    if d.get('keystone') and str(d.get('opening_id')).startswith('chrysion.'):
        return d['opening_id']
    return d.get('exchange')


def required():
    yield from ('street','hall','tribune','ford','crossing','outfall','boss')
    for key,_ in steps():
        yield key
    for j in range(4):
        for name in ('abutment','invert','water','terrace','walk','edge'):
            yield name,j
        if j<3:
            yield 'cascade',j
        for n in range(3):
            for i in range(24):
                yield 'dye',j,n,i
                for k in range(3):
                    yield 'vat',j,n,i,k
    for s in (-1,1):
        for t in (-1,1):
            yield 'column',s,t
            yield 'foot',s,t
        for j in range(7):
            if s==1 and j==3:
                continue
            for k in range(3):
                for t in range(5):
                    yield 'bolt',s,j,k,t
    for i in range(72):
        yield 'belt',i
        for k in range(12):
            yield 'sail',i,k
            yield 'back',i,k
        for k in range(18):
            yield 'gore',i,k


def intact(parts):
    keys = set(map(signature,parts))
    return (sum(isinstance(k,str) and k.startswith('chrysion.') for k in keys)==42
            and keys.issuperset(required()))
