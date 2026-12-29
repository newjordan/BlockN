"""Reussbogen: imagined Swiss curving pilgrim crossing, Y up, metres."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock

STEP = np.pi/45
R = 60
ROWS = (-4,0,4)


def bent():
    """Three shouldered oak piles enter one cap; tangential taper pins."""
    xs = [-.64,-.32,.32,.64]
    ys = [0,.38,.62,1]
    zs = [-5,*[z+d for z in ROWS for d in (-.32,-.14,.14,.32)],5]
    cap = cut_stock(xs,ys,zs,lambda i,j,k: not (
        i==1 and k%4 or j==1 and k%4==2))
    def taper(m):
        x,y,_ = m.vertices.T
        mask = np.isclose(abs(y-.5),.12)
        y[mask] += .05*x[mask]
        return m
    yield 'capbeam',taper(cap)
    for z in ROWS:
        p = cut_stock([-.52,-.32,.32,.52],[-9,*ys],[-.52,-.32,-.14,.14,.32,.52],
                      lambda i,j,k: j==0 or i==1 and 1<=k<=3 and (j,k)!=(2,2))
        yield 'pile',taper(p).apply_translation([0,0,z])
        yield 'drift',taper(block(-.94,.94,.38,.62,-.14,.14)).apply_translation([0,0,z])


def frame(n):
    yield from bent()
    for s in (-1,1):
        yield 'post',block(-.19,.19,2,6.6,4*s-.19,4*s+.19)
    a = -.42*n if abs(n)==1 else 0
    yield 'tie',block(min(a,0)-.2,max(a,0)+.2,6.6,7,-4.8,4.8)
    if abs(n)<=1:
        for s in (-1,1):
            yield 'mast',block(a-.2,a+.2,7,16,4*s-.2,4*s+.2)
        yield 'tie',block(a-.2,a+.2,16,16.4,-5,5)
        if not n:
            return
    # Painted spruce strips: changing snowline over a valley of firs.
    for s in (-1,1):
        r = block(-.16,.16,11.4,11.7,*sorted((0,s*5.4)))
        r.vertices[:,1] -= abs(r.vertices[:,2])
        yield 'rafter',r
        for i in range(21):
            a = i*.2
            top = 11.4-a-.2
            snow = 7.12+(top-7.12)*(.48+.25*np.cos(i*.8+n))
            for role,y,h in [('fir',7,snow-.09),('snow',snow-.09,snow),('lake',snow,top)]:
                m = block(-.06,.06,y,h,*sorted((s*a,s*(a+.2))))
                if role=='lake':
                    _,v,w = m.vertices.T
                    v[v==h] += a+.2-abs(w[v==h])
                yield role,m


def bay(n):
    # Radial saw cuts at each station, chords between. Board seams follow radii.
    for z in ROWS:
        yield 'stringer',block(0,1,1,1.75,z-.36,z+.36)
    for i in range(18):
        yield 'board',block(i/18,(i+1)/18,1.75,2,-5,5)
    for s in (-1,1):
        z = s*4
        # Trim handrails on the two parallel post cheeks.
        for h in (2,3.35):
            m = block(0,1,h,h+.16,z-.13,z+.13)
            x,_,w = m.vertices.T
            x += (1-2*x)*.19/((R-w)*np.sin(STEP))
            yield 'rail',m
        for j in range(14):
            a = .08+j*.063
            yield 'pale',block(a,a+.024,2.16,3.35,z-.09,z+.09)
        if n in (-1,0):
            for h in (10,13,15.6):
                m = block(0,1,h,h+.4,z-.19,z+.19)
                x,_,w = m.vertices.T
                x += np.where(x==0,.2-.42*n,-.2-.42*(n+1))/((R-w)*np.sin(STEP))
                yield 'beam',m
            continue
        for i in range(18):
            for j in range(18):
                m = block(i/18,(i+1)/18,11.7,11.84,*sorted((s*.3*j,s*.3*(j+1))))
                m.vertices[:,1] -= abs(m.vertices[:,2])
                yield 'kawara',m


def lantern():
    # Four shingled hips spring from a square over the centre bent.
    for i in range(24):
        yield 'deck',block(-6.2,6.2,16.4,16.65,i*.52-6.24,(i+1)*.52-6.24)
    for k in range(4):
        for j in range(36):
            for i in range(26):
                m = block(i/13-1,(i+1)/13-1,16.65+j*.5,17.15+j*.5,0,.16)
                x,y,z = m.vertices.T
                z += 6-.32*(y-16.65)
                x *= z
                for _ in range(k):
                    x[:],z[:] = -z,x.copy()
                yield 'copper' if j%9 else 'gold',m
    yield 'gold',block(-.24,.24,34.65,37,-.24,.24)


def members():
    yield from lantern()
    for n in range(-16,17):
        c,s = np.cos(n*STEP),np.sin(n*STEP)
        for role,m in frame(n):
            m.vertices[:] = m.vertices@[[c,0,s],[0,1,0],[-s,0,c]]+[R*s,0,R*(1-c)]
            yield role,m
        if n==16:
            break
        for role,m in bay(n):
            x,_,z = m.vertices.T
            u,r = x.copy(),R-z
            x[:] = r*((1-u)*s+u*np.sin((n+1)*STEP))
            z[:] = R-r*((1-u)*c+u*np.cos((n+1)*STEP))
            yield role,m
