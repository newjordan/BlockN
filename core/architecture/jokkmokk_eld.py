"""Jokkmokk Eld — contemporary Sámi-inspired storytelling tent, not a reconstruction.
Counter-wound birch lattice in seven lifts; local Z points out of the tent.
"""
from math import pi, tan, sin, cos
from .woolhall import block, cut_stock

N = 36
T = tan(pi/N)
RADII = (39,37,34,30,25,19,13,9)


def turn(m,n):
    a = 2*pi*n/N
    x,y,z = m.vertices.T
    x[:],z[:] = cos(a)*x+sin(a)*z,cos(a)*z-sin(a)*x
    return m


def crossing(j,w=.14):
    """Half laps cut in oblique stock coordinates a,b. Trim ends to ring planes.
    Two hide turns encircle both poles along narrow constant-x slices.
    """
    r,t = RADII[j:j+2]
    L = .94*T*(t-.4)/(1+2*w)
    h = 6*j+3.5
    def rake(m):
        x,y,z = m.vertices.T
        z += (r+t)/2+(t-r)*.5*(y/2.5)
        y += h
        return m
    for side,role in enumerate(('sun','moon')):
        axes = [[-1,-w,w,1],[-w,w]]
        m = cut_stock(*axes[::1-2*side],[-.24,0,.24],
                      lambda a,b,k: (a,b)[side]!=1 or k==side)
        a,b,_ = m.vertices.T
        end = abs((a,b)[side])==1
        # Continue the slope of both edges right up to the horizontal seat.
        if side:
            b[end] -= a[end]
        else:
            a[end] -= b[end]
        a[:],b[:] = L*(a-b),2.5*(a+b)
        yield role,rake(m)
    for s in (-1,1):
        e = 2.5*(2*w+.085)
        m = cut_stock(sorted([s*.025*L,s*.085*L]),[-e-.075,-e,e,e+.075],
                      [-.31,-.24,.24,.31],lambda i,j,k: j!=1 or k!=1)
        yield 'hide',rake(m)


def panel(y,h,r,t,d,u=-1,v=1):
    m = block(u,v,y,y+h,r,r+d)
    x,Y,z = m.vertices.T
    z += (t-r)*(Y-y)/h
    x *= T*z
    return m


def tent(n):
    for j,r in enumerate(RADII):
        y = .5+j*6
        yield 'belt',panel(y-.5,1,r-.41,r-.41,.82)
        if j==7:
            # Project the paired poles past the open smoke ring.
            for s in (-1,1):
                m = block(-.16,.16,y+.5,y+6,-.17,.17)
                x,Y,z = m.vertices.T
                x += s*(Y-y-.5)*.82
                z += 9+s*.18-(Y-y-.5)*.48
                yield 'finial',m
            break
        t = RADII[j+1]
        if j==0 and n%6==0:
            continue
        yield from crossing(j)
        for k in range(10):
            for i in range(8):
                # A stepped double chevron marches around the outer skin.
                q = abs(2*i-7)//2 if n%2 else 3-abs(2*i-7)//2
                role = ('gold','ember','ember','snow')[k-q-2] if q+2<=k<q+6 else (
                    'lake' if (n*8+i+3*j)%24<12 else 'dusk')
                if j in (2,5) and 1<k<9:
                    continue  # reveal the lattice in continuous daylight bands
                a = r+.41+(t-r)*k/10
                yield role,panel(y+.5+k*.5,.5,a,a+(t-r)/10,.095,i/4-1,(i+1)/4-1)


def bowl(n):
    yield 'ice',panel(0,.1,.01,.01,38.5)
    yield 'stage',panel(.1,.72,.01,.01,6)
    for i in range(4):
        yield 'coal',panel(.82,.25,2,2,.6,i/2-1,i/2-.52)
    if n%3==0:
        for i in range(6):
            yield 'flame',panel(.82+i*.43,.43,1.5-i*.21,1.29-i*.21,.32,-1,1)
    for k in range(21):
        a = 9+1.1*k
        h = .1+.38*(k+1)
        if n%6==0:  # radial entrance passage
            continue
        yield 'riser',panel(.1,h-.1,a,a,1.1)
        if n%6==3:
            yield 'tread',panel(h,.19,a+.55,a+.55,.55)
        else:
            for i in range(5):
                yield 'seat',panel(h,.36,a+.54,a+.54,.53,i*.4-.99,i*.4-.61)
                yield 'ember' if k%3 else 'gold',panel(h+.36,.07,a+.54,a+.54,.53,i*.4-.99,i*.4-.61)


def members():
    for n in range(N):
        for part in (tent,bowl):
            for role,m in part(n):
                yield role,turn(m,n)
