"""Dvina Veche — imagined Northern Russian winter assembly on the frozen river."""
from math import pi, tan, cos, sin
import numpy as np
from .woolhall import block, cut_stock

T = tan(pi/8)


def turn(m,n):
    a = n*pi/4
    x,y,z = m.vertices.T
    x[:],z[:] = cos(a)*x+sin(a)*z,cos(a)*z-sin(a)*x
    return m


def course(r,draft=.07,door=False):
    """Vertical sliding dovetails. Bend the projecting tail into the next stave's frame."""
    xs = [0,.5,1,2,3,4]
    for n in range(8):
        split = door and n%2==0
        for side in ((0,1) if split else (None,)):
            def keep(i,j,k):
                if i==0:
                    return k!=1
                if i==4:
                    return k==1
                return i!=2 or not split
            m = cut_stock(xs,[0,.5],[-.3,-.1,.1,.3],lambda i,j,k:
                          keep(i,j,k) and (side is None or (i<2)==(side==0)))
            x,y,z = m.vertices.T
            tip = x==4
            flare = ((x==.5)|tip)&(abs(z)<.2)
            z[flare] *= 1+10*draft
            z += r
            x[:] = np.select([x==0,x==.5,x==1,x==2,x==3,tip],
                             [-T*z,.5-T*z,-1.,1.,T*z,.5-T*z])
            x[tip],z[tip] = (x[tip]+z[tip])/2**.5,(z[tip]-x[tip])/2**.5
            yield turn(m,n)


def fan(a,b,h,d,u=-1,v=1):
    m = block(u,v,h,h+d,a,b)
    m.vertices[:,0] *= T*m.vertices[:,2]
    return m


def hood(r,h):
    # A flat corbel table takes the smaller crib; eight barrel gables die into it.
    inner = r-3.7
    yield 'table',fan(r-4.3,r+.75,h,.5)
    for i in range(-10,10):
        for j in range(12):
            a = inner+j*.4
            m = block(i/10,(i+1)/10,0,.14,a,a+.4)
            x,y,z = m.vertices.T
            t = (z-inner)/4.8
            rise = (1-t)*4+t*4*(1-abs(x)**.65)**.55
            y += h+.5+rise
            x *= T*z
            if j in (0,5,9):
                web = m.copy()
                web.vertices[:,1] -= np.where(y>h+.5+rise+.07,.14,rise)
                yield 'rib' if i%2 else 'pine',web
            yield ('snow','aspen','pearl','blue')[(i*i+j+j//4)%4],m
        if i%2==0:
            yield 'red',fan(r+.3,r+.75,h-.36,.36,i/10,(i+1)/10)


def crown(h):
    profile = [4.3,4.7,5,5.1,5.05,4.8,4.35,3.75,3,2.1,1.3,.73,.42,.26]
    for j,(a,b) in enumerate(zip(profile,profile[1:])):
        for i in range(-6,6):
            m = block(i/6,(i+1)/6,0,1,-.2,0)
            x,y,z = m.vertices.T
            z += a+(b-a)*y
            x *= T*z
            y[:] = h+.85*(j+y)
            yield 'gold' if (i-j)%6==0 else ('jade','sea')[(i+j)%2],m


def tower(radius):
    h = 0
    for r in range(radius,3,-4):
        for j in range(20):
            for k,m in enumerate(course(r,door=h==0 and j<9)):
                role = 'pine' if j%2 else 'cedar'
                if j==12 and r==12 and k<2:
                    role = ('tail','socket')[k]
                yield role,m.apply_translation((0,h+j*.5,0))
        h += 10
        for n in range(8):
            for role,m in (hood(r,h) if r>4 else crown(h)):
                yield role,turn(m,n)
        if r>4:
            h += .5
    yield 'gold',block(-.27,.27,h+11.05,h+14,-.27,.27)
    yield 'gold',block(-1.25,1.25,h+12.6,h+13,-.27,.27)
    for n in range(8):
        yield 'foot',turn(fan(radius-.5,radius+.5,-.8,.8),n)
        for i in range(1,25):
            yield 'board',turn(fan(radius*(i-1)/24+.001,radius*i/24,-.25,.25),n)
        for j in range(4):
            a = radius-4+j*.8
            w = T*a
            for s in (-1,1):
                if w>1.2:
                    for role,y,d in [('bench',0,.45+.24*j),('red',.45+.24*j,.1)]:
                        yield role,turn(block(1.08,w,y,y+d,a,a+.64).apply_scale([s,1,1]),n)
    for i in range(4):
        yield 'dais',block(-2+i*.3,2-i*.3,.2*i,.2*i+.2,-2+i*.3,2-i*.3)


def members():
    yield 'ice',block(-39,39,-1,-.8,-39,39)
    yield from tower(12)
    for n in range(0,8,2):
        for z in (13,16):
            yield 'pier',turn(block(-.95,.95,-.8,-.28,z-.25,z+.25),n)
        yield 'walk',turn(block(-1,1,-.28,0,12.3,16.7),n)
        for role,m in tower(8):
            yield role,turn(m.apply_translation((0,0,25)),n)
