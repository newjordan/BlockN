"""Aomori Nebuta — imagined five-bay lantern palace, metres Y up.
Overscale exhibition floats; painted paper modelled as individually framed gores.
"""
from math import sin, cos, pi
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock


LEVELS = (4,7,10,13)


def spine():
    """Two rebated halves trap four crossarms. Opposed tusks bear on flat cheeks."""
    ys = [2,*[h+d for h in LEVELS for d in (-.35,.35)],15]
    for s in (-1,1):
        m = cut_stock([-.5,.5],ys,[0,.26,.58],lambda i,j,k:k or not j%2)
        yield 'front' if s<0 else 'back',m.apply_scale((1,1,s))
    for h in LEVELS:
        m = cut_stock([-3,-.75,-.5,.5,.75,3],[-.35,-.16,.16,.35],[-.26,.26],
                      lambda i,j,k:not (i in (1,3) and j==1))
        x,y,z = m.vertices.T
        x[abs(x)==.75] *= 1+.16*z[abs(x)==.75]
        yield 'arm',m.apply_translation((0,h,0))
        for s in (-1,1):
            m = block(.5,.75,h-.16,h+.16,-.8,.8)
            x,y,z = m.vertices.T
            x[x==.75] += .12*z[x==.75]
            yield 'tusk',m.apply_scale((s,1,1))


def paper(cx,cy,cz,a,b,c,paint):
    def point(t,p,r):
        return cx+a*r*cos(t)*cos(p),cy+b*r*sin(p),cz+c*r*sin(t)*cos(p)
    for j in range(24):
        t = j*pi/12
        for k in range(-5,5):
            p,q = k*.30,(k+1)*.30
            m = block(t,t+pi/12,p,q,.98,1)
            m.vertices[:] = [point(*v) for v in m.vertices]
            if m.volume<0:
                m.invert()
            yield paint(k,j),m
            if j%3==0:
                yield 'wire',rod(point(t,p,1),point(t,q,1),.032)


def warrior(i):
    hue = ('azure','red','jade','red','azure')[i+2]
    yield from spine()
    yield from paper(0,6,0,5,4,3,lambda k,j:hue if (k+j//3)%4 else 'amber')
    yield from paper(0,12,0,3.68,3.9,3.2,lambda k,j:'cream' if k<2 else 'ink')
    yield from paper(0,15,0,4.5,2.1,4,lambda k,j:'amber' if k==-2 else hue)
    for s in (-1,1):
        for h in LEVELS:
            r = 5*(1-((h-6)/4)**2)**.5 if h<10 else 3.68*(1-((h-12)/3.9)**2)**.5
            yield 'wire',rod((3*s,h,0),(r*s,h,0),.09)
        yield 'ink',rod((s*.34,12.3,-3.24),(s*2.74,13.45,-2.34),.24)
        yield 'ink',rod((s*1.28,11.76,-3.06),(s*1.28,11.76,-3.48),.41)
        yield 'red',rod((s*.12,10,-2.88),(s*1.84,10.46,-2.51),.17)
        yield 'amber',rod((0,14.66,-4),(s*3,16,-3.9),.33)
        yield 'amber',rod((s*3,16,-3.9),(s*(4+i*.4),19,-3.8),.25)
        for k in range(5):
            y = 5+k*.83
            yield hue,block(s*(5+.25*k)-1.42,s*(5+.25*k)+1.42,y,y+.74,-2,2)
            yield 'amber',block(s*(5+.25*k)-1.42,s*(5+.25*k)+1.42,y+.74,y+.83,-2,2)
        yield 'armour',rod((s*3,7,0),(s*7,7,-3),.8)
        yield from paper(s*7,7,-3,1.56,1.7,1.6,lambda k,j:'cream')
        for x in (-6,6):
            yield 'wheel',rod((x,.8,s*4),(x,.8,s*5),.8)
    yield 'sword',rod((6.5,4,-3),(10,17,-3),.22)
    yield 'amber',rod((6,8.5,-3),(9.5,7.6,-3),.2)
    for x in (-6,6):
        yield 'axle',rod((x,.8,-5),(x,.8,5),.26)
    for j in range(80):
        x = -8+j*.2
        yield 'deck',block(x,x+.2,1.6,2,-5,5)
        for s in (-1,1):
            yield 'red' if j%4<2 else 'cream',block(x,x+.2,.51,2,s*5.1-.1,s*5.1+.1)


def hall(i):
    h = 32-5*abs(i)
    def pitch(m):
        x,y,z = m.vertices.T
        y += h-.94*abs(x)+.038*x*x
        return m
    for j in range(-26,26):
        x = j*.5
        for k in range(64):
            z = -4+k*.75
            yield 'kawara',pitch(block(x,x+.5,.55,.75,z,z+.75))
        yield 'gold',pitch(block(x,x+.5,-.6,.75,-4.2,-4))
        yield 'taruki',pitch(block(x,x+.16,.25,.55,-4,44))
        for k in range(4):
            z = -8+k*13
            yield 'board',block(x,x+.5,-.3,0,z,z+13)
    yield 'ridge',block(-.36,.36,h+.75,h+1.4,-5,45)
    for z in range(-3,44,4):
        for j in range(-26,26):
            yield 'beam',pitch(block(j*.5,j*.5+.5,-.6,.25,z-.28,z+.28))
        for s in (-1,1):
            x = 11*s
            yield 'ishi',block(x-.8,x+.8,0,.6,z-.8,z+.8)
            yield 'post',block(x-.45,x+.45,.6,h-9,z-.45,z+.45)
            for k in range(3):
                w = .68+.39*k
                yield 'nuki',block(x-w,x+w,h-9+k*.5,h-8.5+k*.5,z-.46,z+.46)
            yield 'keta',block(x-.46,x+.46,h-7.5,h-6.342,z-2,z+2)
            if z<41:
                for j in range(20):
                    a = z+.2*j
                    yield 'renji',block(x-.06,x+.06,0,h-10,a,a+.08)
                for y in (3,8,h-10):
                    yield 'nuki',block(x-.28,x+.28,y,y+.35,z,z+4)
                for j in range(4):
                    a = z+.5+j
                    yield 'cord',rod((s*10,10,a),(s*10,h-6,a),.04)
                    yield 'red',rod((s*10,8.7,a),(s*10,10,a),.38)
    for row in range(16):
        z = 19+row*1.4
        y = .36*(row+1)
        yield 'riser',block(-10,10,0,y,z,z+1.4)
        for j in range(-12,13):
            x = j*.73
            yield 'leg',block(x-.18,x+.18,y,y+.42,z+.5,z+.9)
            yield 'seat',block(x-.34,x+.34,y+.42,y+.54,z+.4,z+1)
            yield 'jade',block(x-.34,x+.34,y+.54,y+1,z+.93,z+1)
    yield from warrior(i)


def members():
    for i in range(-2,3):
        for role,m in hall(i):
            yield role,m.apply_translation((26*i,0,abs(i)*6))
