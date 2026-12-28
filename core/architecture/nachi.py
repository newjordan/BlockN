"""Nachi-inspired waterfall sanctuary. Interpretive three-deck cliff frame, Y up, m."""
from math import sin, cos
import numpy as np
from .bonsho import rod
from .kigumi import block, mitesaki, sori
from .koya import light
from .woolhall import cut_stock


def outrigger():
    """Broad shoulder outside the post; tapered cross-key bears on its inner face."""
    yield 'pier',cut_stock([-.4,-.18,.18,.4],[-1.2,-.9,-.2,5],[-.4,.4],
                           lambda i,j,k: (i,j)!=(1,1))
    arm = cut_stock([-.32,-.18,.18,.32],[-.9,-.66,-.44,-.2],[-4,-.4,.4,.64,.94],
                    lambda i,j,k: k==0 or i==1 and (j,k)!=(1,2))
    key = block(-.63,.63,-.66,-.44,.4,.64)
    for role,m in [('arm',arm),('drift',key)]:
        v = m.vertices
        top = np.isclose(v[:,1],-.44)
        v[top,1] -= .13*v[top,0]
        yield role,m


def balcony(w):
    for x in np.linspace(-w,w,5):
        for role,m in outrigger():
            yield role,m.apply_translation([x,0,-w])
    for i in range(18):
        z = -w-4+.2*i
        yield 'board',block(-w-.4,w+.4,-.2,0,z,z+.2)
    for i,x in enumerate(np.linspace(-w,w,41)):
        r = .105 if i%5==0 else .046
        yield 'rail',block(x-r,x+r,0,1.2,-w-3.9-r,-w-3.9+r)
        if i%5==0:
            yield 'jewel',rod([x,1.2,-w-3.9],[x,1.48,-w-3.9],.13)
    for y in (.15,.82,1.2):
        yield 'rail',block(-w-.36,w+.36,y,y+.1,-w-4,-w-3.8)
        for x in (-w,w):
            yield 'rail',block(x-.1,x+.1,y,y+.1,-w-3.8,-w-.4)
    for s in (-1,1):
        for j in range(1,17):
            z = -w-.4-j*.2
            yield 'rail',block(s*w-.05,s*w+.05,0,1.2,z-.05,z+.05)


def level(w):
    yield from balcony(w)
    for face in range(4):
        def turn(parts):
            for role,m in parts:
                for _ in range(face):
                    m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
                yield role,m
        for i,x in enumerate(np.linspace(-w,w,5)):
            if face==2 or face in (1,3) and 0<i<4:
                yield from turn([('post',block(x-.4,x+.4,-1.2,5,-w-.4,-w+.4))])
            if i<4:
                yield from turn(mitesaki(x,5,-w,-1))
                yield from turn(light(x+w/4,5,-w-.55,True))
        yield from turn([('plate',block(-w-1.8,w+1.8,6.8,7.25,-w-1.95,-w-1.5)),
                         ('lintel',block(-w,w,4.6,5,-w-.28,-w+.28))])
        for j in range(80):
            if face==0 and 20<=j<60:
                continue
            x = -w+j*w/40
            yield from turn([('paper',block(x,x+w/40,0,4.6,-w-.05,-w+.05)),
                             ('renji',block(x,x+.04,0,4.6,-w-.1,-w+.1))])
    for s in (-1,1):
        a,b = sorted((s*.4,s*(w/2-.4)))
        yield 'board',block(a,b,-.2,0,-w-.4,-w+1)
    for i in range(8*w-8):
        z = -w+1+.25*i
        for a,b in ([(-w+.4,-.45),(.45,w-.4)] if -.5<=z<.5 else [(-w+.4,w-.4)]):
            yield 'board',block(a,b,-.2,0,z,z+.25)
    for x in np.linspace(-w+.6,w-.6,6):
        yield 'joist',block(x-.13,x+.13,-.7,-.2,-w+1,w-.4)
    for i in range(5):
        r = 1.5-i*.16
        yield 'altar',block(-r,r,i*.22,i*.22+.22,2-r,2+r)
    # Transfer next storey onto inner bracket seats inside the open roof throat.
    if w>4:
        a = w-1
        for s in (-1,1):
            for x in np.linspace(-a,a,5):
                yield 'stool',block(x-.3,x+.3,6.8,8.25,s*a-.3,s*a+.3)
            yield 'carrier',block(-a-.4,a+.4,8.25,8.8,s*a-.4,s*a+.4)
            yield 'carrier',block(s*a-.4,s*a+.4,8.25,8.8,-a+.4,a-.4)
            yield 'tie',block(-w-.4,w+.4,6.45,6.8,s*a-.32,s*a+.32)
    yield from sori(w+5,w+5,w+4.55 if w==4 else 5.5,5 if w==4 else 1.65,7.04,rows=24)


def landscape():
    yield 'pool',block(-28,19,-13,-12,-18,16)
    for i in range(27):
        x = -28+1.2*i
        h = 36+4*sin(i) if not 7<=i<=14 else 31
        yield 'cliff',block(x,x+1.2,-12,h,10+cos(i),16)
    for i in range(65):
        x = -19.6+.145*i
        z = 8.5+.35*sin(3*i)
        m = block(x,x+.15,-12,31,z,z+.28)
        m.vertices[m.vertices[:,1]<0,2] -= 6+sin(i)
        yield 'foam' if i%3 else 'fall',m
        yield 'fall',block(x,x+.15,30.8,31,z+.28,12)
    for i in range(12):
        for j in range(13):
            x = -8+j*2
            yield 'ishi',block(x,x+1.99,-12+.9*i,-11.1+.9*i,6 if j>=9 else -8+.05*i+.14*sin(j),9)
    for i in range(54):
        z = -16+.32*i
        yield 'tread',block(10,15,-12,-11.8+.2*i,z,z+.32)
    yield 'board',block(10,16,-1.4,-1.2,1.28,6)
    for x in (10.4,12.8,15.6):
        yield 'joist',block(x-.14,x+.14,-1.8,-1.4,1.28,6)
        for z in (1.6,5.6):
            yield 'post',block(x-.16,x+.16,-12,-1.8,z-.16,z+.16)
    for z in (-12,-8,-4,0):
        y = -9.4+(z+12)*.625
        for x in (10,15):
            yield 'rail',rod([x,y,z],[x,y+6,z],.24)
        yield 'rail',block(9,16,y+4.6,y+4.92,z-.14,z+.14)
        yield 'rail',block(8.6,16.4,y+6,y+6.48,z-.32,z+.32)
        yield 'ridge',block(8.4,16.6,y+6.48,y+6.7,z-.4,z+.4)


def members():
    yield from landscape()
    for i,w in enumerate((6,5,4)):
        for role,m in level(w):
            yield role,m.apply_translation([0,10*i,0])
    yield 'shinbashira',rod([0,-1.2,0],[0,40,0],.43)
    for i in range(9):
        y = 33+.65*i
        yield 'jewel',rod([0,y,0],[0,y+.17,0],1.42-.1*i)
