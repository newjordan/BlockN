"""Castro, Chiloé — imagined shipwrights' basilica with three upturned hulls."""
from math import pi, sin, cos
import numpy as np
from .kigumi import block
from .woolhall import cut_stock


BENTS = range(-28,29,4)


def scarf():
    """Alternating cheeks around two square hardwood drifts at the keel."""
    xs = [-1.5,-1,-.69,-.47,.47,.69,1,1.5]
    for side,role in enumerate(('port','starboard')):
        yield role,cut_stock(
                xs,[14,14.6],[-.32,-.11,0,.11,.32],lambda i,j,k:
                i==6*side or (0<i<6 and k//2==side and not (i in (2,4) and k in (1,2))))
    for x in (-.58,.58):
        yield 'drift',block(x-.11,x+.11,13.91,14.6,-.11,.11)


def arc(c,r,t,a,b,z,w):
    m = block(a,b,r,r+t,z,z+w)
    angle,radius,_ = m.vertices.copy().T
    m.vertices[:,0] = c+radius*np.sin(angle)
    m.vertices[:,1] = 9.5+radius*np.cos(angle)
    return m


def vault(z):
    for role,m in scarf():
        yield role,m.apply_translation([0,0,z])
    for c,r in ((0,4.5),(-9.65,2),(9.65,2)):
        half = .35 if c else 1.5
        t = .36 if c else .6
        if c:
            yield 'keel',block(c-half,c+half,9.5+r,9.5+r+t,z-.32,z+.32)
        if z<28:
            yield 'lining',block(c-half,c+half,9.5+r+t,9.6+r+t,z,z+4)
        for s in (-1,1):
            for j in range(18):
                a = (j if s>0 else -j-1)*pi/36
                for role,d,h,start,width in [('rib',0,t,z-.32,.64),('lining',t,.1,z,4)]:
                    if role=='lining' and z==28:
                        continue
                    yield role,arc(c+s*half,r+d,h,a,a+pi/36,start,width)


def belfry():
    for x in (-4,4):
        for z in (-36,-28.8):
            yield 'mast',block(x-.4,x+.4,.4,22,z-.4,z+.4)
    for j in range(40):
        y = 10+.3*j
        for s in (-1,1):
            yield 'gold',block(-4,4,y,y+.3,-32.4+3.6*s-.1,-32.4+3.6*s+.1)
            yield 'gold',block(4*s-.1,4*s+.1,y,y+.3,-36,-28.8)
    yield 'cornice',block(-4.7,4.7,22,22.6,-36.9,-27.9)
    for i in range(8):
        a,b = i*pi/4,(i+1)*pi/4
        def face(r,q,y,h,t):
            m = block(0,1,0,1,0,t)
            u,v,d = m.vertices.copy().T
            radius = r+(q-r)*v-d
            m.vertices[:] = np.column_stack((radius*((1-u)*cos(a)+u*cos(b)),y+h*v,
                                            -32.4+radius*((1-u)*sin(a)+u*sin(b))))
            return m
        for j in range(2):
            r,y = 3.8-j,22.6+6*j
            x,z = r*cos(a),r*sin(a)-32.4
            yield 'mast',block(x-.24,x+.24,y,y+5,z-.24,z+.24)
            for k in range(12):
                yield 'louvre',face(r,r+.18,y+k*.4,.22,.14)
            yield 'cornice',face(r+.45,r+.45,y+5,.35,.9)
            yield 'slate',face(r+.45,2.5 if j else r-1,y+5.35,.65,.24)
        for j in range(32):
            yield 'slate',face(2.5-.075*j,2.425-.075*j,34.6+.25*j,.25,.08)
    yield 'cross',block(-.15,.15,42,45,-32.55,-32.25)
    yield 'cross',block(-1,1,43.8,44,-32.55,-32.25)


def members():
    yield from belfry()
    for z in BENTS:
        yield from vault(z)
        for x in (-12,-6.65,6.65,12):
            yield 'pillar',block(x-.38,x+.38,.4,8.55,z-.38,z+.38)
            yield 'capital',block(x-.65,x+.65,8.55,9,z-.56,z+.56)
        for s in (-1,1):
            for k in range(2):
                x = s*(3+6*k)
                yield 'seat',block(x-1.95,x+1.95,1,1.16,z-.28,z+.28)
                yield 'back',block(x-1.95,x+1.95,1,1.95,z-.4,z-.28)
                for d in (-1,1):
                    yield 'leg',block(x+d*1.6-.12,x+d*1.6+.12,.4,1,z-.25,z+.25)
    for x in (-12,-6.65,6.65,12):
        yield 'plate',block(x-.76,x+.76,9,9.5,-28.4,28.4)
    for j in range(-9,7):
        for i in range(-40,40):
            yield 'board',block(.31*i,.31*(i+1),0,.4,4*j-.4,4*j+4.4 if j==6 else 4*j+3.6)
    for s in (-1,1):
        def roof(a,b,y,h,z,w):
            m = block(a,b,y,y+h,z,z+w)
            m.vertices[:,1] -= .57*m.vertices[:,0]
            return m.apply_scale([s,1,1])
        for z in range(-36,29,2):
            start = 4.4 if z<-28 else 0
            yield 'principal',roof(start,13,18.6,.4,z-.14,.28)
            for j in range(10):
                for i in range(26):
                    a = max(start,i*.5)
                    if a<(i+1)*.5:
                        yield ('slate' if (i+j)%3 else 'blue'),roof(a,(i+1)*.5,19,.12,z-1+j*.2,.2)
        for x in (12.45,):
            for z in BENTS:
                yield 'prop',block(s*x-.2,s*x+.2,9.5,18.3-.57*x,z-.16,z+.16)
            yield 'purlin',roof(x-.22,x+.22,18.3,.3,-28.4,29+28.4)
        for z in range(-28,28,4):
            for i in range(37):
                y = .4+i*.3
                for a,b in ([(0,1),(3,4)] if 8<=i<25 else [(0,4)]):
                    yield 'gold',block(s*12.55-.1,s*12.55+.1,y,y+.3,z+a,z+b)
            yield 'glass',block(s*12.55-.05,s*12.55+.05,2.8,7.9,z+1,z+3)
            for i in range(5):
                yield 'trim',block(s*12.69-.08,s*12.69+.08,2.8,7.9,z+1+i*.5,z+1.07+i*.5)
        for x in (6,9,12):
            yield 'mast',block(s*x-.31,s*x+.31,.4,9.5,-36.3,-35.7)
        yield 'plate',block(*sorted((s*4,s*12.4)),9.5,10,-36.4,-35.6)
    for z in (-36,-28.5,28.5):
        for i in range(-48,48):
            x = (i+.5)*.26
            if z==-36 and abs(x)<4.4:
                continue
            low = 10 if z==-36 else 5 if z<0 and abs(x)<2 else .4
            yield 'gold',block(x-.13,x+.13,low,18.6-.57*abs(x),z-.09,z+.09)
    for z in range(-28,29,2):
        yield 'tie',block(-4.56,4.56,15.85,16.15,z-.12,z+.12)
