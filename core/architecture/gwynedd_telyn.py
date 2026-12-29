"""Gwynedd Telyn — speculative Welsh harp auditorium, metres, Y up."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope


BENTS = range(-36,37,4)


def ridge(z):
    z = np.where(abs(z-4*np.round(z/4))<=.5,4*np.round(z/4),z)
    return 27-6*np.sin(np.pi*z/48)+7*(z/40)**4


def skin(x,z):
    return ridge(z)-(ridge(z)-9)*abs(x)/18


def cruck(h,p=.13):
    """Whole oak blades, halved over the last two metres; opposed square drifts."""
    if not .08<=p<=.2:
        raise ValueError('drift half width')
    xs = [-1,-.44-p,-.44+p,.44-p,.44+p,1]
    ys = [h-1.6,h-1.15-p,h-1.15+p,h-.45-p,h-.45+p,h]
    for s in (-1,1):
        # Outer end grows down out of the lap, on both faces of the bent.
        axis = list(range(-16,-1))+xs if s<0 else xs+list(range(2,17))
        def keep(i,j,k):
            a = i-15 if s<0 else i
            return not 0<=a<5 or (k==(s>0) and (a,j) not in ((1,1),(3,3)))
        m = cut_stock(axis,ys,[-.48,0,.48],keep)
        x,y,z = m.vertices.T
        u = np.maximum(0,abs(x)-1)/15
        y -= (h-5)*u**1.32 + 2.9*u
        yield 'blade',m
    for x,y in ((-.44,h-1.15),(.44,h-.45)):
        yield 'peg',block(x-p,x+p,y-p,y+p,-.72,.72)


def members():
    yield 'ground',block(-28,28,-2,-.65,-48,48)
    for j in range(210):
        z = -42+j*.4
        yield 'deck',block(-20,20,-.65,0,z,z+.4)
    for z in BENTS:
        h = ridge(z)-3
        for role,m in cruck(h):
            yield role,m.apply_translation([0,0,z])
        for s in (-1,1):
            x = s*16
            yield 'ishi',block(x-.8,x+.8,0,.5,z-.8,z+.8)
            yield 'post',block(x-.3,x+.3,0,8.4,z+.8,z+1.26)
            yield 'plate',block(x-.3,x+.3,9,9.4,z-2,z+2)
            m = block(x-.24,x+.24,9.4,10,z,z+.32)
            a,b,c = m.vertices.T
            b[b>9.4] = skin(a,c)[b>9.4]-.4
            yield 'post',m
        yield 'tie',block(-16.3,16.3,8.4,9,z+.8,z+1.26)
    # The soundboard runs along the nave. String lengths follow the ridge wave.
    for j in range(-72,72):
        z = j*.5
        yield 'sound',block(-.31,.31,9,9.5,z,z+.5)
        yield slope('rail',-.25,.25,z,z+.5,lambda x,w:ridge(w)-5,.4)
        top = (ridge(z)+ridge(z+.5))/2-5
        yield 'string',block(-.045,.045,9.5,top,z+.205,z+.295)
        if j%8 not in (0,7):
            yield slope('web',-.2,.2,z,z+.5,lambda x,w:ridge(w)-4.6,1.6)
    for j in range(-80,80):
        z = j*.5
        yield slope('ridge',-.32,.32,z,z+.5,lambda x,w:ridge(w)-3,3.55)
        for s in (-1,1):
            for i in range(36):
                a,b = sorted((s*i*.5,s*(i+1)*.5))
                role = 'gold' if i==35 else 'glass' if i in (3,4,5) and j%8 else 'kawara'
                yield slope(role,a,b,z,z+.5,skin,.19)
                if j%8==0:
                    yield slope('rafter',a,b,z,z+.32,lambda x,w:skin(x,w)-.4,.4)
            if -72<=j<72:
                x = 16.7*s
                for k in range(18):
                    role = 'glass' if k>5 and j%8 else ('red','paint')[j%2]
                    yield role,block(x-.11,x+.11,k*.5,k*.5+.5,z,z+.5)
    for end in (-37,37):
        for i in range(-64,64):
            x = i*.25
            y = 6 if -12<=i<12 else 0
            yield 'gable',block(x,x+.25,y,9,end,end+.22)
            m = block(x,x+.25,9,10,end,end+.22)
            a,b,c = m.vertices.T
            b[b>9] = skin(a,c)[b>9]
            yield ('red' if i%4==0 else 'glass'),m
        for i in range(-32,32):
            a = i*.5
            yield slope('gold',a,a+.5,end-.25,end+.45,lambda x,w:skin(x,w)-1, .45)
    for j in range(9):
        yield 'stage',block(-13+j*.6,13-j*.6,j*.32,j*.32+.32,-35,-16-j*1.4)
    for s in (-1,1):
        for row in range(38):
            z = -12+row*1.2
            a,b = sorted((s*2,s*12))
            yield 'seat',block(a,b,.48,.62,z,z+.54)
            yield 'red',block(a,b,.62,1.12,z+.44,z+.54)
            for i in range(6):
                x = s*(2.2+1.9*i)
                yield 'leg',block(x-.1,x+.1,0,.48,z,z+.54)
