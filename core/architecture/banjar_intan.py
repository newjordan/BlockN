"""Banjar Intan — imagined ulin court on the Barito. Y up, metres."""
import numpy as np
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def drawbore(loose=False):
    """Twin square drawpins. Loose tenon bores start 12 mm toward shoulder;
    assembled geometry idealises local compression to the cheek datum.
    """
    xs = [-.58,-.41,-.25,.25,.41,.58]
    ys = [11,11.52,11.72,12.3]
    zs = [-.65,-.32,.32,.65]
    yield 'tie',cut_stock([-8.6,*xs,8.6],ys,zs,lambda i,j,k:
                          not (k==1 and 1<=i<=5 or j==1 and i in (2,4)))
    d = .012 if loose else 0
    yield 'king',cut_stock([-.8,*xs,.8],[10.7,11.52+d,11.72+d,12.3,28],zs,
                           lambda i,j,k: j==3 or (k==1 and 1<=i<=5 and
                                                 not (j==1 and i in (2,4))))
    for x in (-.33,.33):
        yield 'pin',block(x-.08,x+.08,11.52,11.72,-.92,.92)


def profile(x):
    return 29-2*np.minimum(abs(x),8)-.36*np.maximum(abs(x)-8,0)


def plank(a,b,h,t,z,w):
    m = block(a,b,h,h+t,z,z+w)
    m.vertices[:,1] += profile(m.vertices[:,0])
    return m


def bent():
    yield from drawbore()
    for s in (-1,1):
        x = s*8
        yield 'mast',block(x-.54,x+.54,4,11,-.54,.54)
        for h in (4,5,9.9,10.7):
            yield 'gold',block(x-.61,x+.61,h,h+.24,-.61,.61)
        # Raking struts, vertical cuts at king and horizontal feet on tie.
        m = block(.8,6,0,1,-.3,.3)
        u,y,_ = m.vertices.T
        foot = u>5
        u[foot] += .58*y[foot]
        y[:] = 12.3+1.8*(6-u+.58*y)
        yield 'strut',m.apply_scale([s,1,1])
        yield 'porch',block(15*s-.32,15*s+.32,4,9.78,-.32,.32)


def canopy():
    for a in (-15,-8,0,8,15):
        if a==0:
            for b in (-.2,0):
                m = block(b,b+.2,28,29,-12,12)
                x,y,_ = m.vertices.T
                y[y>28] = profile(x[y>28])-.4
                yield "rail",m
            continue
        h = {8:12.3,15:9.78}[abs(a)]
        m = block(a-.2,a+.2,h,29,-12,12)
        x,y,_ = m.vertices.T
        top = y>28.9
        y[top] = profile(x[top])
        yield 'rail',m
    for s in (-1,1):
        for i in range(36):
            a,b = sorted((s*i/2,s*(i+1)/2))
            for j in range(48):
                z = -12+j/2
                tone = ('slate','smoke','coal')[(i+2*j)%3]
                yield 'gold' if j in (0,47) or i in (0,15,35) else tone,plank(a,b,0,.18,z,.5)
                if j%2==0:
                    yield 'red' if not j else 'rib',plank(a,b,-.4,.4,z+.4,.2)
        # Serrated gilded verge and pierced-look gable screen.
        for i in range(40):
            a,b = sorted((s*.2*i,s*.2*(i+1)))
            for end in (-1,1):
                z = end*11
                m = block(a,b,12.3,29,z-.08,z+.08)
                x,y,_ = m.vertices.T
                y[y>28] = profile(x[y>28])-.45
                yield ('red','gold','jade','jade')[i%4],m
        for end in (-1,1):
            z = 12*end
            for i in range(72):
                a,b = sorted((s*.25*i,s*.25*(i+1)))
                yield 'gold' if i%2 else 'red',plank(a,b,-.8-.38*(i%2),.98+.38*(i%2),z-.13,.26)
    yield 'ridge',block(-.25,.25,29.18,29.74,-12.3,12.3)


def court():
    for j in range(-5,6):
        z = 2*j
        yield from place(bent(),0,z)
        for x in (-15,-8,0,8,15):
            yield 'pile',block(x-.55,x+.55,-2,3,z-.55,z+.55)
        yield 'joist',block(-17,17,3,3.7,z-.4,z+.4)
    for i in range(68):
        yield 'board',block(-17+i*.5,-16.5+i*.5,3.7,4,-11,11)
    yield from canopy()
    for s in (-1,1):
        for i in range(80):
            z = -10+i*.25
            if abs(z)<2: continue
            yield 'jade' if i%5 else 'gold',block(15*s-.1,15*s+.1,4,6,z,z+.23)
            yield 'red',block(15*s-.08,15*s+.08,8.4-.2*(i%4),9.78,z,z+.24)
    # Audience faces the raised screen.
    for j in range(9):
        z = -8+2*j
        for x in (-4,0,3):
            yield 'mat',block(x-1.48,x+1.48,4,4.05,z-.85,z+.85)
            for k in (-1,1):
                if x:
                    yield 'cushion',block(x+k-.45,x+k+.45,4.05,4.3,z-.4,z+.4)
    yield 'dais',block(5,7.4,4,4.8,-4,4)
    for i in range(33):
        z = -4+.24*i
        yield 'gold' if i%4==0 else 'red',block(7,7.3,4.8,10-.27*(i%6),z,z+.24)
    for h in range(8):
        yield 'tread',block(-20.2+.4*h,-19.8+.4*h,0, .5*(h+1),-3,3)


def members():
    yield 'river',block(-61,61,-2,0,-51,51)
    yield from place(court(),0,0,1)
    for s in (-1,1):
        for z in (-16,16):
            for role,m in place(court(),s*31,z,1,.67):
                yield role,m.apply_translation([0,1.32,0])
        for j in range(13):
            x = s*(11+(j+.5)*12.63/13)
            yield 'board',block(x-6.315/13,x+6.315/13,3.65,4,-17,17)
            if j%4==0:
                for z in range(-16,17,4):
                    yield 'pile',block(x-.35,x+.35,-1,3.65,z-.35,z+.35)
