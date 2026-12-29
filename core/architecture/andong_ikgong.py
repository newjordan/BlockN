"""Andong Ikgong — imagined hillside seowon, three ascending courts. Y up."""
import numpy as np
from .woolhall import block, cut_stock
from .garan import slope


def capital(rake=.18):
    """Forked post head and swept wing. Two square drifts climb in opposite directions."""
    if not .08 <= rake <= .28:
        raise ValueError('drift rake')
    xs = [-.38,-.18,.18,.38]
    ys = [-.5,0,.27,.41,.68]
    zs = [-.38,-.27,-.13,.13,.27,.38]

    def tilt(m):
        x,y,z = m.vertices.T
        inside = (y>.25)&(y<.42)&(abs(z)<.3)
        y[inside] += rake*x[inside]*np.sign(z[inside])
        return m

    fork = cut_stock(xs,ys,zs,lambda i,j,k:j==0 or (i!=1 and not (j==2 and k%2)))
    yield 'fork',tilt(fork)
    wing = cut_stock(xs[1:3],ys[1:],[-2,-1.5,*zs,.96],
                     lambda i,j,k:not (j==1 and k in (3,5)))
    x,y,z = wing.vertices.T
    tip = z < -1
    y[tip] += (-z[tip]-1.5)*.7 + (.68-y[tip])*.64
    yield 'wing',tilt(wing)
    for s in (-1,1):
        yield 'drift',tilt(cut_stock([-.53,*xs,.53],ys[2:4],[s*.2-.07,s*.2+.07],lambda *_:True))


def hall(w,h,lift):
    for x in range(-w,w+1,4):
        for s in (-1,1):
            z = 4*s
            yield 'ishi',block(x-.66,x+.66,0,.4,z-.66,z+.66)
            yield 'pine',block(x-.38,x+.38,.4,h-.5,z-.38,z+.38)
            for role,m in capital():
                if s==1:
                    m.apply_transform(np.diag([-1,1,-1,1]))
                yield role,m.apply_translation((x,h,z))
            yield 'gold',block(x-.28,x+.28,h+.68,h+1,z-.28,z+.28)
            if x==w:
                continue
            yield 'jade',block(x+.38,x+3.62,h-1,h-.5,z-.16,z+.16)
            for i in range(12):
                a = x+.5+i*.27
                yield 'gold',block(a-.06,a+.06,h-.9,h-.6,z-.2,z+.2)
            if lift>1:
                yield 'sill',block(x+.38,x+3.62,lift-.64,lift-.2,z-.16,z+.16)
            if s>0 or abs(x+2)>w-4:
                yield 'plaster',block(x+.38,x+3.62,lift,h-1,z-.04,z+.04)
                for i in range(17):
                    a = x+.4+i*.2
                    yield 'renji',block(a-.02,a+.02,lift,h-1,z-.1,z-.04)
                for y in np.linspace(lift,h-1.08,13):
                    yield 'pine',block(x+.38,x+3.62,y,y+.08,z-.16,z-.1)
            elif lift>1 and abs(x+2)>2:
                yield 'pine',block(x+.38,x+3.62,lift+1,lift+1.15,z-.08,z+.08)
                for i in range(12):
                    a = x+.5+i*.27
                    yield 'sill',block(a-.04,a+.04,lift,lift+1,z-.05,z+.05)
        yield 'tie',block(x-.22,x+.22,h+1,h+1.4,-4.6,4.6)
        yield 'pine',block(x-.18,x+.18,h+1.4,h+3.8,-.18,.18)
        if x<w:
            for s in (-1,1):
                z = s*3.81
                yield "board",block(x+.38,x+3.62,lift-.2,lift,z-.19,z+.19)
            if lift>1:
                for i in range(4):
                    a = x+.5+i
                    yield "sill",block(a-.11,a+.11,lift-.56,lift-.2,-3.84,3.84)
            for i in range(16):
                a = x+i/4
                yield 'board',block(a,a+.25,lift-.2,lift,-3.62,3.62)
            for i in range(4):
                a = x+.5+i
                yield 'desk',block(a-.39,a+.39,lift,lift+.34,.8,1.32)
                yield 'paper',block(a-.28,a+.28,lift+.34,lift+.37,.9,1.22)
    for s in (-1,1):
        yield 'jade',block(-w-1,w+1,h+.68,h+1,s*5.18-.16,s*5.18+.16)
        yield 'sill',block(-w-1,w+1,h+1.4,h+1.68,s*4-.19,s*4+.19)
    yield 'sill',block(-w-1,w+1,h+3.8,h+4.08,-.19,.19)

    def roof(x,z):
        return h+1.9+.09*(abs(z)-4)**2-.24*(abs(z)-4)+.19*np.maximum(abs(x)-w,0)**2
    for i in range((2*w+4)*5):
        a = -w-2+i*.2
        for j in range(24):
            z = -6+j*.5
            yield slope('kawara' if i%2 else 'cap',a,a+.2,z,z+.5,roof,.14 if i%2 else .22)
            if i%4==0:
                yield slope('rafter',a,a+.15,z,z+.5,lambda x,z:roof(x,z)-.22,.22)
        yield slope('ridge',a,a+.2,-.2,.2,roof,.62)


def court(level):
    yield 'earth',block(-34,34,-9,-.3,-16,24)
    for i in range(-17,17):
        for j in range(-8,12):
            yield 'path' if abs(abs(i+.5)-8.5)<1.5 else 'sand',block(i*2,i*2+2,-.3,0,j*2,j*2+2)
    if level<2:
        for i in range(40):
            yield 'step',block(14,20,0,.2*(i+1),16+.2*i,16.2+.2*i)
    for role,m in hall(12,6+level,.2):
        yield role,m.apply_translation((0,0,9))
    for s in (-1,1):
        for role,m in hall(12,8,3.4):
            yield role,m.apply_transform([[0,0,s,26*s],[0,1,0,0],[-s,0,0,0],[0,0,0,1]])
        for i in range(17):
            a,b = sorted((s*(17.25+i*.25),s*(17.5+i*.25)))
            yield 'tread',block(a,b,0,.2*(i+1),.5,3.5)


def members():
    for level in range(3):
        for role,m in court(level):
            yield role,m.apply_translation((0,8*level,40*level))
