"""Batusangkar balai study: six saddle spans over a single stepped debating floor."""
import numpy as np
from .istano import panel, house
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


STATIONS = range(-48,49,4)


def crown():
    """Fork and ridge billet bored together. Drive tapered keys from opposite faces."""
    xs = [-.5,-.34,-.14,.14,.34,.5]
    ys = [-.65,0,.32,.52,.96]
    zs = [-.6,-.25,.25,.6]

    def taper(m):
        x,y,z = m.vertices.T
        y[y==.52] += (.08*z*np.sign(x))[y==.52]
        return m

    def bore(i,j):
        return i in (1,3) and j==2

    yield 'crotch',taper(cut_stock(xs,ys,zs,lambda i,j,k:
                                    (j==0 or k!=1) and not bore(i,j)))
    yield 'billet',taper(cut_stock(xs,ys,zs,lambda i,j,k:
                                    j>0 and k==1 and not bore(i,j)))
    for i in (1,3):
        yield 'drift',taper(cut_stock(xs[i:i+2],ys[2:4],[-.89,*zs,.89],lambda *p: True))


def seat(x):
    # Flat bearing lands at the bents; taller horns at the outer ends.
    u = abs((x+8)%16-8)
    return 23+(13+5*(abs(x)/48)**6)*max(0,1-max(0,u-.5)/7.5)**3


def ridge(x):
    a = np.floor(x/4)*4
    t = np.clip((x-a-.5)/3,0,1)
    return np.array([seat(i) for i in a])*(1-t)+np.array([seat(i+4) for i in a])*t


def canopy():
    for i in range(-194,194):
        x = (i+_U)/4
        h = ridge(x)
        if i%16 not in (14,15,0,1):
            yield 'spine',solid(np.column_stack((x,h+.96*_V,.5*_W-.25)))
        yield 'hood',solid(np.column_stack((x,h+.96+.16*_V,2*_W-1)))
        yield 'crest',solid(np.column_stack((x,h+1.12+.27*_V,.32*_W-.16)))
        for s in (-1,1):
            for j in range(20):
                v = (j+(_W if s>0 else 1-_W))/20
                z = s*(1+10*v)
                y = 15.32+(h+.96-15.32)*(1-v)**1.72
                yield ('ijuk','fibre','slate','ijuk')[i%4],solid(np.column_stack((x,y+.16*_V,z)))
                if i%4==0 or i in (-194,193):
                    yield 'rib',solid(np.column_stack((x,y-.32+.32*_V,z)))
    for x in range(-48,49,16):
        r = .16-.145*_V
        yield 'horn',solid(np.column_stack((x+r*(2*_U-1),seat(x)+1.39+3*_V,r*(2*_W-1))))


def bent(x):
    for z in range(-8,9,4):
        yield 'ishi',block(x-.62,x+.62,0,.4,z-.62,z+.62)
        yield 'stilt',block(x-.32,x+.32,.4,4,z-.32,z+.32)
        for h in (1,1.35,3.3,3.65):
            yield 'gilt',block(x-.36,x+.36,h,h+.12,z-.36,z+.36)
        if z:
            yield 'pillar',block(x-.23,x+.23,5,14.3,z-.23,z+.23)
    yield 'bearer',block(x-.3,x+.3,4,4.5,-8.7,8.7)
    yield 'tie',block(x-.5,x+.5,14.3,15,-11,11)
    h = seat(x)
    yield 'king',block(x-.38,x+.38,15,h-.65,-.38,.38)
    for role,m in crown():
        yield role,m.apply_translation([x,h,0])
    for s in (-1,1):
        yield 'shoe',block(x-.5,x+.5,h+.64,h+.96,min(s*.6,s),max(s*.6,s))
        # Fan struts follow the sampled rib soffit.
        for j in (4,9,14):
            v = (j+_W)/20 if s>0 else (j+1-_W)/20
            top = 15+(h-14.36)*(1-v)**1.72
            yield 'fanpost',solid(np.column_stack((x+.25*_U,15+(top-15)*_V,s*(1+10*v))))


def members():
    for x in STATIONS:
        yield from bent(x)
    yield from canopy()
    for j in range(-8,9):
        yield 'joist',block(-48.5,48.5,4.5,4.84,j-.15,j+.15)
    for j in range(-34,34):
        yield 'board',block(-48.5,48.5,4.84,5,j/4,(j+1)/4)
    for s in (-1,1):
        for x in range(-46,47,4):
            if s>0 or abs(x)>2:
                yield from panel(x,8*s,5,14.3,s)
        for z in range(-6,7,4):
            for role,m in panel(z,-s*48,5,14.3,-s):
                m.vertices = m.vertices @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
                yield role,m
        for j in range(5):
            a = s*(34+j*.45)
            yield 'dais',block(min(a,48*s),max(a,48*s),5+.2*j,5.2+.2*j,-3.6,3.6)
        for x in range(-30,31,4):
            for j in range(14):
                yield 'mat',block(x-1.8,x+1.8,5,5.08,2.6*s+j*.15-1,2.6*s+j*.15-.86)
        for j in range(25):
            z = -16+.3*j
            yield 'tread',block(3*s-1,3*s+1,.2*j,.2*(j+1),z,z+.3)
            for dx in (-.91,.91):
                x = 3*s+dx
                yield 'rail',block(x-.07,x+.07,.2*j+1,.2*j+1.2,z,z+.3)
                yield 'pale',block(x-.05,x+.05,.2*j+.2,.2*j+1,z+.1,z+.2)
    grain = list(house(True))
    for s in (-1,1):
        for j in range(3):
            for role,m in grain:
                yield role,m.copy().apply_translation([s*(21+14*j),0,-24-5*j])
