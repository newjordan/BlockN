"""Aomori Fuyu — imagined snow festival, antiphonal drum hall. Metres, Y up."""
from math import sin, cos, tau
import trimesh
from .awa_fusuma import pavilion
from .bonsho import rod
from .garan import place
from .mino import sleeve
from .woolhall import cut_stock, block

BAYS = range(-48,49,8)
PIVOTS = [(x,11,s*2.9) for x in BAYS for s in (-1,1)]


def clevis():
    """Dead axle retained by opposed tapered tusks against the outer faces."""
    xs = [-1.6,-1.32,-1.1,-.6,.6,1.1,1.32,1.6]
    ys = [-.24,.24]
    zs = [-.24,-.1,.1,.24]
    shaft = cut_stock(xs,ys,zs,lambda i,j,k:not (i in (1,5) and k==1))
    def taper(m):
        x,y,z = m.vertices.T
        lip = abs(abs(x)-1.32)<1e-7
        x[lip] *= 1+.08*y[lip]
        return m
    yield 'shaft',taper(shaft)
    for i in (1,5):
        yield 'tusk',taper(cut_stock(xs[i:i+2],[-.64,*ys,.64],zs[1:3],lambda *p:True))
        yield 'cheek',cut_stock(xs[2:4] if i==1 else xs[4:6],[-.56,*ys,2],
                                [-.52,-.24,.24,.52],lambda i,j,k:j!=1 or k!=1)
    yield 'bush',sleeve(1.2,.24,.42,True)


def pendulum():
    yield 'eye',sleeve(1.12,.43,.66,False,True)
    yield 'arm',block(-.23,.23,-6.3,-.66,-.23,.23)
    yield 'felt',trimesh.creation.icosphere(subdivisions=2,radius=.8).apply_translation([0,-7,0])
    for j in range(6):
        y = -6.25+.22*j
        yield 'wrap',block(-.26,.26,y,y+.1,-.26,.26)


def wave():
    for p in PIVOTS:
        for r,m in pendulum():
            yield r,m.apply_translation(p)


def odaiko():
    profile = [(2.8,-2),(3.14,-1.35),(3.37,0),(3.14,1.35),(2.8,2),
               (2.6,2),(2.94,1.35),(3.17,0),(2.94,-1.35),(2.6,-2),(2.8,-2)]
    yield 'lacquer',trimesh.creation.revolve(profile,sections=64).apply_translation([0,4,0])
    for s in (-1,1):
        yield 'hide',rod((0,4,2*s),(0,4,2.1*s),2.8)
        for j in range(48):
            a = j*tau/48
            x,y = 2.58*cos(a),4+2.58*sin(a)
            yield 'gold',rod((x,y,2.1*s),(x,y,2.19*s),.078)
        for t in (-1,1):
            yield 'cradle',rod((2.65*t,0,s),(1.56*t,1.52,s),.32)
            yield 'red',block(3.72*t-.22,3.72*t+.22,0,13,s*2.9-.24,s*2.9+.24)
        yield 'nuki',block(-4,4,13,13.68,s*2.9-.54,s*2.9+.54)


def members():
    yield 'snow',block(-62,62,-2,-1,-28,28)
    yield 'base',block(-55,55,-1,-.25,-17,17)
    for i in range(-110,110):
        yield 'board',block(i*.5,i*.5+.5,-.25,0,-17,17)
    yield from pavilion(55,18,16,10,43)
    for x in BAYS:
        yield from place(odaiko(),x,0)
        for s in (-1,1):
            for j in range(9):
                y = 13.68+.18*j
                yield 'gold' if j%4==0 else 'red',block(x-4,x+4,y,y+.14,s*2.9-.12,s*2.9+.12)
            for j in range(5):
                a = x+1.4*(j-2)
                h = 10+.45*abs(j-2)
                yield 'cord',rod((a,15.6,s*15),(a,h,s*15),.05)
                yield 'lamp',rod((a,h,s*15),(a,h-1.9,s*15),.56)
                for b in (h,h-1.9):
                    yield 'cap',rod((a,b,s*15),(a,b+.12,s*15),.58)
    for p in PIVOTS:
        for r,m in clevis():
            yield r,m.apply_translation(p)
    yield from wave()
