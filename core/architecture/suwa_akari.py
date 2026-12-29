"""Suwa Akari — imagined ice procession through three hinoki galleries. Y up, metres."""
from math import pi, sqrt
from trimesh.transformations import rotation_matrix
from .garan import place
from .nagahama import roof, SIGNS
from .woolhall import block, cut_stock

LANES = range(-40,41,16)
BRIDGES = (-24,0,24)


def scissors(w=.34):
    """Orthogonal half laps in the diagonal frame; square through-drift along X."""
    grid = [-w,-.09,.09,w]
    length = [-sqrt(32),*grid,sqrt(32)]
    turn = rotation_matrix(pi/4,[1,0,0])
    for name,ys,zs in [('rise',length,grid),('fall',grid,length)]:
        def keep(i,j,k):
            return (j!=2 or k!=1) and (i==0 or j in (0,4)) if name=='rise' else (
                (j!=1 or k!=2) and (i==1 or k in (0,4)))
        yield name,cut_stock([-.28,0,.28],ys,zs,keep).apply_transform(turn)
    yield 'drift',block(-.49,.49,-.09,.09,-.09,.09).apply_transform(turn)


def bridge(h):
    for x in range(-48,49,16):
        for r,m in scissors():
            yield r,m.apply_translation([x,5,0])
        for s in SIGNS:
            z = 4*s
            yield 'ishi',block(x-.94,x+.94,-2,.66,z-.94,z+.94)
            yield 'pier',block(x-.47,x+.47,.66,9.4,z-.47,z+.47)
            yield 'gold',block(x-.55,x+.55,8.32,8.6,z-.55,z+.55)
        yield 'sill',block(x-.58,x+.58,9.4,10,-5,5)
    for z in range(-4,5):
        yield 'lintel',block(-49,49,10,11,z-.26,z+.26)
    for i in range(392):
        yield 'board',block(i/4-49,i/4-48.75,11,11.26,-4.8,4.8)
    for s in SIGNS:
        z = s*4
        for x in range(-48,49,4):
            yield 'red',block(x-.23,x+.23,11.26,h-1,z-.23,z+.23)
            for k in range(3):
                y,w = h-1+.26*k,.47+.44*k
                yield 'gold' if k==1 else 'red',block(x-w,x+w,y,y+.26,z-.35,z+.35)
            if x==48:
                continue
            yield 'seat',block(x+.48,x+3.52,11.26,11.75,2.5*s-.32,2.5*s+.32)
            for i in range(1,16):
                a = x+i/4
                yield 'renji',block(a-.04,a+.04,11.26,12.42,z-.06,z+.06)
                if i%4==2:
                    yield 'amber',block(a-.3,a+.3,h-2.42,h-1.22,z-.3,z+.3)
                    yield 'ink',block(a-.14,a+.14,h-1.22,h-.22,z-.14,z+.14)
        yield 'red',block(-49,49,12.42,12.58,z-.12,z+.12)
        yield 'lintel',block(-49,49,h-.22,h+.18,z-.27,z+.27)
    for x in range(-48,49,4):
        yield 'tie',block(x-.21,x+.21,h+.18,h+.6,-6,6)
    yield from place(roof(6,50,h,5,18,192),0,0,1)


def barge():
    yield 'keel',block(-1.7,1.7,.32,.6,-6,6)
    for s in SIGNS:
        yield 'runner',block(1.4*s-.12,1.4*s+.12,0,.32,-6,6)
        for j in range(4):
            rail = block(-1,1,.6+.16*j,.76+.16*j,-6,6)
            rail.vertices[:,0] = rail.vertices[:,0]*.1+s*(1.76+.08*j)

            yield 'red',rail
    for i in range(48):
        yield 'board',block(-2,2,.6,.82,i/4-6,i/4-5.75)
    for z in range(-4,5,2):
        height = 7-abs(z)*.85
        yield 'ink',block(-.16,.16,.82,height,z-.16,z+.16)
        for k in range(int(height)-1):
            y = 1+k
            yield 'amber' if k%3 else 'coral',block(-.76,.76,y,y+.89,z-.76,z+.76)
            yield 'ink',block(-.8,.8,y+.89,y+1,z-.8,z+.8)
            for s in SIGNS:
                for t in SIGNS:
                    yield 'gold',block(.76*s-.05,.76*s+.05,y,y+.89,z+.76*t-.05,z+.76*t+.05)


def action():
    for i,x in enumerate(LANES):
        yield from place(barge(),x,(-1)**i*36)


def members():
    for x in range(-56,56,4):
        yield 'ice',block(x,x+4,-2,0,-46,46)
    for z in BRIDGES:
        yield from place(bridge(21 if not z else 17),0,z)
    for s in SIGNS:
        x = 52*s
        for i in range(57):
            yield 'tread',block(x-3,x+3,0,11.26-.197*i,-29-.28*(i+1),-29-.28*i)
        yield 'ishi',block(x-3,x+3,0,11.26,-29,29)
    yield from action()
