"""Posavina dance citadel. Four oak čardak towers around a raised kolo walk."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import brace, cut_stock


def corner(reverse=False):
    """Two full-depth tails; two transverse teeth lock the saddle against slip.

    Turn the cutting pattern through the diagonal on alternate courses.
    """
    x = [-.9,-.3,-.18,-.06,.06,.18,.3,5]
    y = [0,.14,.26,.4]
    def lower(i,j,k):
        return j < (2 if i in (2,4) else 1)
    for role,m in [('hook',cut_stock(x,y,[-.3,.3],lambda i,j,k: i in (0,6) or lower(i,j,k))),
                   ('socket',cut_stock(x[1:-1],y,[-.9,-.3,.3,5],
                                       lambda i,j,k: k!=1 or not lower(i+1,j,k)))]:
        if reverse:
            m.apply_transform(np.eye(4)[[2,1,0,3]])
        yield role,m


TURN = np.eye(4)
TURN[:3,:3] = [[0,0,-1],[0,1,0],[1,0,0]]


def side(level):
    for i in range(11):
        for role,m in corner(i%2):
            yield role,m.apply_translation([-6,.4*i,-6])
        if i>=7:
            yield 'lintel',block(-1,1,.4*i,.4*i+.4,-6.3,-5.7)
    yield 'beam',block(-8,8,4.4,4.7,-6.3,-5.7)
    for x in range(-8,8,2):
        if level==1 and x==0:
            continue
        if level==1 and x==-2:
            yield 'post',block(x-.14,x+.14,0,4.4,-8.14,-7.86)
            continue
        yield 'post',block(x-.14,x+.14,0,4.4,-8.14,-7.86)
        for s in (-1,1):
            yield 'brace',brace(x,3.4,-8,s*.84,1)
        yield 'rail',block(x+.14,x+1.86,1,1.15,-8.1,-7.9)
        for j in range(7):
            a = x+.28+.24*j
            yield 'pale',block(a-.065,a+.065,0,1,-8.06,-7.94)
            yield 'paint',block(a-.09,a+.09,.42,.62,-8.09,-7.91)
    yield 'frieze',block(-8,8,4.4,4.7,-8.15,-7.85)
    # Shingled skirt projects beyond the walk. The last becomes a steep hip.
    top = level==3
    rows = 48 if top else 7
    if top:
        yield 'seat',block(-8.3,8.3,5.1,5.355,-8.3,-8)
        for i in range(-8,9):
            r = 8.7-8.5*_W
            y = 4.9+1.65*(9-r)
            yield 'rafter',solid(np.column_stack((r*(i-.1+.2*_U)/9,y-.7+.7*_V,-r)))
    for j in range(rows):
        r = 9-(j+_W)*(8.8 if top else 2.4)/rows
        n = int(5*r.max())
        for i in range(n):
            x = r*(2*(i+_U)/n-1)
            y = (4.9+1.65*(9-r) if top else 4.3+.4*(9-r))+.11*_V
            yield 'kawara',solid(np.column_stack((x,y,-r)))


def tower():
    for x in range(-8,9,4):
        for z in range(-8,9,4):
            yield 'ishi',block(x-.6,x+.6,0,.6,z-.6,z+.6)
            yield 'pile',block(x-.35,x+.35,.6,3.6,z-.35,z+.35)
    for level in range(4):
        h = 4+4.8*level
        for rot in range(4):
            for role,m in side(level):
                yield role,m.apply_transform(np.linalg.matrix_power(TURN,rot)).apply_translation([0,h,0])
        for x in range(-8,9):
            yield 'joist',block(x-.13,x+.13,h-.4,h-.1,-8.3,8.3)
        for i in range(66):
            z = -8.25+i/4
            yield 'board',block(-8.25,8.25,h-.1,h,z,z+.25)
        for x in (-3,3):
            for z in (-3,3):
                yield 'pillar',block(x-.21,x+.21,h,h+4.4,z-.21,z+.21)
                for s in (-1,1):
                    yield 'brace',brace(x,h+3,z,s*1.35,1.4)
    for x in range(-8,9):
        yield 'joist',block(x-.13,x+.13,22.8,23.5,-8.3,8.3)
    yield 'spire',block(-.21,.21,23.5,40,-.21,.21)
    for j in range(5):
        w = .72-.12*j
        yield 'paint',block(-w,w,38+j*.36,38.36+j*.36,-w,w)


def walk():
    for x in range(-8,9,4):
        for z in (-2,2):
            yield 'pile',block(x-.25,x+.25,0,8.4,z-.25,z+.25)
            for s in (-1,1):
                yield 'brace',brace(x,6.4,z,1.68*s,2)
    for z in (-2,2):
        yield 'beam',block(-8.75,8.75,8.4,8.65,z-.22,z+.22)
        yield 'rail',block(-8.75,8.75,10,10.15,z-.11,z+.11)
    for i in range(70):
        x = -8.75+i/4
        yield 'board',block(x,x+.25,8.65,8.8,-2.3,2.3)
        for z in (-2,2):
            yield 'pale',block(x+.06,x+.19,8.8,10,z-.08,z+.08)


def members():
    for i in range(4):
        for build,offset in ((tower,[-17,0,-17]),(walk,[0,0,-17])):
            for role,m in build():
                yield role,m.apply_translation(offset).apply_transform(np.linalg.matrix_power(TURN,i))
