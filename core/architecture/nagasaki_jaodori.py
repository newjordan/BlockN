"""Ja-odori: speculative Kunchi dance halls. Five waves of diagonally braced frames, Y up."""
from math import atan2, cos, hypot, pi, sin
import trimesh
from .garan import place, slope
from .kigumi import block
from .woolhall import brace, cut_stock


def eye(direction, angle, lo, hi):
    """Round nose, straight shoulder 850 mm back. Axis along local Z."""
    m = trimesh.creation.annulus(.157,.4,height=hi-lo,sections=32)
    for p in m.vertices:
        x,y,z = p
        if x*direction>1e-7 and hypot(x,y)>.3:
            t = atan2(y,abs(x))*16/pi
            p[0] = direction*.85*min(1,(8-abs(t))/4)
            p[1] = .4*max(-1,min(1,t/4))
    m.apply_translation([0,0,(hi+lo)/2])
    return m.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))


def knuckle(left,right,diagonal,side):
    for lo,hi in [(-.42,-.21),(.21,.42)]:
        yield 'fork',eye(-1,left,lo,hi)
    yield 'leaf',eye(1,right,-.2,.2)
    yield 'webeye',eye(side,diagonal,.43,.63)
    yield 'struteye',eye(side,pi/2,.64,.84)
    yield 'head',trimesh.creation.cylinder(.24,.1,sections=32).apply_translation([0,0,.89])
    yield 'axle',trimesh.creation.cylinder(.15,1.26,sections=32).apply_translation([0,0,.21])
    # Squared projecting tail inscribed in the journal; cotter bears against front leaf.
    yield 'tail',cut_stock([-.1,.1],[-.1,-.04,.04,.1],[-.74,-.55,-.43,-.42],
                          lambda i,j,k: (j,k)!=(1,1))
    yield 'cotter',block(-.31,.31,-.04,.04,-.55,-.43)


def link(dy,web=False):
    run = hypot(6,dy)
    lo,hi = (.43,.63) if web else (-.42,.42)
    m = block(.85,run-.85,-.4,.4,lo,hi)
    return ('web' if web else 'chord'),m.apply_transform(
        trimesh.transformations.rotation_matrix(atan2(dy,6),[0,0,1]))


def wave(i,k):
    return 12+2*(2-abs(k))+4*cos(i*pi/5+k*pi/3)


def frame(i,k,z):
    x,y = i*6,wave(i,k)
    before,after = y-wave(i-1,k),wave(i+1,k)-y
    for level in (0,3):
        # Upper and lower pins share one diagonal per bay.
        side = 1 if level==0 else -1
        dy = after+3 if side==1 else before+3
        for role,m in knuckle(atan2(before,6),atan2(after,6),atan2(dy,6),side):
            yield role,m.apply_translation([x,y+level,z])
        if i<8:
            role,m = link(after)
            yield role,m.apply_translation([x,y+level,z])
            if not level:
                role,m = link(dy,True)
                yield role,m.apply_translation([x,y,z])
    yield 'strut',block(x-.4,x+.4,y+.85,y+2.15,z+.64,z+.84)
    yield 'ishi',block(x-.76,x+.76,-.6,0,z-.76,z+.76)
    yield 'hashira',block(x-.37,x+.37,0,y-1.4,z-.37,z+.37)
    for s in (-1,1):
        yield 'knee',brace(x,y-3.8,z,s*1.6,2.4)
    yield 'hijiki',block(x-1.9,x+1.9,y-1.4,y-1,z-.46,z+.46)


def hall(k):
    for i in range(-8,9):
        x,y = i*6,wave(i,k)
        for z in (-5,5):
            yield from frame(i,k,z)
        yield 'tie',block(x-.32,x+.32,y-1,y-.4,-6,6)
        yield 'beam',block(x-.32,x+.32,y+3.4,y+3.9,-7,7)
        for j in range(-6,7):
            h = y+4+(7-abs(j))**2*.065
            yield 'king',block(x-.17,x+.17,y+3.9,h,j-.17,j+.17)
        if i==8:
            continue
        dy = wave(i+1,k)-y
        def roof(u,v):
            return y+4+dy*(u-x)/6+(7-abs(v))**2*.065
        for j in range(-7,7):
            for a in range(24):
                role = 'jade' if (a+j)%6 else 'scale'
                yield slope(role,x+a/4,x+(a+1)/4,j,j+1,roof,.18)
            yield slope('rib',x,x+6,j,j+.16,lambda u,v:roof(u,v)+.18,.11)
        yield slope('ridge',x,x+6,-.24,.24,lambda u,v:roof(u,0)+.29,.42)
        for s in (-1,1):
            z = s*5
            yield 'rail',block(x,x+6,1.1,1.27,z-.14,z+.14)
            for j in range(1,12):
                a = x+j*.5
                yield 'baluster',block(a-.06,a+.06,0,1.1,z-.06,z+.06)
                h = y-1.5+dy*j/12
                yield 'cord',block(a-.03,a+.03,h,h+.5,z-.03,z+.03)
                yield 'lamp' if j%3 else 'gold',block(a-.21,a+.21,h-.82,h,z-.21,z+.21)
                yield 'ink',block(a-.14,a+.14,h-.91,h-.82,z-.14,z+.14)
            yield slope('hanger',x,x+6,z-.12,z+.12,lambda u,v:y-1+dy*(u-x)/6,.14)
    for j in range(-24,24):
        yield 'board',block(-49,49,-.26,0,j/4,(j+1)/4)


def members():
    for k in range(-2,3):
        yield from place(hall(k),0,k*17)
    for s in (-1,1):
        for j in range(-160,160):
            yield 'board',block(*sorted((49*s,57*s)),-.26,0,j/4,(j+1)/4)
