"""Shizuoka Cha — imagined aerial tea exchange. Fixed polygonal track, metres Y up."""
from math import cos, sin, pi
from .garan import place
from .woolhall import block, cut_stock, brace

LANES = (-18,-6,6,18)
START = (-44,-14,14,44)


def height(x):
    if abs(x)>=47:
        return 30+(.22*48 if x>0 else -.22*48)
    return 30+.22*x-2.5*(1-(x/48)**2)


def saddle(t=.08):
    """Hinoki trestle: top-open cable seat and two cross-driven tusks."""
    tie = cut_stock([-.36,.36],[18.2,18.5,18.74,19,19.2],
                    [-3,-2.68,-2.46,-.1,.1,2.46,2.68,3],
                    lambda i,j,k: not (j==3 and k==3 or j==1 and k in (1,5)))
    for s in (-1,1):
        z = 2*s
        yield 'mast',cut_stock([-.55,-.36,.36,.55],[0,18.2,19.2,20],[z-.46,z+.46],
                               lambda i,j,k: j!=1 or i!=1)
        key = block(-.85,.85,18.5,18.74,2.57*s-.11,2.57*s+.11)
        for m in (key,tie):
            x,y,b = m.vertices.T
            mask = abs(b-s*2.68)<1e-7
            b[mask] += s*t*x[mask]
        yield 'kusabi',key
    yield 'saddle',tie


def basket():
    yield 'shoe',block(-.3,.3,.2,.38,-.25,.25)
    for s in (-1,1):
        yield 'gold',block(-.08,.08,-.4,.2,.19*s-.05,.19*s+.05)
        yield from place([('red',brace(.93*s,-1.65,0,-.74*s,1.25))],0,0,1)
    yield 'board',block(-.91,.91,-2.7,-2.54,-.91,.91)
    for j in range(32):
        for a,b,r in [(-2.54,-1.58,.87),(-2.4,-2.31,.95),(-1.74,-1.65,.95)]:
            m = block(0,1,a,b,r,r+.08)
            for v in m.vertices:
                angle = (j+v[0])*pi/16
                v[0],v[2] = v[2]*sin(angle),v[2]*cos(angle)
            yield 'board' if r<.9 else 'red',m
    yield 'tea',block(-.61,.61,-2.54,-1.53,-.61,.61)


def action():
    for x,z in zip(START,LANES):
        for role,m in basket():
            yield role,m.apply_translation((x,height(x),z))


def hall():
    for j in range(125):
        yield 'board',block(-6,6,0,.25,-25+j*.4,-24.6+j*.4)
    for z in range(-24,25,4):
        for s in (-1,1):
            x = 5*s
            yield 'post',block(x-.25,x+.25,.25,6,z-.25,z+.25)
            yield 'red',brace(x,4,z,-2*s,2)
            yield 'shinbashira',brace(6*s,6.5,z,-6*s,4)
        yield 'nuki',block(-6,6,6,6.5,z-.22,z+.22)
        yield 'red',block(-.18,.18,6.5,10.5,z-.18,z+.18)
    for s in (-1,1):
        for j in range(13):
            for k in range(104):
                m = block(.5*j,.5*j+.5,0,.17,k*.5-26,k*.5-25.5)
                x,y,z = m.vertices.T
                y += 10.55-x*2/3+.86*(z/26)**10*x/6.5
                yield from place([('kawara',m)],0,0,s+1)
        for j in range(12):
            z = j*4-22
            x = 3*s
            for u in (-.8,.8):
                for v in (-1.5,1.5):
                    yield 'post',block(x+u-.06,x+u+.06,.25,3.9,z+v-.06,z+v+.06)
            for i in range(6):
                h = .7+i*.6
                yield 'tread',block(x-.74,x+.74,h,h+.09,z-1.58,z+1.58)
                for k in range(6):
                    yield 'tea',block(x-.71,x+.71,h+.09,h+.21,z-1.46+k*.5,z-1.04+k*.5)
            for k in range(13):
                yield 'renji',block(s*5-.05,s*5+.05,.25,6,z-1.69+k*.27,z-1.61+k*.27)
    yield 'ridge',block(-.22,.22,10.72,11,-26,26)


def members():
    for x in range(-36,37,18):
        h = 11+.22*x
        yield 'earth',block(x-9,x+9,-1,h,-32,32)
        for r,m in hall():
            yield r,m.apply_translation((x,h,0))
        for s in (-1,1):
            for j in range(36):
                for k in range(4):
                    yield 'hedge',block(x-9+j*.5,x-8.51+j*.5,h,h+.95,(27+k)*s-.43,(27+k)*s+.43)
    for z in LANES:
        for x in (-48,48):
            h = 11+.22*x
            yield 'ishi',block(x-3,x+3,-1,h,z-3,z+3)
            for r,m in saddle():
                yield r,m.apply_translation((x,h,z))
            for i in range(6):
                yield from place([('red',brace((-1)**i*1.54,h+3*i,0,(-1)**(i+1)*3.08,3))],x,z,1)
        for x in range(-48,48):
            m = block(x,x+1,0,.2,z-.1,z+.1)
            for v in m.vertices:
                v[1] += height(v[0])
            yield 'cable',m
    yield from action()
