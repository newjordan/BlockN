"""Terengganu-inspired seven-house istana. Interpretive drop-in floor locks, metres Y up."""
import numpy as np
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def lock():
    # Leave an unbroken lower chord and a central spine between mirrored pockets.
    def flare(m):
        x,_,z = m.vertices.T
        z[(abs(abs(x)-.12)<1e-8) & (abs(z)<.2)] *= 1.75
        return m
    yield 'spine',flare(cut_stock([-.6,-.12,.12,.6],[3,3.4,3.9],[-2,-.16,.16,2],
                                  lambda i,j,k: j==0 or i==1 or k!=1))
    for s in (-1,1):
        xs = sorted([s*.12,s*.6,s*6])
        yield 'west' if s<0 else 'east',flare(cut_stock(xs,[3.4,3.9],[-.16,.16],lambda *_: True))


def hall(n):
    depth = 18-2*n
    height = 12-n
    rise = 11-1.5*n
    def pitch(x,z):
        return height+rise*np.maximum(0,1-abs(x)/4)-.45*np.maximum(0,abs(x)-4)

    for z in range(-depth,depth+1,4):
        yield from place(lock(),0,z)
        for x in (-4,0,4):
            yield 'ishi',block(x-.52,x+.52,0,.45,z-.52,z+.52)
            yield 'stilt',block(x-.29,x+.29,.45,3 if not x else 3.4,z-.29,z+.29)
            if x:
                yield 'post',block(x-.19,x+.19,4.1,height-.6,z-.19,z+.19)
                for y in (4.2,height-1.1):
                    yield 'gold',block(x-.24,x+.24,y,y+.14,z-.24,z+.24)
                yield 'brace',timber((x,1.5,z),(x*.58,3.4,z),.105)
                yield 'brace',timber((x,height-2.6,z),(x*.5,height-.6,z),.12)
        yield 'tie',block(-4.3,4.3,height-.6,height-.28,z-.16,z+.16)
        for x in (-4,-2,0,2,4):
            if abs(x)<4:
                yield 'king',block(x-.12,x+.12,height-.28,pitch(x,z)-.28,z-.12,z+.12)
            if z==-depth:
                yield 'purlin',block(x-.13,x+.13,pitch(x,z)-.28,pitch(x,z),-depth-2,depth+2)
        if z==depth:
            continue
        for s in (-1,1):
            for y in (4.1,5.35,height-2):
                yield 'rail',block(s*4-.09,s*4+.09,y,y+.13,z+.19,z+3.81)
            for j in range(15):
                t = z+.32+j*.24
                yield 'jade',block(s*4-.045,s*4+.045,4.23,5.35,t-.05,t+.05)
                yield 'screen',block(s*4-.06,s*4+.06,height-1.87,height-.6,t-.105,t+.105)
    for j in range(24):
        x = -6+j*.5
        for z in range(-depth,depth,4):
            yield 'board',block(x,x+.5,3.9,4.1,z-2*(z==-depth),z+4+2*(z+4==depth))
    for s in (-1,1):
        end = s*(depth+1.7)
        yield 'gabletie',block(-4,4,height-.32,height,end-.13,end+.13)
        for j in range(-19,20):
            x = j*.2
            yield 'screen',block(x-.09,x+.09,height,pitch(x,0),end-.05,end+.05)
            if j%2==0:
                yield 'gold',timber((0,height,end+s*.12),(x,pitch(x,0),end+s*.12),.045)
        for side in (-1,1):
            yield 'gold',timber((side*4,height,end+s*.22),(-side*.54,height+rise*1.135,end+s*.22),.11)
        for i in range(48):
            x = -5.875+i*.25
            y = pitch(x,0)
            yield 'pendant',block(x-.11,x+.11,y-.34-.14*(i%2),y+.12,end+s*.25-.05,end+s*.25+.05)
        for j in range(20):
            a,b = sorted(s*(min(k,16)*.25+max(0,k-16)*.5) for k in (j,j+1))
            for k in range(2*depth+4):
                t = k-depth-2
                yield slope('rafter',a,b,t,t+.11,pitch,.19)

            for k in range(4*depth+8):
                t = k*.5-depth-2
                yield slope('clay' if (j+k)%4 else 'ochre',a,b,t,t+.5,lambda x,z:pitch(x,z)+.19,.12)
    yield 'ridge',block(-.18,.18,height+rise+.31,height+rise+.58,-depth-2,depth+2)
    for i in range(20):
        z = -depth-2-.34*i
        yield 'tread',block(-2,2,3.895-.205*i,4.1-.205*i,z-.34,z)
    for s in (-1,1):
        for h in (0,1.2):
            yield 'rail',timber((s*1.92,3.92+h,-depth-2),(s*1.92,.025+h,-depth-8.46),.09)
        for i in range(0,20,3):
            z = -depth-2-.34*i
            yield 'jade',block(s*1.92-.06,s*1.92+.06,4.1-.205*i,5.12-.205*i,z-.12,z)


def members():
    for i in range(-3,4):
        yield from place(hall(abs(i)),12*i,0)
