"""Sao — imagined South Sulawesi royal stilt court. Metres, Y up."""
import numpy as np
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def landing(pitch=.12):
    """Two through mortises; outer tusks drive down flush against the piles."""
    rail = cut_stock([-3.5,-3.06,-2.8,2.8,3.06,3.5],[2.2,2.8],[-.24,-.12,.12,.24],
                     lambda i,j,k: k!=1 or i not in (1,3))
    x,y,z = rail.vertices.T
    mask = abs(x)==3.06
    x[mask] += np.sign(x[mask])*pitch*(y[mask]-2.5)
    yield 'bearer',rail
    for s in (-1,1):
        yield 'pier',cut_stock([s*2.4-.4,s*2.4+.4],[-.5,2.2,2.8,4.2],[-.4,-.24,.24,.4],
                               lambda i,j,k: j!=1 or k!=1)
        key = block(*sorted([s*2.8,s*3.06]),1.9,3.1,-.12,.12)
        x,y,z = key.vertices.T
        x[abs(x)>3] += s*pitch*(y[abs(x)>3]-2.5)
        yield 'tusk',key


def stairs():
    for z in (-24.5,-22.5):
        yield from place(landing(),0,z)
    for j in range(12):
        yield 'landing',block(-2,2,2.8,3,-25+j/4,-24.75+j/4)
    for h,z in [(0,-31),(3,-22)]:
        for j in range(15):
            yield 'step',block(-1.95,1.95,h+j*.2,h+(j+1)*.2,z+j*.4,z+(j+1)*.4)
        for s in (-1,1):
            for x in (1.5,1.9):
                d = -.1 if x==1.5 else 1.1
                yield 'stringer',timber((s*x,h+d,z),(s*x,h+d+3,z+6),.14)
            for i in range(15):
                a = h+.2*i
                yield 'rail',block(s*1.9-.05,s*1.9+.05,a+.2,a+1.2,z+.4*i+.15,z+.4*i+.25)


def hall():
    yield from stairs()
    for z in range(-15,16,5):
        for x in range(-8,9,4):
            yield 'pile',block(x-.32,x+.32,-.5,5.6,z-.32,z+.32)
            if abs(x)==8:
                yield 'post',block(x-.28,x+.28,6,11.5,z-.28,z+.28)
        yield 'tie',block(-9,9,11.5,12,z-.28,z+.28)
        yield 'king',block(-.25,.25,12,21.6,z-.25,z+.25)
        for s in (-1,1):
            yield 'brace',timber((s*6,12,z),(0,19,z),.18)
            yield 'brace',timber((s*8,1,z),(s*4,5.6,z),.15)
            yield 'rafter',timber((0,21.7,z),(s*10,9.7,z),.18)
    for i in range(-32,32):
        yield 'deck',block(-9,9,5.6,6,i/2,i/2+.5)
    yield 'ridge',block(-.24,.24,21.6,22.6,-18.5,18.5)
    for s in (-1,1):
        for i in range(20):
            a,b = sorted([s*i/2,s*(i+1)/2])
            for j in range(-36,36):
                yield slope(('clay','umber','clay','russet')[(j+i//5)%4],a,b,j/2,j/2+.5,
                            lambda x,z:22-1.2*abs(x),.24)
        for j in range(-30,30):
            for a,b in ([(6,7.4),(10,11.5)] if j%10 in range(2,8) else [(6,11.5)]):
                yield 'wall',block(s*8-.12,s*8+.12,a,b,j/2,j/2+.5)
            yield 'gold',block(s*8-.06,s*8+.06,7.4,10,j/2,j/2+.08)
        for i in range(-16,16):
            if s>0 or abs(i+.5)>4:
                yield 'wall',block(i/2,i/2+.5,6,11.5,s*15-.12,s*15+.12)
        # Five timpa laja registers, each leaning out above its own sill.
        for k in range(5):
            n = 5-k
            h = 12+1.92*k
            for j in range(-5*n,5*n):
                m = block(.32*j,.32*(j+1),0,1,-.08,.08)
                x,y,z = m.vertices.T
                z += s*(15+.5*y)
                x *= 1-.98*y/n
                y[:] = h+y*1.92
                yield ('gold','red','ink','red','gold','ink')[(abs(2*j+1)//2+k)%6],m
            yield 'gold',block(-1.6*n,1.6*n,h-.12,h+.12,15*s-.24,15*s+.24)
            for t in (-1,1):
                yield 'ink',timber((1.6*n*t,h,s*15),(1.6*(n-1)*t,h+1.92,s*15.5),.13)
        yield 'gold',timber((-1.8,19.8,s*15.6),(1.6,24,s*15.6),.18)
        yield 'gold',timber((1.8,19.8,s*15.6),(-1.6,24,s*15.6),.18)
        for j in range(-6,7):
            for i in (3,5,7):
                x,z = i*s,j*2
                yield 'mat',block(x-.85,x+.85,6,6.1,z-.85,z+.85)
                yield 'seat',block(x-.55,x+.55,6.1,6.4,z-.45,z+.45)


SITES = [(0,16,1.65)]+[(s*x,z,k) for s in (-1,1) for x,z,k in [(31,18,1.25),(55,10,1),(18,-33,.75)]]


def members():
    avenue = min(z-31*k for x,z,k in SITES)-2
    yield 'grass',block(-73,73,-2,-.1,avenue-2,52)
    for x,z,k in SITES:
        yield from place(hall(),x,z,scale=k)
        yield 'path',block(x-2*k,x+2*k,-.1,0,avenue,z-31*k)
    yield 'path',block(-62,62,-.1,0,avenue-2,avenue)
