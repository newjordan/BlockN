"""Duyệt Thị Đường-inspired court theatre, not a measured reconstruction."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock

BENTS = range(-24,25,4)
LEVELS = (4,8)


def fork():
    """Twin cantilevers sit in open post slots. One tapered cotter crosses all three cheeks."""
    xs = [-.5,-.36,-.14,.14,.36,.5]
    ys = [-.8,-.49,-.31,0]
    zs = [-.5,-.12,.12,.5]
    def wedge(m):
        x,y,z = m.vertices.T
        mask = y==-.31
        y[mask] += .09*x[mask]
        return m
    yield 'fork',wedge(cut_stock(xs,[-4,*ys],zs,lambda i,j,k:
        j==0 or (i not in (1,3) and not (j==2 and k==1))))
    for i in (1,3):
        yield 'arm',wedge(cut_stock(xs[i:i+2],ys,[-5.4,*zs,2],
                                     lambda a,j,k: not (j==1 and k==2)))
    yield 'cotter',wedge(block(-.74,.74,-.49,-.31,-.12,.12))


def gallery():
    for h in LEVELS:
        for x in BENTS:
            for role,m in fork():
                yield role,m.apply_translation([x,h,12])
            if x==24:
                continue
            for i in range(18):
                z = 7+i/4
                yield 'board',block(x,x+4,h,h+.16,z,z+.25)
            for i in range(20):
                u = x+i/5
                yield 'lattice',block(u,u+.07,h+.16,h+1.1,7,7.1)
                yield 'screen',block(u,u+.09,h,h+3.2,12.55,12.67)
            yield 'gold',block(x,x+4,h+1.1,h+1.23,6.92,7.18)
            yield 'frieze',block(x,x+4,h-.73,h,6.43,6.6)
            for i in range(9):
                u = x+.4+i*.4
                yield 'gold',block(u-.11,u+.11,h-.62,h-.11,6.37,6.43)
            # Partition screens and stepped seating, facing the central runway.
            for i in range(13):
                z = 8.2+i*.25
                yield 'partition',block(x,x+.09,h+.16,h+1.8,z,z+.1)
            for i in range(3):
                z = 8.4+i
                yield 'seat',block(x+.28,x+3.78,h+.16,h+.54+.24*i,z,z+.65)
        yield 'gold',block(-24,24,h+3.2,h+3.4,12.5,12.72)


def strut(z,y,end,top,width):
    m = block(-width,width,0,top-y,-width,width)
    m.vertices[:,2] += z+(end-z)*m.vertices[:,1]/(top-y)
    return m.apply_translation([0,y,0])


def truss():
    yield 'tie',block(-.39,.39,13.3,14,-12.46,12.46)
    yield 'king',block(-.27,.27,14,20,-.27,.27)
    for s in (-1,1):
        yield 'pillar',block(-.46,.46,8,13.3,s*12-.46,s*12+.46)
        yield 'principal',strut(s*12,14,0,20,.26)
        for j in (3,6,9):
            yield 'queen',strut(s*j,14,s*j,20-j/2,.16)
            yield 'web',strut(s*(j-3),14,s*j,20-j/2,.13)


def roof():
    def pitch(m):
        x,y,z = m.vertices.T
        y += 20.6-.5*abs(z)+1.9*(abs(x)/30)**10*(abs(z)/16)**4
        return m
    for i in range(-60,60):
        x = i/2
        for j in range(-32,32):
            z = j/2
            yield 'kawara',pitch(block(x,x+.5,0,.12,z,z+.5))
            yield 'roll',pitch(block(x+.19,x+.31,.12,.24,z,z+.5))
            if j%4==0:
                yield 'rafter',pitch(block(x+.15,x+.35,-.22,0,z,z+2))
            if abs(i+.5)==59.5:
                yield 'crest',pitch(block(x,x+.5,.24,.74,z,z+.5))
    for z in range(-16,17,2):
        for x in range(-30,30,2):
            yield 'purlin',pitch(block(x,x+2,-.6,-.22,z-.18,z+.18))
    yield 'ridge',block(-30,30,20.84,21.54,-.35,.35)
    # Opposed gilded spines, serpentine backs rising into horned heads.
    for s in (-1,1):
        for i in range(60):
            x = s*(29.75-i*.48)
            y = 22+.44*np.cos(i*.43)+.00042*i*i
            yield 'dragon',block(x-.25,x+.25,21.54,y+.35,-.24,.24)
            yield 'gold',block(x-.1,x+.1,y+.35,y+.68,-.12,.12)
        x = s*1.5
        yield 'dragon',block(x-1,x+1,23.5,24.4,-.48,.48)
        for t in (-1,1):
            yield 'gold',block(x-.25,x+.25,24.4,25.4,t*.32-.1,t*.32+.1)
            yield 'gold',block(x-.13,x+.13,23.94,24.2,t*.5-.06,t*.5+.06)


def members():
    yield 'ishi',block(-31,31,-1.6,0,-17,17)
    for s in (-1,1):
        for role,m in gallery():
            if s<0:
                m.apply_scale([1,1,-1])
            yield role,m
        for j in range(8):
            yield 'approach',block(-5,5,-1.6,-.2*j,*sorted((s*(17+j*.4),s*(17.4+j*.4))))
    for x in BENTS:
        for role,m in truss():
            yield role,m.apply_translation([x,0,0])
    for x in range(-20,25,2):
        yield 'sleeper',block(x-.16,x+.16,0,1,-(6 if x>=10 else 2),6 if x>=10 else 2)
    for i in range(-24,24):
        z = i/4
        yield 'stage',block(-20 if abs(z+.125)<2 else 10,24,1,1.2,z,z+.25)
        yield 'curtain' if i%2 else 'silk',block(22,22.18,1.2,10,z,z+.25)
    for s in (-1,1):
        yield 'pillar',block(21.7,22.5,1.2,10,s*6.4-.4,s*6.4+.4)
    yield 'gold',block(21.6,22.6,10,10.6,-7,7)
    yield from roof()
