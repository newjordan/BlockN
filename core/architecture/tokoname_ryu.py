"""Ryū: speculative Tokoname dragon-fire procession galleries. Y up, metres."""
from math import pi, sin, cos
import trimesh
from .akita import rod
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def trunnion():
    """Fixed eye around a free journal; tapered cotter traps its outer face."""
    yield 'eye',trimesh.creation.annulus(.32,.57,sections=32,segment=[[4,0,0],[5,0,0]])
    yield 'journal',rod((4,0,0),(5,0,0),.31)
    end = cut_stock([5,5.05,5.27,5.65],[-.22,.22],[-.22,-.09,.09,.22],
                    lambda i,j,k: i!=1 or k!=1)
    key = block(5.05,5.27,-.74,.74,-.09,.09)
    for role,m in [('tenon',end),('cotter',key)]:
        x,y,_ = m.vertices.T
        mask = abs(x-5.27)<1e-6
        x[mask] += .13*y[mask]
        yield role,m


def lantern(angle):
    if not 0<=angle<=pi/3:
        raise ValueError('outside damper travel')
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for s in (-1,1):
        for role,m in trunnion():
            m.apply_scale([s,1,1])
            yield role,m if role=='eye' else m.apply_transform(turn)
    yield 'spar',block(-4,4,-.29,.29,-.29,.29).apply_transform(turn)
    for s in (-1,1):
        for i in range(14):
            z = s*(.49+.4*i)
            yield 'louvre',block(-3.92,3.92,-.1,.1,z-.2,z+.2).apply_transform(turn)
        for j in range(-3,4):
            x = j*1.2
            yield 'rib',block(x-.08,x+.08,.1,.29,.29,5.89).apply_scale([1,1,s]).apply_transform(turn)


def chamber():
    # Alternating burnt-clay voussoirs around the firing aisle.
    for j in range(9):
        z = -9+2*j
        for i in range(20):
            m = block(3,3.55,i,i+1,z,z+2)
            r,a,_ = m.vertices.copy().T
            for v,radius,t in zip(m.vertices,r,a):
                v[:2] = radius*cos(pi*t/20),radius*sin(pi*t/20)
            yield ('clay','brick','clay')[(i+j)%3],m
        for x in range(-2,3):
            yield 'jar',rod((x,0,z+1),(x,.84,z+1),.39)
            yield 'lip',rod((x,.84,z+1),(x,1,z+1),.25)


def terrace(h,angle,step):
    yield from chamber()
    for role,m in lantern(angle):
        yield role,m.apply_translation([0,h+8,0])
    for s in (-1,1):
        def pitch(x,z):
            d = abs(x)-4
            return h+5-.69*d+.026*d*d+.014*z*z
        for i in range(20):
            x = s*(4.3+.6*i)
            for j in range(-11,11):
                yield slope('kawara',x-.3,x+.3,.8*j,.8*j+.8,pitch,.19)
        for j in range(-10,11):
            z = j*.8
            for i in range(4):
                x = s*(5.5+3*i)
                yield slope('rafter',x-1.5,x+1.5,z-.1,z+.1,lambda x,z:pitch(x,z)-.26,.26)
        for x in (4.5*s,8*s,13*s):
            for j in range(-8,8):
                yield slope('purlin',x-.18,x+.18,j,j+1,
                            lambda x,z:pitch(x,z)-.6,.34)
        for z in (-8,-4,0,4,8):
            for i in range(3):
                x = s*(4.5+(i+.5)*8.5/3)
                yield slope('nuki',x-8.5/6,x+8.5/6,z-.2,z+.2,
                            lambda x,z:pitch(x,z)-1,.4)
        for x in (4.5*s,13*s):
            for z in range(-8,9,4):
                top = pitch(x,z)-.26
                yield 'ishi',block(x-.7,x+.7,0,.55,z-.7,z+.7)
                yield 'pillar',rod((x,.55,z),(x,top-1,z),.38)
                for k in range(4):
                    w = .5+.28*k
                    y = top-1+k*.25
                    yield 'arm' if k%2 else 'fascia',block(x-w,x+w,y,y+.25,z-.38,z+.38)
        x = s*4.5
        yield 'bearing',block(x-.35,x+.35,h+4.38,h+7.43,-.32,.32)
        for z in (-7,7):
            yield 'fin',block(x-.28,x+.28,h+4.8,h+13,z-.28,z+.28)
        yield 'ridge',block(x-.32,x+.32,h+12.6,h+13.85,-8,8)
        for j in range(-8,8):
            for i in range(9):
                x = s*(i+.5)*.8
                yield slope('copper',x-.4,x+.4,j,j+1,lambda x,z:h+17-.89*abs(x)+.012*z*z,.25)
        for j in range(36):
            z = -9+.5*j
            yield 'board',block(s*9-5,s*9+5,-.25,0,z,z+.5)
            x = s*13.8
            yield 'rail',block(x-.07,x+.07,0,1.3,z,z+.1)
        yield 'nuki',block(x-.14,x+.14,1.3,1.5,-9,9)
        yield "board",block(s*15.5-1.4,s*15.5+1.4,-.25,0,-9,3)
        for j in range(15):
            x = s*15.5
            yield 'tread',block(x-1.4,x+1.4,j*.2,(j+1)*.2,3+j*.4,9)
        for z in range(-7,8,2):
            x = s*11
            yield 'cord',rod((x,h-3.8,z),(x,h+2,z),.045)
            yield 'light',rod((x,h-5.4,z),(x,h-3.8,z),.58)
    yield 'gold',block(-.32,.32,h+17,h+17.52,-8,8)
    yield 'earth',block(-17,17,-2-3*step,-.25,-9,9)
    yield "brick",block(-4,4,-.25,0,-9,9)


def members():
    for lane in range(-2,3):
        for step in range(6):
            for role,m in terrace(18-4*abs(lane)+step,pi*(step+1)/20,step):
                yield role,m.apply_translation([34*lane,3*step,18*step-45])
