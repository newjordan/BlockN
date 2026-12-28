"""Kaga silk palace study. Three northlight sawteeth; Y up in metres."""
from math import pi
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def bearing():
    """Removable journal lid locked through both horns by opposing tapers."""
    yield 'fork',cut_stock([-.45,-.2,.2,.45],[.24,2.3,2.95,3.15,3.32],
        [-.25,-.1,.1,.25],lambda i,j,k: j==0 or (i!=1 and not (j==2 and k==1)))
    yield 'lid',block(-.2,.2,2.7,2.95,-.25,.25)
    for top in (False,True):
        m = block(-.65,.65,2.95,3.15,-.1,.1)
        mask = m.vertices[:,1]==(2.95 if top else 3.15)
        m.vertices[mask,1] = 3.05+.1*m.vertices[mask,0]
        yield 'kusabi' if top else 'draw',m


def reel(angle=0):
    for z in (-2,2):
        yield 'foot',block(-1.3,1.3,0,.24,z-.36,z+.36)
        for role,m in bearing():
            yield role,m.apply_translation([0,0,z])
    yield 'axle',rod([0,2.5,-2.55],[0,2.5,2.55],.2)
    for n in range(8):
        turn = rotation_matrix(angle+n*pi/4,[0,0,1])
        turn[:3,3] = [0,2.5,0]
        for z in (-1.44,1.44):
            yield 'spoke',block(.19,1.65,-.07,.07,z-.09,z+.09).apply_transform(turn)
        yield 'swift',block(1.65,1.77,-.12,.12,-1.61,1.61).apply_transform(turn)
        for j in range(10):
            z = -.99+.22*j
            m = block(1.77,1.81,-1,1,z-.08,z+.08)
            m.vertices[:,1] *= m.vertices[:,0]*(2**.5-1)
            yield 'silk',m.apply_transform(turn)


def monitor(x):
    def pitch(u,v):
        return 10.8+.65*(u-x)
    for z in range(-30,31,5):
        yield 'tie',block(x,x+16,10,10.8,z-.32,z+.32)
        yield slope('principal',x,x+16,z-.24,z+.24,pitch,.5)
        for k in range(1,5):
            a = x+4*k
            king = block(a-.4,a,10.8,11,z-.21,z+.21)
            top = king.vertices[:,1]>10.8
            king.vertices[top,1] = pitch(king.vertices[top,0],z)
            yield "king",king
            yield 'brace',rod([a-.2,pitch(a-.4,z)-.18,z],[a-3.8,10.8,z],.16)
    for j in range(80):
        z = -30+.75*j
        yield 'glass',block(x+16,x+16.06,11.32,21.2,z,z+.75)
        yield 'mullion',block(x+16.06,x+16.14,11.3,21.2,z,z+.08)
    for j in range(10):
        yield 'rail',block(x+16.14,x+16.22,11.3+j,11.4+j,-30,30)
    for k in range(36):
        a = x+16*k/36
        yield slope('purlin',a,a+.16,-31,31,lambda u,v:pitch(u,v)+.5,.19)
        for j in range(124):
            z = -31+j*.5
            yield slope('kawara',a,a+16/36,z,z+.5,lambda u,v:pitch(u,v)+.69,.15+.04*(j%2))
        for s in (-30,30):
            m = block(a,a+16/36,0,1,s-.11,s+.11)
            m.vertices[:,1] = 10.8+m.vertices[:,1]*(pitch(m.vertices[:,0],s)-10.3)
            yield 'gable' if k%4 else 'barge',m
    yield 'ridge',block(x+15.72,x+16.18,22.04,22.44,-31.3,31.3)


def members():
    yield 'ishi',block(-25,25,-1,-.14,-31,31)
    for i in range(120):
        for j in range(10):
            a,z = -24+.4*i,-30+6*j
            yield 'board' if (i+j)%3 else 'cedar',block(a,a+.4,-.14,0,z,z+6)
    for x in range(-24,25,16):
        for z in range(-30,31,5):
            yield 'sangi',block(x-.67,x+.67,0,.6,z-.67,z+.67)
            yield 'post',block(x-.42,x+.42,.6,9.4,z-.42,z+.42)
        yield 'plate',block(x-.45,x+.45,9.4,10,-30.4,30.4)
        if x<24:
            yield from monitor(x)
            for a in (x+4,x+12):
                for z in range(-24,25,6):
                    for role,m in reel():
                        yield role,m.apply_translation([a,0,z])
    for s in (-1,1):
        for end in (True,False):
            length = 24 if end else 30
            def wall(role,a,b,h,t):
                d = s*(30 if end else 24)
                return role,(block(a,b,h,t,d-.1,d+.1) if end else block(d-.1,d+.1,h,t,a,b))
            for j in range(-4*length,4*length):
                a = j/4
                if end and 5<=abs((a+.125)%16-8)<=8:
                    yield wall('lintel',a,a+.25,7,10)
                    continue
                yield wall('sill',a,a+.25,0,2)
                yield wall('renji',a,a+.07,2,7)
                yield wall('plaster',a,a+.25,7,10)
