"""Iwakura: three cliff shōrō with independently swung, scarf-built shumoku."""
from math import sqrt
from .bonsho import casting, crown, rod
from .garan import place
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock


def scarf():
    """Hooked lap; two opposed drifting keys through both tongues."""
    xs = [-3,-1,-.74,-.48,-.3,.3,.48,.74,1,3]
    for side,role in enumerate(('hammer','tail')):
        m = cut_stock(xs,[-.32,-.12,0,.12,.32],[-.32,-.1,.1,.32],
                      lambda i,j,k: not (i in (3,5) and k==1) and
                      (j < (4,1,2,2,2,2,2,3,0)[i]) != side)
        x,y,z = m.vertices.T
        for s in (-1,1):
            edge = abs(x-s*.48)<1e-7
            x[edge] += .14*y[edge]
        yield role,m
    for s in (-1,1):
        key = block(-.48,-.3,-.5,.5,-.1,.1)
        x,y,z = key.vertices.T
        x[x<-.4] += .14*y[x<-.4]
        key.vertices[:,:2] *= -s
        yield 'drift',key


def swing(travel):
    if not -1 <= travel <= 1:
        raise ValueError('outside stop')
    h = 10.32-sqrt(6.32**2-travel**2)
    for role,m in scarf():
        yield role,m.apply_translation([6-travel,h,0])
    for x in (4,8):
        yield 'header',block(x-.3,x+.3,11,11.6,-2.2,2.2)
        yield 'lug',block(x-.15,x+.15,10,11,-.56,.56)
        u = x-travel
        yield 'cradle',block(u-.18,u+.18,h-.49,h-.32,-.56,.56)
        for z in (-.46,.46):
            yield 'sling',rod([x,10,z],[u,h-.32,z],.055)


def stage(height):
    for x in range(-15,16,5):
        for z in range(-10,11,5):
            yield 'ishi',block(x-.8,x+.8,-height,-height+.65,z-.8,z+.8)
            yield 'pile',block(x-.4,x+.4,-height+.65,-1,z-.4,z+.4)
            for j in range(0,height,4):
                y = -height+1+j
                if x<15:
                    yield 'nuki',block(x,x+5,y,y+.32,z-.15,z+.15)
                if z<10:
                    yield 'nuki',block(x-.15,x+.15,y+.32,y+.64,z,z+5)
        yield 'capbeam',block(x-.36,x+.36,-1,-.52,-11,11)
    for z in range(-10,11):
        yield 'joist',block(-16,16,-.52,-.16,z-.14,z+.14)
    for i in range(128):
        x = -16+i*.25
        yield 'board',block(x,x+.25,-.16,0,-10.6,10.6)
    for s in (-1,1):
        for i in range(-8,9):
            x,z = 2*i,s*10.4
            if s<0 and abs(x)<4:
                continue
            yield 'pillar',block(x-.09,x+.09,0,1.24,z-.09,z+.09)
            yield 'gold',block(x-.14,x+.14,1.24,1.42,z-.14,z+.14)
            if i<8 and (s>0 or abs(x+1)>3):
                for h in (.2,.94):
                    yield 'rail',block(x,x+2,h,h+.14,z-.08,z+.08)
                for j in range(1,10):
                    yield 'renji',block(x+.2*j-.03,x+.2*j+.03,.34,.94,z-.04,z+.04)


def hall(height,travel):
    yield from stage(height)
    yield from casting()
    yield from swing(travel)
    for s in (-1,1):
        yield from place(crown(),0,s*1.8)
        for x in range(-12,13,4):
            z = 6*s
            yield 'ishi',block(x-.8,x+.8,0,.5,z-.8,z+.8)
            yield 'pillar',block(x-.44,x+.44,.5,11,z-.44,z+.44)
            yield from mitesaki(x,11,z,s)
        yield 'plate',block(-13,13,12.8,13.2,7.2*s-.34,7.2*s+.34)
    for x in range(-12,13,4):
        yield 'tie',block(x-.25,x+.25,13.2,13.7,-8,8)
        yield 'king',block(x/2-.2,x/2+.2,14.1,19.7,-.2,.2)
    yield 'bed',block(-6.5,6.5,13.7,14.1,-.4,.4)
    yield from sori(15.9,9.9,9.65,6,13.7,19)
    yield 'ridge',block(-6.6,6.6,19.7,20.3,-.32,.32)
    for s in (-1,1):
        for j in range(6):
            x = s*(6.2+.1*j)
            yield 'gold',block(x-.24,x+.24,20.3+j*.2,20.5+j*.2,-.26,.26)


def members(travels=(-1,.5,1)):
    for i,t in zip((-1,0,1),travels,strict=True):
        height = 24 if not i else 16
        for role,m in hall(height,t):
            yield role,m.apply_translation([32*i,height,0])
        yield "rock",block(32*i-3.7,32*i+3.7,-2,0,-11.6-.29*height*5,-12)
        for j in range(5,height*5-4,5):
            z = -10.6-.29*j
            for s in (-1,1):
                x = 32*i+s*2.75
                prop = block(x-.15,x+.15,0,height-.2*j-.85,z-.18,z+.18)
                a,b,c = prop.vertices.T
                b[b>0] += (c[b>0]-z)*.2/.29
                yield "prop",prop
        for j in range(height*5):
            z = -10.6-.29*j
            yield 'tread',block(32*i-3,32*i+3,height-.2*j-.2,height-.2*j,z-.29,z)
            for s in (-1,1):
                x = 32*i+s*2.75
                m = block(x-.16,x+.16,-.85,-.2,-.29,0)
                m.vertices[:,1] += m.vertices[:,2]*.2/.29
                yield 'stringer',m.apply_translation([0,height-.2*j,z])
    for j in range(22):
        yield 'rock',block(-49-j,49+j,-j-1,-j,-12-j*.45,17+j*.5)
