"""Kakegawa Momi — imagined tea mountain, Y up metres.
Crossed hinoki ways carry the leaf beds under fixed rubbing platens.
Prescribed orbital kneading, not a model of leaf deformation or drive power.
"""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent


def stock(draft=.008):
    # Z running way. A tapered gib locks the flared sole to the sleeper.
    profiles = dict(
        sleeper=[(-.32,0),(.32,0),(.32,.6),(.16,.6),(.2,.4),(-.2,.4),(-.16,.6),(-.32,.6)],
        way=[(-.2,.4),(.116,.4),(.116,.6),(.1,.6),(.1,.76),(-.1,.76),(-.1,.6),(-.16,.6)],
        gib=[(.116,.4),(.2,.4),(.16,.6),(.116,.6)],
        shoe=[(-.23,.62),(-.102,.62),(-.102,.76),(.102,.76),(.102,.62),(.23,.62),(.23,.94),(-.23,.94)])
    for r,p in profiles.items():
        # Split the way cheek at the gib head; don't taper the sliding face.
        m = extrude_profile(p,dict(gib=3.6,shoe=2.2).get(r,3.2))
        x,y,z = m.vertices.T
        mask = x==.116
        x[mask] += draft*z[mask]
        yield r,m


def stations():
    for j in range(3):
        for x in range(-21,22,6):
            for s in (-1,1):
                yield x,6*j,28*(j-1)+4*s


def ways(shoe):
    for x in (-.78,.78):
        for r,m in stock():
            if (r=='shoe')==shoe:
                yield r,m.apply_translation([x,0,0])


def carriage():
    yield from ways(True)
    for r,m in place(ways(False),0,0,1):
        yield r,m.apply_translation([0,.94,0])
    yield from place(((r,m.apply_translation([0,.94,0])) for r,m in ways(True)),0,0,1)
    yield 'bed',block(-1.38,1.38,1.88,2,-1.38,1.38)
    for s in (-1,1):
        yield 'rim',block(1.32*s-.06,1.32*s+.06,2,2.25,-1.38,1.38)
        yield 'rim',block(-1.26,1.26,2,2.25,1.32*s-.06,1.32*s+.06)
    for i in range(15):
        for j in range(15):
            m = block(-.069,.069,2,2.05,-.034,.034)
            m.vertices[:,2] += .36*(-1)**(i+j)*m.vertices[:,0]
            yield ('tea' if (i+j)%3 else 'bud'),m.apply_translation([.165*(i-7),0,.165*(j-7)])


def moving():
    for p in stations():
        for r,m in carriage():
            yield r,m.apply_translation(p)


def press():
    yield from ways(False)
    yield from wedged_bent(2.22,0,0,4.1)
    yield 'ram',block(-.22,.22,2.39,3.45,-.18,.18)
    yield 'platen',block(-.84,.84,2.13,2.39,-.84,.84)
    for i in range(-8,9):
        yield 'rib',block(.1*i-.03,.1*i+.03,2.05,2.13,-.84,.84)


def hall(j):
    h = 7+2*j
    for i in range(130):
        x = -26+i*.4
        yield 'board',block(x,x+.4,-.24,0,-11,8 if j<2 and abs(x+.2)<1.7 else 11)
    for x in range(-24,25,4):
        yield from place(wedged_bent(9,0,0,h),x,0,1)
        yield from place(wedged_bent(2,0,0,h+5),x,0,1)
        yield 'king',block(x-.14,x+.14,h+4.61,h+10,-.14,.14)
        for s in (-1,1):
            yield from tokyo(x,h,s*9,s)
            yield from tokyo(x,h+5,s*2,s)
    for b,a,y in [(9,25,h),(2,24,h+5)]:
        for s in (-1,1):
            z = s*b
            yield 'plate',block(-a,a,y+.64,y+.9,z-.18,z+.18)
            yield 'gold',block(-a,a,y-2,y-1.86,z-.12,z+.12)
            for i in range(-a*4,a*4):
                yield 'renji',block(i/4,i/4+.07,y-1.86,y-.65,z-.06,z+.06)
    yield from sori(27,12,10,3.5,h+.42,10)
    yield from sori(25,4,3.98,4.58,h+5.42,8)
    yield 'ridge',block(-21.4,21.4,h+10,h+10.54,-.24,.24)


def members():
    for j in range(3):
        y,z = 6*j,28*(j-1)
        yield 'earth',block(-42,42,-2,y-.24,z-14,z+14)
        for r,m in hall(j):
            yield r,m.apply_translation([0,y,z])
        for s in (-1,1):
            for i in range(6):
                x = s*(29+2.2*i)
                for k in range(28):
                    t = z-14+k
                    m = block(-.94,.94,y-.24,y+.94,t,t+1)
                    m.vertices[:,0] *= np.where(m.vertices[:,1]>y,.74,1)
                    yield ('hedge' if i%2 else 'flush'),m.apply_translation([x,0,0])
        if j:
            for k in range(30):
                t = z-20+k*.2
                yield 'tread',block(-1.6,1.6,y-6.24,y-5.8+.2*k,t,t+.2)
    for p in stations():
        for r,m in press():
            yield r,m.apply_translation(p)
    yield from moving()
