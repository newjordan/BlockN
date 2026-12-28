"""Osaka-inspired black keep with gilt relief friezes and offset watch towers."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import tenshukaku as dai
from .kigumi import block, sori, wedged_bent
from .renritsu import placed


def tiger():
    # Leaping silhouette, curled tail, then shallow inlaid stripes and eye.
    outline = [(-1.06,.13),(-1.44,.12),(-1.65,.39),(-1.51,.5),(-1.37,.26),
               (-.96,.34),(-.46,.29),(.19,.19),(.65,.36),(.71,.51),(.87,.4),
               (1.09,.39),(1.28,.16),(1.2,.04),(.95,.05),(.79,-.08),
               (1.34,-.27),(1.5,-.25),(1.59,-.4),(1.27,-.42),(.53,-.22),
               (.19,-.12),(-.48,-.09),(-.74,-.32),(-1.45,-.44),(-1.39,-.31),(-.91,-.16)]
    yield 'tiger',extrude_profile(outline,.08)
    for j in range(8):
        x = -.94+.22*j
        h = .17+.08*abs(x)
        yield 'stripe',extrude_profile([(x,h),(x+.115,h),(x+.11,-.05)],.02).apply_translation([0,0,-.05])
    yield 'stripe',block(.98,1.07,.21,.27,-.06,-.04)


def frieze():
    for turn in range(4):
        a,b = (5,4) if turn%2==0 else (4,5)
        for sign in (-1,1):
            for role,m in [("tablet",block(-1.78,1.78,-.54,.54,.04,.18)),*tiger()]:
                if sign==1:
                    m.apply_scale([-1,1,1])
                m.apply_translation([sign*a*.48,25.87,-b-.26])
                for _ in range(turn):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[-1,1]
                yield role,m


def grillage():
    """Opposing nine-notch sleepers; the entire top face finishes at 6.88."""
    stations = np.arange(-4,5)*1.25
    edge = [(-5.45,.36)]
    for c in stations:
        edge.extend([(c-.14,.36),(c-.14,.18),(c+.14,.18),(c+.14,.36)])
    blank = extrude_profile(edge+[(5.45,.36),(5.45,0),(-5.45,0)],.28)
    for c in stations:
        yield 'bed',blank.copy().apply_translation([0,6.52,c])
        cross = blank.copy()
        cross.vertices[:] = cross.vertices[:,[2,1,0]]*[1,-1,1]+[c,6.88,0]
        yield 'cross',cross


def watch(levels):
    for i in range(10):
        for j in range(9):
            m = block(-1,1,.652*i,.652*(i+1),-1+2*j/9,-1+2*(j+1)/9)
            m.vertices[:,[0,2]] *= (5.5+2*(1-m.vertices[:,1]/6.52)**2)[:,None]
            yield 'ishi',m
    yield from grillage()
    for i in range(35):
        yield 'step',block(-1,1,0 if i<34 else 6.88,.2*(i+1),5.5+.27*(34-i) if i<34 else 5.2,5.5+.27*(35-i))
    for k in range(levels):
        y = 7+4*k
        if k:
            yield from dai.stair(y-4,(-1)**k)
            yield from dai.deck(5.2,5.2,y,5.2)
            for c in (-2.5,2.5):
                yield "plug",block(c-.4,c+.4,y-.12,y,-.4,.4)
                yield "joist",block(c-.1,c+.1,y-.48,y-.12,-5.2,5.2)
            if k==levels-1:
                x = -.8*(-1)**k
                yield 'landing',block(x-.7,x+.7,y-.12,y,-2.4,2.4)
        else:
            for j in range(40):
                yield 'board',block(-5.2,5.2,6.88,7,-5.2+.26*j,-4.94+.26*j)
        for z in (-5,-2.8,2.8,5):
            yield from wedged_bent(5,z,y,y+3.18)
            yield 'keta',block(-5.2,5.2,y+3.18,y+3.52,z-.2,z+.2)
        yield from dai.walls(5,5,y,1,() if k else (2,))
        if k+1<levels:
            yield from sori(6.6,6.6,1.48,.83,y+3.49,4)
    yield from sori(7,7,6.75,4,y+3.52,10)
    yield 'ridge',block(-.4,.4,y+7.52,y+7.93,-.4,.4)
    yield from dai.hafu(-7,y+3.7,levels==2)


def members():
    for role,m in dai.members():
        if role=='plaster' and (m.bounds[0,1]<15 or m.bounds[0,1]>=23):
            role = 'lacquer'
        yield role,m.apply_scale(1.5)
    for role,m in frieze():
        yield role,m.apply_scale(1.5)
    for x,z,n in [(-32,-11,2),(32,9,3)]:
        yield from placed(watch(n),x,z)
