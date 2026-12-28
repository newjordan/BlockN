"""Nagoya-inspired palace. Two reception wings flank a double-coved jōdan hall."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import shoin
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .phoenix import passage


def cove():
    # Each quadrant is sawn on both 45 degree plan bisectors. Continuous
    # lacquer bands between the two rising sweeps and at the crown.
    profile = [(8,5.4),(7.8,5.4),(7.65,5.8),(7.35,6.1),(7,6.2),
               (6.65,6.2),(6.5,6.6),(6.25,6.9),(6,7),(5.8,7)]
    for turn in range(4):
        for (a,y),(b,h) in zip(profile,profile[1:]):
            n = 1 if y==h else 32
            for i in range(n):
                m = block(i/n,(i+1)/n,0,.12,-a,-b)
                u,v,z = m.vertices.copy().T
                m.vertices[:,0] = (2*u-1)*(-z)
                m.vertices[:,1] = y+v+(z+a)*(h-y)/(a-b)
                role = 'band' if n==1 else ('gold' if i%4 in (0,3) else 'cove')
                yield from place([(role,m)],0,0,turn)
    for i in range(-5,6):
        yield 'grid',block(-5.8,5.8,7,7.12,i-.06,i+.06)
        yield 'grid',block(i-.06,i+.06,7.12,7.24,-5.8,5.8)
    for x in np.arange(-5.5,6):
        for z in np.arange(-5.5,6):
            yield 'paper',block(max(-5.8,x-.5),min(5.8,x+.5),7.24,7.3,
                                max(-5.8,z-.5),min(5.8,z+.5))
            for j in range(8):
                p = block(.045,.24,7.19,7.24,-.018,.018)
                c,s = np.cos(j*np.pi/4),np.sin(j*np.pi/4)
                p.vertices[:,::2] = p.vertices[:,::2] @ [[c,s],[-s,c]]+[x,z]
                yield 'petal',p


def screen(opening):
    """Twin ploughed grooves; deeper head chase allows lift-out."""
    if not 0 <= opening <= 1:
        raise ValueError('outside track')
    for top,depth in [(False,.02),(True,.05)]:
        edge = [(-.1,0)]
        for z in (-.04,.04):
            edge.extend([(z-.012,0),(z-.012,-depth),(z+.012,-depth),(z+.012,0)])
        m = extrude_profile(edge+[(.1,0),(.1,-.06),(-.1,-.06)],16)
        m.vertices[:] = m.vertices[:,[2,1,0]]*([1,-1,1] if top else [-1,1,1])
        yield 'kamoi' if top else 'sill',m.apply_translation([0,3.36 if top else .96,0])
    for i in range(-8,8):
        moving = i in (-1,0)
        x = i+(2*i+1)*opening if moving else i
        z = .04 if moving else -.04
        yield from place(shoin.panel(),x,z)
        for a,b in [(.94,.96),(3.36,3.385)]:
            yield 'guide',block(x,x+1,a,b,z-.01,z+.01)
    for i in range(-64,64):
        yield 'ranma',block(i/8,i/8+.04,3.42,5.4,-.04,.04)


def dais():
    for x in range(-4,5):
        yield 'runner',block(x-.09,x+.09,.9,1.22,2,7)
    for i in range(20):
        yield 'deck',block(-4.2,4.2,1.22,1.32,2+i*.25,2.25+i*.25)
    for i in range(5):
        yield 'mat',block(-4,4,1.32,1.4,2+i,2.95+i)
        yield 'heri',block(-4,4,1.32,1.4,2.95+i,3+i)
    for i in range(2):
        yield 'tread',block(-2,2,.9,1.06+.17*i,1.2+.4*i,1.6+.4*i)


def audience():
    for z in (-8,-4,-2,2,4,8):
        for x in range(-8,9,4):
            yield 'ishi',block(x-.7,x+.7,0,.35,z-.5,z+.5)
        yield 'bearer',block(-10,10,.35,.6,z-.25,z+.25)
        yield from wedged_bent(8.5,z,.9,8.2)
        if abs(z)<5:
            for x in (-4,4):
                yield 'hanger',block(x-.08,x+.08,7.3,7.55,z-.08,z+.08)
        for sign in (-1,1):
            yield from place(tokyo(0,8.2,0,-sign),8.5*sign,z,1)
        t = min(1,(12-abs(z))/11)
        yield 'king',block(-.15,.15,7.81,7.82+6*(.48*t+.52*t*t),z-.16,z+.16)
    for i in range(40):
        x = i*.5-9.75
        yield 'joist',block(x-.09,x+.09,.6,.78,-10,10)
    for i in range(80):
        yield 'board',block(-10,10,.78,.9,-10+i*.25,-9.75+i*.25)
    yield from dais()
    yield from cove()
    for s in (-1,1):
        yield from place(screen(int(s<0)),0,8*s,0 if s>0 else 2)
        yield from place(screen(1),8.1*s,0,1 if s<0 else 3)
        yield 'plate',block(8.5*s-.2,8.5*s+.2,8.84,9.08,-8.5,8.5)
    yield from sori(13,12,11,6,8,22)
    yield 'cap',block(-2,2,14,14.16,-1,1)
    yield 'ridge',block(-2,2,14.16,14.7,-.2,.2)


def members():
    yield from audience()
    for s in (-1,1):
        yield from place(passage(16,upper=False),10*s,0,0 if s>0 else 2)
        yield from place(shoin.hall(1,5+s*.6),34*s,4*s,1)
