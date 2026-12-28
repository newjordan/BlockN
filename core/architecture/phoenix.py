"""Byōdō-in inspired Amida hall. Metres, Y up, pond to the south (-Z).

The upper wing walks are ornamental, not part of the visitor route.
All three lower passages open through the sanctuary's screen line.
"""
import numpy as np

from . import kondo
from .garan import place, slope
from .itsukushima import fence
from .kigumi import block, sori, tokyo, wedged_bent


def frame(x, foot, head, wide):
    if wide:
        for z in (-2.5,2.5):
            yield from place(wedged_bent(1,0,foot,head),x,z,1)
    else:
        yield from place(wedged_bent(1.5,0,foot,head),x,0,1)


def staging(length, wide=False, upper=True):
    """Shared crossheads take the ends of adjacent longitudinal sleepers."""
    edge = 4 if wide else 2
    rows = (-3.5,-1.5,1.5,3.5) if wide else (-1.5,1.5)
    for i in ((0,2.5,5.5,8) if wide else range(0,length+1,4)):
        x = min(length-.4, max(i,.4))
        for z in rows:
            yield 'shoe', block(x-.35,x+.35,0,.28,z-.35,z+.35)
        yield 'groundcap', block(x-.27,x+.27,.28,.52,-edge,edge)
        if upper:
            yield from frame(x,.9,4.2,wide)
            yield 'crosshead', block(x-.26,x+.26,4.2,4.52,-edge,edge)
    for y in ([.52,4.52] if upper else [.52]):
        for x in range(0,length,4):
            for z in np.arange(.5-edge,edge) if not wide or x==0 else ():
                yield 'sleeper', block(x,length if wide else x+4,y,y+.26,z-.12,z+.12)
            for j in range(16):
                u = x+.25*j
                yield 'walk', block(u,u+.25,y+.26,y+.38,-edge,edge)


def passage(length, upper=True, inset=0):
    yield from staging(length,upper=upper)
    floor = 4.9 if upper else .9
    head = floor+3.25
    for i in range(0,length+1,4):
        x = min(length-.4,max(.4+inset,i))
        yield from place(wedged_bent(1.5,0,floor,head),x,0,1)
        yield 'shortking', block(x-.12,x+.12,head-.39,head+.75,-.12,.12)
    yield 'spine', block(0,length,head+.75,head+1,-.12,.12)
    yield 'ridge', block(0,length,head+1.3,head+1.58,-.15,.15)
    for s in (-1,1):
        # Plane the plates to the same pitch as the flying rafters.
        def pitch(x,z):
            return head+1-s*z*.5
        z = 1.5*s
        plate = block(0,length,head,head+.25,z-.15,z+.15)
        top = plate.vertices[:,1]>head
        plate.vertices[top,1] = pitch(None,plate.vertices[top,2])
        yield 'wallplate', plate
        for x in range(length*3):
            a = x/3
            yield slope('taruki',a+.1,a+.23,min(0,s*2.6),max(0,s*2.6),pitch,.16)
            for j in range(5):
                c,d = sorted((s*.52*j,s*.52*(j+1)))
                yield slope('kawara',a,a+1/3,c,d,lambda x,z:pitch(x,z)+.16,.14)
        if upper:
            for role,m in place(fence(length),0,s*1.86):
                yield role,m.apply_translation([0,floor,0])


def pavilion():
    yield from place(staging(8,wide=True),-4,0)
    for x in (-3.5,-1.5,1.5,3.5):
        yield from frame(x,4.9,10,True)
        for z in (-3.5,-1.5,1.5,3.5):
            yield from tokyo(x,10,z,np.sign(z))
    for z in (-3.5,-1.5,1.5,3.5):
        yield 'headplate', block(-4,4,10.64,11,z-.2,z+.2)
    for x in (-3.5,0,3.5):
        yield 'hammer', block(x-.18,x+.18,11,11.36,-4,4)
        yield 'crownpost', block(x-.14,x+.14,11.36,14.12 if not x else 11.94,-.14,.14)
    # Square hōgyō hip terminates under a gilt jewel rather than a zero-area apex.
    for s in (-1,1):
        z = s*3.5
        yield 'eave', block(-3.5,3.5,11.36,11.94,z-.14,z+.14)
        x = s*3.5
        for a,b in [(-3.36,0),(0,3.36)]:
            yield 'eave', block(x-.14,x+.14,11.36,11.94,
                                a if a else .14,b if b else -.14)
    yield from sori(6,6,5.7,3.12,11.18,rows=12)
    for j,w in enumerate((.3,.45,.27,.19,.28,.19,.08)):
        yield 'jewel', block(-w,w,14.12+j*.24,14.36+j*.24,-w,w)


def phoenix():
    """Folded gilt silhouette: high wings, swept tail and hooked bill."""
    yield 'bird', block(-.38,.38,0,.18,-.17,.17)
    yield 'bird', block(-.12,.12,.18,.63,-.1,.1)
    yield 'bird', block(-.54,.52,.63,.99,-.18,.18)
    yield 'bird', block(.28,.52,.99,1.53,-.12,.12)
    yield 'bird', block(.26,.71,1.53,1.76,-.15,.15)
    yield 'bird', block(.71,.98,1.55,1.64,-.06,.06)
    for s in (-1,1):
        for j in range(6):
            x = -.46+j*.12
            m = block(x,x+.12,.77,1.99-.14*j,-.06,.06)
            h = m.vertices[:,1]-.77
            m.vertices[:,0] -= .55*h
            m.vertices[:,2] += s*(.18+.44*h)
            yield 'bird',m
    for j in (-1,0,1):
        m = block(-1.9+.35*abs(j),-.54,.72,.85,j*.11-.055,j*.11+.055)
        m.vertices[:,1] += .32*(-.54-m.vertices[:,0])
        yield 'bird',m


def members():
    for role,m in place(kondo.members(),0,0,scale=.75):
        if role in ('track','stile','kick','paper','kumiko'):
            x,y,z = m.bounds.mean(0)
            if y<3.5 and ((abs(x)>10 and abs(z)<1.5) or (z>7 and abs(x)<1.5)):
                continue
        yield role,m
    for turn,s in [(0,1),(2,-1)]:
        for role,m in place(phoenix(),4.7*s,0,turn):
            yield role,m.apply_translation([0,18.33,0])
        yield from place(passage(24,inset=2),12.6*s,0,turn)
        yield from place(pavilion(),40.6*s,0)
        yield from place(passage(16),40.6*s,-4,3)
    yield from place(passage(24,upper=False),0,9.6,1)
