"""Matsue Hane — imagined lake citadel with four bascule crossings, Y up.
Split cypress boxes slide together around the journals; transverse butterfly
splines capture both halves. Motion prescribed, not a hoist simulation.
"""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place
from .kigumi import block, sori, wedged_bent, tokyo
from .mino import sleeve
from .tenshukaku import members as keep


H = 6.8


def stock(flare=.06):
    def across(profile,width):
        m = extrude_profile(profile,width)
        m.vertices[:] = m.vertices[:,[2,0,1]]
        return m
    # Profile in Y,Z; the bearing bore has the same 48 flats as the journal.
    a,b = .09,.09+flare
    arc = [(.305*np.sin(t),.305*np.cos(t)) for t in np.linspace(0,np.pi,25)]
    for s,name in ((1,'capbox'),(-1,'bedbox')):
        edge = [(0,.62-a),(.29,.62-b),(.29,.62+b),(0,.62+a),(0,.9),(.55,.9)]
        outline = arc+[(y,-z) for y,z in edge]+edge[::-1]
        yield name,across([(s*y,z) for y,z in outline],.8)
        yield ('lakekey' if s>0 else 'landkey'),across([(y,s*.62+z) for y,z in
            [(0,a),(.29,b),(.29,-b),(0,-a),(-.29,-b),(-.29,b)]],1.12)


def leaf():
    yield 'arbor',block(-3.3,3.3,-.18,.18,-.18,.18)
    for s in (-1,1):
        yield 'journal',sleeve(.96,.18,.3,True).apply_translation([2.8*s,0,0])
        x = 1.85*s
        yield 'hub',sleeve(.4,.18,.28,True,True).apply_translation([x,0,0])
        yield 'girder',block(x-.2,x+.2,-.25,.28,.28,7.99)
        for i in range(10):
            z = .61+i*.8
            yield 'baluster',block(x-.07,x+.07,.4,1.44,z-.07,z+.07)
            yield 'gilt',block(x-.09,x+.09,1.56,1.65,z-.09,z+.09)
        for h in (.78,1.44):
            yield 'rail',block(x-.1,x+.1,h,h+.12,.5,7.99)
    for i in range(32):
        yield 'plank',block(-2.2,2.2,.28,.4,i*.25,i*.25+.24)


def pivots():
    for k in range(4):
        for r,d in ((16,0),(32,2)):
            radial = np.array([(0,0,1),(-1,0,0),(0,0,-1),(1,0,0)][k])
            axis = np.cross([0,1,0],radial)
            yield (k+d)%4,r*radial+[0,H,0],axis if not d else -axis


def stroke(time,index):
    return -1.26*np.sin(np.pi*np.clip((time-index//2)/5,0,1))**2


def moving():
    for turn,p,_ in pivots():
        for role,m in place(leaf(),p[0],p[2],turn):
            yield role,m.apply_translation([0,H,0])


def lookout():
    for r in (16,32):
        for s in (-1,1):
            x = 2.8*s
            yield 'pile',block(x-.4,x+.4,-1,H-.55,r-.9,r+.9)
            for role,m in stock():
                yield role,m.apply_translation([x,H,r])
    for lo,hi in ((12,15.7),(32.3,46)):
        w = 2.2 if lo==12 else 7
        for z in np.linspace(lo,hi,round((hi-lo)*4)+1)[:-1]:
            yield 'floor',block(-w,w,7,7.2,z,z+(hi-lo)/round((hi-lo)*4))
        for x in np.linspace(-w+.3,w-.3,4):
            yield 'sill',block(x-.2,x+.2,6.56,7,lo,hi)
            for z in np.linspace(lo+.35,hi-.35,2 if lo==12 else 5):
                yield 'pile',block(x-.22,x+.22,-1,6.56,z-.22,z+.22)
    for level in range(2):
        w,h = 5-2*level,7.2+5*level
        if level:
            yield 'floor',block(-3.3,3.3,h-.2,h,-3.3,3.3).apply_translation([0,0,39])
        for z in np.linspace(-w,w,5):
            yield from wedged_bent(w,39+z,h,h+3.5)
            yield 'keta',block(-w-.2,w+.2,h+3.5,h+3.84,38.8+z,39.2+z)
        for s in (-1,1):
            for x in np.linspace(-w,w,7):
                yield from tokyo(x,h+3.84,39+s*w,s)
            yield 'rail',block(s*w-.1,s*w+.1,h+.95,h+1.15,39-w,39+w)
            for z in np.arange(-w,w,.2):
                yield 'renji',block(s*w-.04,s*w+.04,h,h+.95,39+z,39+z+.07)
        yield from place(sori(w+2,w+2,3 if not level else 4.98,2+level,h+4.3),0,39)
    yield 'gilt',block(-.22,.22,19.6,21.6,38.78,39.22)


def members():
    yield 'lake',block(-53,53,-1.3,-1,-53,53)
    yield from keep()
    for k in range(4):
        if k%2==0:
            yield "apron",block(-2.2,2.2,7,7.2,*sorted([(-1)**(k//2)*r for r in (10,12)]))
        yield from place(lookout(),0,0,k)
    yield from moving()
