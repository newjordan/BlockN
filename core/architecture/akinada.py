"""Aki Nada: imagined three-station sea pilgrimage. Deck Y=0, metres."""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place, slope
from .kigumi import block, wedged_bent
from .stave import _pierced


def cap():
    """Slide cheeks onto shoulder from either shore, drive opposing keys along Z."""
    yield 'foot',block(-.46,.46,-4,-1.5,-.46,.46)
    outline = [(-.3,-1.5),(.3,-1.5),(.3,-.55),(-.3,-.55)]
    eye = [(-.12,-1),(.12,-1),(.12,-.8),(-.12,-.8)]
    yield 'neck',_pierced(outline,eye,-.3,.6)
    for turn in (0,2):
        m = extrude_profile([(-1,0),(-.3,0),(-.3,.3),(.3,.3),(.3,0),(1,0),(1,.6),(-1,.6)],.5)
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]+[0,-1.25,0]
        yield from place([('cheek',m)],0,0,turn)
    for upper in (False,True):
        m = block(-.12,.12,-1,-.8,-.82,.82)
        v = m.vertices
        mask = np.isclose(v[:,1],-1 if upper else -.8)
        v[mask,1] = -.9+.08*v[mask,2]
        yield 'key',m


def platform(width,depth,xs,zs):
    for x in xs:
        for z in zs:
            yield from place(cap(),x,z)
        for a in (x-.8,x+.8):
            yield 'joist',block(a-.16,a+.16,-1,-.2,-depth/2,depth/2)
    for i in range(depth*5):
        z = i/5-depth/2
        yield 'board',block(-width/2,width/2,-.2,0,z,z+.2)


def canopy(half,run,y,rise):
    def height(x,z):
        return y+rise*(1-abs(z)/run)**1.6+.86*(abs(x)/half)**8
    for s in (-1,1):
        for i in range(half*8):
            x = i/4-half
            for j in range(run*3):
                z = j/3 if s>0 else -(j+1)/3
                yield slope('kawara',x,x+.25,z,z+1/3,height,.11)
                if not i%2:
                    yield slope('spar',x,x+.14,z,z+1/3,lambda a,b: height(a,b)-.28,.28)
                if j==run*3-1:
                    yield slope('gold',x,x+.25,z,z+1/3,lambda a,b: height(a,b)-.43,.15)
        for i in range(4):
            a,b = sorted([s*(half-1+i/4),s*(half-.75+i/4)])
            for k in (-1,1):
                m = block(a,b,0,2.6,-.11,.11)
                m.vertices[:,2] += k*(m.vertices[:,1]-1.1)*.72
                yield 'chigi',m.apply_translation([0,y+rise-.4,0])
    for i in range(2*half):
        yield slope('ridge',i-half,i-half+1,-.24,.24,lambda x,z: height(x,0)+.11,.38)


def hall(h):
    yield from platform(24,16,range(-10,11,4),range(-6,7,4))
    for z in (-5,0,5):
        yield from wedged_bent(10,z,0,h)
        for x in range(-6,7,4):
            yield 'pillar',block(x-.24,x+.24,0,h-.65,z-.24,z+.24)
        for x in range(-10,11,4):
            for i in range(4):
                r = .3+.15*i
                yield 'bracket',block(x-r,x+r,h+.25*i,h+.25*(i+1),z-r,z+r)
    for x in range(-10,11,4):
        yield 'tie',block(x-.23,x+.23,h+1,h+1.48,-6,6)
        yield 'king',block(x-.2,x+.2,h+1.48,h+5.72+.86*(abs(x)/13)**8,-.2,.2)
        for z in (-5,5):
            yield 'queen',block(x-.2,x+.2,h+1.48,h+1.72+.86*(abs(x)/13)**8+4*(3/8)**1.6,z-.2,z+.2)
    for z in (-5,5):
        for i in (-10,-6,2,6):
            for lo,hi in ((0,.12),(h-1,h-.65)):
                yield 'sill',block(i+.24,i+3.76,lo,hi,z-.12,z+.12)
            for j in range(14):
                x = i+.25+j*.25
                yield 'paper',block(x,x+.25,.12,h-1,z-.04,z+.04)
                yield 'renji',block(x,x+.05,.12,h-1,z-.09,z-.04)
    for i in range(4):
        yield 'dais',block(-3+i*.25,3-i*.25,.24*i,.24*i+.24,.4+i*.25,4)
    yield from canopy(13,8,h+2,4)


def crossing():
    for x,z in ((0,-3),(18,3)):
        yield from place(platform(4,2,[0],[0]),x,z)
    yield from place(platform(22,4,range(-9,10,3),[0]),9,0)
    for x in range(0,19,3):
        yield from place(wedged_bent(1.6,0,0,3.8),x,0,1)
        for s in (-1,1):
            if (x,s) not in ((0,-1),(18,1)):
                yield 'rail',block(x-1.5,x+1.5,1,1.16,s*1.6-.08,s*1.6+.08)
    for s in (-1,1):
        yield 'plate',block(-2,20,3.8,4.12,s*1.6-.15,s*1.6+.15)
    yield from place(canopy(11,3,4.4-1.6*(4/9)**1.6,1.6),9,0)


def members():
    for i,h in enumerate((6,9,12)):
        yield from place(hall(h),18*i-18,24*i)
        if i<2:
            yield from place(crossing(),18*i-18,24*i+12)
