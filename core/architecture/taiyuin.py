"""Taiyūin-inspired mortuary ascent. Three courts climb north (+Z), metres."""
import trimesh
from core.architectural_geometry import extrude_profile
from . import kondo, yomeimon
from .garan import place
from .kigumi import block, sori
from .matsuyama import lift


def dragon():
    """Cross-lapped arm over a post; the projecting nose looks south."""
    profile = [(-2.34,0),(.87,0),(.87,.52),(.22,.52),(.22,.26),
               (-.22,.26),(-.22,.52),(-1.86,.52),(-2.04,.71),
               (-2.22,.71),(-2.32,.46),(-2.7,.4),(-2.7,.24),
               (-2.24,.22),(-2.24,.15),(-2.62,.11),(-2.58,0)]
    arm = extrude_profile(profile,.44)
    arm.vertices[:] = arm.vertices[:,[2,1,0]]*[-1,1,1]
    yield 'dragon',arm
    yield 'yoke',extrude_profile([(-1,0),(-.22,0),(-.22,.26),(.22,.26),
                                  (.22,0),(1,0),(1,.52),(-1,.52)],.44)
    for s in (-1,1):
        for role,r,x in [('gold',.109,.22),('pupil',.061,.306)]:
            eye = trimesh.creation.icosphere(subdivisions=1,radius=r)
            yield role,eye.apply_translation([s*x,.43,-2.1])
        horn = block(-.05,.05,.71,1.01,-2.2,-2.07)
        horn.vertices[:,0] += s*.135
        horn.vertices[:,2] += (horn.vertices[:,1]-.71)*.85
        yield 'gold',horn
    for z in (-1.48,0):
        yield 'shoe',block(-.24,.24,.52,.8,z-.22,z+.22)


def guardian():
    """Open lantern tower: four unbroken core staves inside three skirt roofs."""
    for x in (-1.6,1.6):
        for z in (-1.6,1.6):
            yield 'mast',block(x-.23,x+.23,0,23,z-.23,z+.23)
    for level in range(3):
        h = 5+6*level
        for s in (-1,1):
            for x in (-4,-1.6,1.6,4):
                z = s*4
                yield 'pillar',block(x-.22,x+.22,max(0,h-5),h,z-.22,z+.22)
                yield from lift(dragon(),x,h,z,0 if s<0 else 2)
            for z in (s*4,s*5.48):
                yield 'lintel',block(-5.7,5.7,h+.8,h+1,z-.16,z+.16)
            for x in (-4,4):
                yield 'tie',block(x-.17,x+.17,h+.8,h+1,*sorted((0,s*3.84)))
            # Pierced light screens between the core staves.
            for i in range(15):
                x = .18*(i-7)
                yield 'lattice',block(x-.035,x+.035,h-4.6,h-.4,s*1.6-.05,s*1.6+.05)
            for y in (h-4.8,h-.4):
                yield 'gold',block(-1.37,1.37,y,y+.2,s*1.6-.09,s*1.6+.09)
        yield from sori(6.25,6.25,4.15,2.7,h+1,10)
    for z in (-1.6,1.6):
        yield 'tie',block(-2.2,2.2,23,23.45,z-.2,z+.2)
    yield 'cap',block(-2.2,2.2,23.45,23.7,-2.2,2.2)
    yield from sori(4,4,3.82,3,23.7,10)
    yield 'spire',block(-.18,.18,26.7,30,-.18,.18)
    for i in range(7):
        r = .85-.08*i
        yield 'gold',block(-r,r,27+.36*i,27.12+.36*i,-r,r)


def ascent(base):
    for i in range(40):
        z = .4*i
        y = base+.2*(i+1)
        yield 'step',block(-4,4,base,y,z,z+.4)
        for x in (-4.4,4.4):
            yield 'cheek',block(x-.4,x+.4,base,y+.42,z,z+.4)


def reliquary():
    for y,h,r,top in [(0,.21,1,1),(.21,.36,.86,.54),(.57,1.14,.54,.54),
                      (1.71,.41,.54,1.06),(2.12,.55,1.06,.18),(2.67,.4,.18,.02)]:
        m = trimesh.creation.cylinder(radius=r,height=h,sections=24)
        m.vertices[m.vertices[:,2]>0,:2] *= top/r
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]+[0,y+h/2,0]
        yield 'bronze' if r==.54 else 'gold',m


def members():
    for i,(start,end,width) in enumerate(((-15,31,25),(31,78,22),(78,124,26))):
        y = i*8
        yield 'court',block(-width,width,-2,y,start,end)
        if i<2:
            yield from place(ascent(y),0,end-16)
        for x in (-width+2,width-2):
            for j in range(8):
                yield from lift(reliquary(),x,y,start+2+5.5*j)
    yield from yomeimon.gate()
    for x in (-11,11):
        yield from lift(guardian(),x,8,46)
    yield from lift(kondo.members(),0,16,101)
    yield from lift(place(reliquary(),0,0,scale=.78),0,19.22,104.1)
