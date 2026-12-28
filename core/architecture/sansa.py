"""Korean-inspired mountain monastery. Drum gate faces downhill (-Z)."""
import trimesh
from core.architectural_geometry import extrude_profile
from . import kondo
from .kigumi import block, sori
from .matsuyama import lift
from .taiyuin import ascent


def gongpo():
    """Three wing rails drop into independent half-depth saddles on one spine."""
    profile = [(-1.65,0),(1.15,0),(1.15,.48)]
    for c in (.75,0,-.75):
        profile.extend([(c+.16,.48),(c+.16,.24),(c-.16,.24),(c-.16,.48)])
    profile.extend([(-1.36,.48),(-1.88,.82),(-1.78,.36)])
    spine = extrude_profile(profile,.32)
    spine.vertices[:] = spine.vertices[:,[2,1,0]]*[-1,1,1]
    yield 'spine',spine
    for i,c in enumerate((.75,0,-.75)):
        a = .91+i*.32
        wing = extrude_profile([(-a+.34,0),(-.16,0),(-.16,.24),(.16,.24),(.16,0),
                                (a-.34,0),(a,.29),(a,.55),(a-.24,.48),
                                (.24-a,.48),(-a,.55),(-a,.29)],.32)
        yield 'wing',wing.apply_translation([0,0,c])
        for x in (.46-a,a-.46):
            y = .48
            yield 'pad',block(x-.11,x+.11,y,.76,c-.16,c+.16)
        yield 'crown',block(-a,a,.76,.94,c-.14,c+.14)


def instruments():
    # Hollow, open-ended wooden fish: tapered rings along X.
    stations = [(-3,.35),(-2,.88),(-1,1),(1,.78),(2,.31),(2.6,.19)]
    for (x,r),(u,t) in zip(stations,stations[1:]):
        ring = trimesh.creation.annulus(.78,1,height=u-x,sections=32)
        v = ring.vertices
        v[:,:2] *= ((r+t)/2+(t-r)*v[:,2:]/(u-x))
        v[:] = v[:,[2,0,1]]+[(x+u)/2,3,0]
        yield 'moktak',ring
    for s in (-1,1):
        eye = trimesh.creation.icosphere(subdivisions=2,radius=.19)
        yield 'gold',eye.apply_translation([-2,3.22,s*.84])
        fin = extrude_profile([(2.6,-.18),(3.62,-.93),(3.29,0),(3.62,.93),(2.6,.18)],.23)
        if s==1:
            yield 'fin',fin.apply_translation([0,3,0])
        yield 'cord',block(s-.045,s+.045,3.78 if s>0 else 4,5,-.045,.045)
    yield 'hanger',block(-10,10,5,5.4,-.19,.19)
    for z,r,h,role in [(0,1.76,2.6,'drum'),(-1.36,1.8,.12,'hide'),(1.36,1.8,.12,'hide')]:
        yield role,trimesh.creation.cylinder(radius=r,height=h,sections=48).apply_translation([0,2.22,z])
    for x in (-1,1):
        yield 'cradle',block(x-.15,x+.15,0,.87,-1.62,1.62)


def pavilion():
    for level in (0,1):
        base = level*7
        for s in (-1,1):
            for x in range(-10,11,4):
                z = 5*s
                yield 'pillar',block(x-.29,x+.29,base,base+5.4,z-.29,z+.29)
                yield from lift(gongpo(),x,base+5.4,z,0 if s<0 else 2)
            for d in (4.25,5,5.75):
                yield 'beam',block(-11,11,base+6.34,base+6.8,s*d-.15,s*d+.15)
        for x in (-10,10):
            yield 'pillar',block(x-.29,x+.29,base,base+6.34,-.29,.29)
        for i in range(41):
            x = i*.5-10
            yield 'joist',block(x-.09,x+.09,base+6.8,base+6.9,-6,6)
        for i in range(40):
            yield 'board',block(-10.5,10.5,base+6.9,base+7,-6+.3*i,-5.7+.3*i)
        yield from sori(13,8,7.8 if level else 2,5 if level else 1.25,base+7,14 if level else 6)
    for x in (-5,0,5):
        yield "king",block(x-.16,x+.16,14,18.7,-.16,.16)
    yield "beam",block(-5.2,5.2,18.7,19,-.18,.18)
    yield 'ridge',block(-5.4,5.4,19,19.42,-.22,.22)
    for r,m in instruments():
        yield r,m.apply_translation([5 if r in ('drum','hide','cradle') else 0 if r=='hanger' else -5,7,0])


def members():
    yield 'court',block(-31,31,-2,0,-16,28)
    yield 'court',block(-25,25,-2,8,28,73)
    yield from pavilion()
    yield from lift(ascent(0),0,0,12)
    yield from lift(kondo.members(),0,8,51)
    for x in (-22,22):
        yield from lift(pavilion(),x,0,6,1)
