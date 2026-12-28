"""Taki-jō — three suspended cascade flights between the cliff keeps. Y up, metres."""
from math import pi
from trimesh.transformations import rotation_matrix
from . import tenshukaku
from .garan import place, slope
from .kigumi import block, sori
from .uto import bored


def pendant():
    """Right end of a bent, origin on deck. Two perpendicular shouldered joints."""
    # Sleeved lintel, draw tongue and transverse retaining pin.
    cap = bored(-.25,.25,-.08,.08,4,4.52,0).apply_scale([4,4,1])
    yield 'sleeve',cap.apply_transform(rotation_matrix(-pi/2,[1,0,0]))
    yield 'neck',bored(-.16,.16,-.56,.25,-.16,.16,0).apply_translation([0,4.56,0])
    yield 'pin',block(-.04,.04,4.52,4.6,-.51,.51)
    # Bottom mortise runs along X instead of Y.
    post = bored(-.08,.08,-.13,1.19,-.24,.24,0).apply_scale([4,4,1])
    post.apply_transform(rotation_matrix(pi/2,[0,1,0]))
    yield 'pendant',post.apply_translation([0,-.76,0])
    yield 'tusk',bored(-.24,.56,-.16,.16,-.16,.16,.28).apply_translation([0,-.76,0])
    yield 'cotter',block(.24,.32,-.80,-.72,-.48,.48)


def bent(y):
    yield 'beam',block(-4.76,4.76,-1.04,-.48,-.24,.24)
    yield 'lintel',block(-4,4,4,4.52,-.32,.32)
    for s in (-1,1):
        yield from place(pendant(),5*s,0,1-s)
        yield from place([
            ('outrigger',block(6,7.6,4,4.52,-.32,.32)),
            ('pier',block(6.64,7.36,-5-y,4,-.36,.36)),
            ('foot',block(6.3,7.7,-6-y,-5-y,-.7,.7))],0,0,1-s)


def bay(rise):
    def grade(x,z):
        return rise*z/4
    for s in (-1,1):
        for u in (1,2.45,4.25):
            yield slope('stringer',s*u-.15,s*u+.15,0,4,lambda x,z: grade(x,z)-.48,.32)
        for u in (1.99,4.43):
            x = s*u
            yield slope('rail',x-.09,x+.09,0,4,lambda x,z: grade(x,z)+1.12,.12)
            for i in range(12):
                z = (i+.5)/3
                yield 'baluster',block(x-.045,x+.045,.16*bool(rise)+i*rise/12,
                                       grade(x,z)+1.12,z-.045,z+.045)
    for i in range(12):
        z,h = i/3,(i+1)*rise/12
        for s in (-1,1):
            a,b = sorted((s*1.8,s*4.6))
            yield 'step',block(a,b,h-.16,h,z,z+1/3)
            if rise:
                yield 'riser',block(a,b,h-.16-rise/12,h-.16,z,z+.013)
            a,b = sorted((s*1.6,s*1.8))
            yield 'curb',block(a,b,h,h+.46,z,z+1/3)
        yield 'bed',block(-1.8,1.8,h-.16,h,z,z+1/3)
        for j in range(16):
            x = -1.6+j*.2
            yield 'rapid' if rise and (i+j*7)%5<2 else 'stream',block(x,x+.2,h,h+.23+.012*((j*3+i)%5),z,z+1/3)


def stair():
    for i in range(13):
        y,z = 6*(i//4)+max(0,i%4-1)*2,-24+4*i
        for role,m in bent(y):
            yield role,m.apply_translation([0,y,z])
        if i==12:
            break
        rise = 2 if i%4 else 0
        for role,m in bay(rise):
            yield role,m.apply_translation([0,y,z])
        for s in (-1,1):
            x = s*7
            yield slope('brace',x-.2,x+.2,z+.36,z+3.64,
                        lambda u,v:-5+(y+rise+8.5)*(v-z-.36)/3.28,.5)
        if not rise:
            for x in (-6,6):
                yield 'plate',block(x-.22,x+.22,y+4.52,y+5.05,z-.6,z+4.6)
            yield from place(sori(8.6,3.6,3.6-0.01,2,y+5.05),0,z+2)
            yield 'ridge',block(-5.1,5.1,y+7.21,y+7.56,z+1.85,z+2.15)


def members():
    yield 'pool',block(-46,46,-7,-6,-31,42)
    for s in (-1,1):
        for i in range(12):
            a,b = sorted((s*(10+i*.18),s*46))
            yield 'cliff',block(a,b,2*i-6,2*i-4,1+i*.55,42)
        for role,m in place(tenshukaku.members(),s*28,24):
            yield role,m.apply_translation([0,18,0])
        a,b = sorted((s*4.6,s*12))
        yield 'landing',block(a,b,17.4,18,24,30)
        for z in (24.2,29.8):
            yield "guard",block(a,b,19.05,19.2,z-.09,z+.09)
            for i in range(24):
                x = s*(4.75+i*.3)
                yield "picket",block(x-.06,x+.06,18,19.05,z-.06,z+.06)
        for z in (25,28.9):
            for x in (6*s,10*s):
                yield "pile",block(x-.33,x+.33,-6,17.4,z-.33,z+.33)
    yield 'headland',block(-12,12,-6,18,30,42)
    for i in range(18):
        yield 'walk',block(-4.6,4.6,17.4,18,24+i/3,24+(i+1)/3)
    yield 'spring',block(-1.6,1.6,18,18.25,24,36)
    for i in range(32):
        x = -1.6+i*.1
        yield "rapid" if i%3==0 else "stream",block(x,x+.1,-6,.23,-24.3-.04*(i%4),-24)
    yield from stair()
