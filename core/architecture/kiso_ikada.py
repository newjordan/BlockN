"""Kiso Ikada: speculative five-gate raft palace. Metres Y up, launch along X."""
from math import atan, cos, sin, pi
from trimesh.creation import cylinder
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .garan import place
from .hida import timber
from .kigumi import block, sori, wedged_bent, tokyo
from .nagasaki_jaodori import eye


GRADE = rotation_matrix(-atan(.24),[0,0,1])
GRADE[1,3] = 10


def catch(angle=0):
    """Split journals with registering steps. Pawl lifts clear of the stop face."""
    if not 0<=angle<=pi/6:
        raise ValueError('release stroke')
    for side in (-1,1):
        for s in (-1,1):
            line = [(-.56,0),(-.42,0),(-.42,.105),(-.29,.105),(-.29,0)]
            line += [(.156*cos(i*pi/16),s*.156*sin(i*pi/16)) for i in range(16,-1,-1)]
            line += [(.29,0),(.29,-.105),(.42,-.105),(.42,0),(.56,0),(.56,s*.4),(-.56,s*.4)]
            part = extrude_profile(line,.32)
            yield 'saddle' if s<0 else 'bonnet',part.apply_translation([0,.6,.48*side])
    yield 'axle',cylinder(.15,1.5,sections=32).apply_translation([0,.6,0])
    pawl = eye(1,0,-.24,.24)
    v = pawl.vertices
    front = v[:,0]>.84
    v[front,0] = 2
    v[front,1] = .2+.5*v[front,1]
    pawl.apply_transform(rotation_matrix(angle,[0,0,1]))
    yield 'pawl',pawl.apply_translation([0,.6,0])


def tooth():
    return extrude_profile([(2,0),(3.25,0),(3.25,.08),(2.14,.87),(2,.87)],.52)


def cradle():
    for s in (-1,1):
        z = s*2.6
        yield 'runner',block(-6,6,0,.5,z-.3,z+.3)
        for x in (-4,4):
            yield from place(catch(),x,4*s)
            for t in (-1,1):
                c = 4*s+.48*t
                yield 'hanger',block(x-.56,x+.56,1,1.8,c-.16,c+.16)
            a,b = sorted((2.3*s,4.65*s))
            yield 'outrigger',block(x-.56,x+.56,1.8,2.12,a,b)
            yield 'stanchion',block(x-.4,x+.4,.5,1.8,z-.3,z+.3)
    for x in range(-5,6,2):
        yield 'bolster',block(x-.25,x+.25,.5,.86,-3,3)
    for i in range(-3,4):
        log = cylinder(.31,13,sections=16).apply_transform(rotation_matrix(pi/2,[0,1,0]))
        yield 'hinoki',log.apply_translation([0,1.17,i*.65])
    for x in (-5,5):
        yield 'binding',block(x-.12,x+.12,1.48,1.64,-2.3,2.3)


def launch():
    for i in range(-40,40):
        yield 'board',block(i,i+1,-.32,0,-5,5)
        for s in (-1,1):
            if i%4==0:
                yield 'tooth',tooth().apply_translation([i,0,4*s])
            yield 'curb',block(i,i+1,0,.32,s*3.1-.13,s*3.1+.13)
    for s in (-1,1):
        for z in (2.6*s,4*s):
            yield 'stringer',block(-40,40,-.9,-.32,z-.25,z+.25)
    for x in (-28,-8,12,32):
        yield from place(cradle(),x,0)


def gate(h):
    for x in range(-12,13,4):
        for r in (6,9):
            for role,m in wedged_bent(r,x,-2,h):
                yield from place([(role,m)],0,0,3)
        for s in (-1,1):
            yield from tokyo(x,h,9*s,s)
            for y in range(2,h-3,5):
                if x<12:
                    yield 'brace',timber((x,y,9*s),(x+4,y+4,9*s),.16)
    for s in (-1,1):
        for y in range(2,h,5):
            yield 'nuki',block(-12.4,12.4,y-.3,y,9*s-.18,9*s+.18)
            for i in range(60):
                a,b = sorted((s*6,s*9))
                x = i*.4-12
                yield 'deck',block(x,x+.4,y,y+.15,a,b)
                yield 'rail',block(x,x+.09,y+.15,y+1.2,s*8.65-.05,s*8.65+.05)
            yield 'rail',block(-12,12,y+1.2,y+1.36,s*8.65-.09,s*8.65+.09)
        yield 'keta',block(-13,13,h+.64,h+1,9.32*s-.2,9.32*s+.2)
    yield from sori(15,11,10.9,8,h+.35,16)
    yield 'ridge',block(-4.6,4.6,h+8.35,h+9,-.28,.28)
    for x in (-4,4):
        yield 'shachi',timber((x,h+9,0),(x*1.45,h+11,0),.27)


def members():
    yield 'river',block(-46,50,-2,-1.5,-59,59)
    for lane in range(-2,3):
        z = 23*lane
        yield from place(gate(43-8*abs(lane)),-22,z)
        for role,m in launch():
            yield role,m.apply_transform(GRADE).apply_translation([0,0,z])
        for i in range(-36,37,6):
            x,y = (GRADE@[i,-.9,0,1])[:2]
            yield 'transom',block(x-.35,x+.35,y-.6,y,z-5,z+5)
            for s in (-1,1):
                yield 'pier',block(x-.3,x+.3,-2,y-.6,z+s*4-.3,z+s*4+.3)
                yield 'knee',timber((x,y-2,z+s*4),(x,y-.6,z+s*2),.17)
