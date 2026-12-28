"""Uji river temple. Faceted covered bridges, side choir lofts and fishing stages."""
from core.architectural_geometry import extrude_profile
from . import kondo
from .garan import place
from .itsukushima import fence
from .kigumi import block, wedged_bent
from .phoenix import passage, pavilion, phoenix


def bay():
    # A cross saddle drops into four open housings; its top is flush with the ribs.
    profile = [(0,.08),(4,.08),(4,.78),(2.2,.78),(2.2,.48),
               (1.8,.48),(1.8,.78),(0,.78)]
    for z in (-1.5,-.5,.5,1.5):
        yield 'archrib',extrude_profile(profile,.32).apply_translation([0,0,z])
    yield 'saddle',block(1.8,2.2,.48,.78,-2.23,2.23)
    for role,m in passage(4,upper=False):
        if role in ('walk','wallplate','spine','ridge','taruki','kawara'):
            yield role,m
    yield from place(wedged_bent(1.5,0,.9,4.15),2,0,1)
    yield 'shortking',block(1.88,2.12,3.76,4.9,-.12,.12)
    for z in (-1.86,1.86):
        for role,m in place(fence(4),0,z):
            yield role,m.apply_translation([0,.9,0])


def rise(x):
    return 3*(1-((x-16)/16)**2)


def bridge():
    for x in range(0,32,4):
        for role,m in bay():
            m.vertices[:,1] += rise(x)+m.vertices[:,0]*(rise(x+4)-rise(x))/4
            yield role,m.apply_translation([x,0,0])
    for x in (0,8,24,32):
        a,b = max(0,x-.4),min(32,x+.4)
        for z in (-1.5,1.5):
            yield 'pile',block(a,b,-1,rise(x)-.34,z-.33,z+.33)
        for i in (x-4,x):
            if 0<=i<32:
                cap = block(max(a,i),min(b,i+4),rise(x)-.34,rise(x)+.08,-2,2)
                top = cap.vertices[:,1]>rise(x)
                cap.vertices[top,1] += (cap.vertices[top,0]-x)*(rise(i+4)-rise(i))/4
                yield 'springer',cap


def sanctuary():
    for role,m in kondo.members():
        x,y,z = m.bounds.mean(0)
        if role in ('track','stile','kick','paper','kumiko') and abs(x)>13 and abs(z)<2 and y<7:
            continue
        yield role,m
    for s in (-1,1):
        # Side lofts flank the open central volume between the inner post rows.
        for x in (2.8*s,5.2*s):
            for z in (-5,5):
                yield 'loftpost',block(x-.18,x+.18,1.2,6.9,z-.18,z+.18)
            yield 'summer',block(x-.16,x+.16,6.9,7.26,-5.8,5.8)
        a,b = sorted((s*2.45,s*5.55))
        for j in range(24):
            z = -5.75+.5*j
            yield 'joist',block(a,b,7.26,7.5,z-.1,z+.1)
        for j in range(48):
            z = -6+j*.25
            yield 'board',block(a,b,7.5,7.62,z,z+.25)
        for role,m in place(fence(12),2.6*s,-6,1):
            yield role,m.apply_translation([0,7.62,0])
        for role,m in place(phoenix(),6*s,0,0 if s>0 else 2):
            yield role,m.apply_translation([0,24.44,0])


def members():
    yield 'river',block(-64,64,-1.25,-1,-29,19)
    yield from sanctuary()
    for turn,s in [(0,1),(2,-1)]:
        for role,m in place(bridge(),16.8*s,0,turn):
            yield role,m.apply_translation([0,.3,0])
        for role,m in place(pavilion(),52.8*s,0):
            yield role,m.apply_translation([0,.3,0])
        for x in (-3.6,-1.5,1.5,3.6):
            for z in (-3.5,-1.5,1.5,3.5):
                u = 52.8*s+x
                yield 'pile',block(u-.31,u+.31,-1,.3,z-.31,z+.31)
        for i in range(32):
            z = -4-(i+1)*.25
            yield 'walk',block(52.8*s-3,52.8*s+3,1.06,1.2,z,z+.25)
        for x in (-2.6,0,2.6):
            u = 52.8*s+x
            yield 'runner',block(u-.16,u+.16,.76,1.06,-12,-4)
            for z in (-11.6,-8,-4.4):
                yield 'pile',block(u-.23,u+.23,-1,.76,z-.23,z+.23)
