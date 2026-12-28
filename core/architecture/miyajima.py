"""Imagined tidal Bugaku court extending the Itsukushima study. Y up, metres."""
from .itsukushima import offshore, platform, precinct, sanctuary
from .garan import gallery, place
from .kigumi import block, sori, wedged_bent


def retainer(lift):
    """Local guide at origin, deck to port. Tapered stop bears on both eye rails."""
    if not 0 <= lift <= .6:
        raise ValueError('outside stop travel')
    yield 'guide', block(-.24,.24,-4,.6,-.24,.24)
    for z in (-.24,.10):
        yield 'cheek', block(-.24,.24,.6,1.22,z,z+.14)
    # Wedge driven along X into the matching sloped soffit of the head.
    for role,r,lo,hi in [('stop',.76,.6,.8),('head',.24,.8,1.22)]:
        m = block(-r,r,lo,hi,-.1,.1)
        face = m.vertices[:,1] == .8
        m.vertices[face,1] += .16*m.vertices[face,0]
        yield role,m
    for z in (-.54,.28):
        yield 'horn', block(-.9,.64,lift-.3,lift,z,z+.26)
    for x in (-.64,.28):
        yield 'eye', block(x,x+.36,lift-.3,lift,-.28,.28)


def stage(lift):
    for i in range(20):
        x = -6+i*.6
        yield 'pontoon', block(x+.02,x+.58,lift-1.8,lift-.72,-6,6)
    for z in range(-5,6,2):
        yield 'bearer', block(-6,6,lift-.72,lift-.3,z-.2,z+.2)
    for i in range(48):
        x = -6+i*.25
        yield 'hinoki', block(x,x+.25,lift-.3,lift,-6,6)
    for s in (-1,1):
        for z in (-5,-1,1,5):
            yield from place(retainer(lift),6.9*s,z,0 if s==1 else 2)


def tower():
    """Stacked open music lofts; inner posts seat on the preceding transverse ties."""
    for i,r in enumerate((8,6,4)):
        base = i*8
        for x in range(-r,r+1,2):
            yield from place(wedged_bent(r,0,base,base+7.5),x,0,1)
            yield 'beam', block(x-.24,x+.24,base+7.5,base+8,-r-.4,r+.4)
        for s in (-1,1):
            z = s*r
            yield 'plate', block(-r-.4,r+.4,base+8,base+8.42,z-.24,z+.24)
            for j in range(-r+1,r,2):
                yield 'screen', block(s*r-.1,s*r+.1,base,base+1.24,j-1,j+1)
                for k in range(8):
                    a = j-1+k*.25
                    yield 'lath', block(s*r-.06,s*r+.06,base+1.24,base+7.5,a,a+.07)
        if i<2:
            for j in range(8*r-20):
                z = -r+2.5+j*.25
                yield 'loft', block(-r,r,base+8,base+8.2,z,z+.25)
        yield from sori(r+3,r+3,4.5 if i<2 else 6.6,3.6 if i<2 else 6,base+7.1,14)
    yield 'seat', block(-2,2,24,24.32,-.46,.46)
    yield 'spire', block(-.4,.4,24.32,34,-.4,.4)
    for i in range(7):
        a = 1.1-i*.11
        yield 'gilt', block(-a,a,29.4+i*.6,29.61+i*.6,-a,a)


def members(lift=0):
    yield 'bed', block(-60,60,-4.4,-4,-56,44)
    yield 'water', block(-60,60,-1.4+lift,-1.3+lift,-56,44)
    for role,m in precinct():
        if role not in ('rail','newel','handrail','paving'):
            yield role,m
    yield from sanctuary()
    yield from offshore()
    yield from platform(-48,48,36)
    for x in (-2,2):
        for start in (10,30):
            yield from place(platform(start,18 if start==10 else 34,0),x,0,1)
    yield from place(stage(lift),0,24)
    for s in (-1,1):
        x = s*28
        for z in range(12,30,4):
            yield from platform(x-10,x+10,z)
        yield from place(tower(),x,20)
        for u,start,end in ((x,2,10),(x,30,34),(44*s,2,34)):
            yield from place(platform(start,end,0),u,0,1)
        for u,z,turn in ((44*s,18,1),(24*s,36,0)):
            for role,m in place(gallery(-12,12),u,z,turn):
                if role not in ('plaster','sill','paving'):
                    yield role,m
