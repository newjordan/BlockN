"""Sanbutsu-ji inspired hanging temples. Y up; the cliff opens toward -Z."""
from core.architectural_geometry import extrude_profile
from . import kondo
from .kigumi import block


LANDINGS = ((-30,-17),(-10,10),(17,30))


def bent(x):
    # Square heel enters a blind rock pocket. The head is cut level under the needle.
    profile = [(-1.2,10.5),(-2,10.5),(-8.5,19),(-7.8,19),(-2,11.4),(-1.2,11.4)]
    raker = extrude_profile(profile,.46)
    raker.vertices[:] = raker.vertices[:,[2,1,0]]*[-1,1,1]+[x,0,0]
    yield 'raker',raker
    for y,h in ((0,10.5),(11.4,19)):
        yield 'lip',block(x-.23,x+.23,y,h,-2,-1.2)
    yield 'back',block(x-.23,x+.23,0,19,-1.2,11)
    yield 'needle',block(x-.28,x+.28,19,19.5,-9.2,8)


def precipice():
    left = -32
    for a,b in LANDINGS:
        for x in range(a+1,b,2):
            yield 'ishi',block(left,x-.23,0,19,-2,11)
            yield from bent(x)
            left = x+.23
    yield 'ishi',block(left,32,0,19,-2,11)
    # Receding strata below the heels and a stepped natural vault above the roofs.
    for x in range(-32,32,2):
        d = (x*7%11)/8
        for i in range(5):
            yield 'ishi',block(x,x+2,2*i,2*i+2,-8+i*1.2-d,-2)
        central = abs(x+1)<12
        z = 9 if central else 8
        h = 35 if central else 30
        yield 'ishi',block(x,x+2,19,h,z,11)
        for i in range(4):
            y = h+1.25*i
            yield 'ishi',block(x,x+2,y,42+d if i==3 else y+1.25,z-(z+6)*(i+1)/4-d,11)


def landing(a,b):
    for i in range(18):
        z = -8.5+i*.95
        yield 'sleeper',block(a,b,19.5,19.86,z-.15,z+.15)
    for i in range((b-a)*4):
        x = a+i*.25
        yield 'board',block(x,x+.25,19.86,20,-9,8)
    for i in range(a,b):
        yield 'baluster',block(i+.44,i+.56,20,21,-8.95,-8.83)
    for y in (20.35,21):
        yield 'rail',block(a,b,y,y+.1,-8.83,-8.71)
    scale = .55 if a==-10 else .32
    for role,m in kondo.members():
        if role not in ('plinth','approach','joist','board'):
            m.vertices[:] = (m.vertices-[0,1.2,0])*[scale,scale*1.16,scale]+[(a+b)/2,20,0]
            yield role,m


def gallery():
    # Through hangers flank the overhead girder and cradle transverse floor beams.
    for z in (-8.8,-6.4):
        for x in (9,18):
            yield 'pier',block(x-.2,x+.2,20,23.4,z-.2,z+.2)
        yield 'girder',block(8.6,18.4,23.4,23.92,z-.18,z+.18)
        for y in (20.35,21):
            yield 'rail',block(10,17,y,y+.1,z-.18,z+.18)
        for x in (10.5,12,13.5,15,16.5):
            for s in (-1,1):
                v = z+s*.24
                yield 'hanger',block(x-.09,x+.09,19.18,23.92,v-.06,v+.06)
            yield 'capkey',block(x-.12,x+.12,23.92,24.08,z-.35,z+.35)
            yield 'shoe',block(x-.26,x+.26,19.02,19.18,z-.35,z+.35)
    for x in (10.5,12,13.5,15,16.5):
        # Hangers outside the walking strip; bottom keys carry the crossheads.
        yield 'crosshead',block(x-.09,x+.09,19.18,19.54,-8.98,-8.62)
        yield 'crosshead',block(x-.09,x+.09,19.18,19.54,-6.58,-6.22)
        yield 'transom',block(x-.24,x-.09,19.18,19.54,-8.96,-6.24)
        yield 'transom',block(x+.09,x+.24,19.18,19.54,-8.96,-6.24)
    for z in (-8.35,-6.85):
        yield 'runner',block(10,17,19.54,19.86,z-.09,z+.09)
    for i in range(28):
        x = 10+i*.25
        yield 'walk',block(x,x+.25,19.86,20,-8.5,-6.7)


def members():
    yield from precipice()
    for a,b in LANDINGS:
        yield from landing(a,b)
    for s in (-1,1):
        for role,m in gallery():
            yield role,m.apply_scale([s,1,1])
