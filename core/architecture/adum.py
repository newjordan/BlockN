"""Adum council courts, imaginative Asante-inspired timber study (Y up, m).
Eight open audience houses surround a high assembly canopy. The radial
finger joints are a design experiment, not documented historical practice.
"""
from math import cos, sin, pi
from .kigumi import solid

N = 24
STEP = 2*pi/N


def wedge(i, r, R, y, Y, thickness, a=0, b=1):
    """Subdivide a polygon face by chord fraction, not by angle."""
    c,s = cos(i*STEP),sin(i*STEP)
    dx,dz = cos((i+1)*STEP)-c,sin((i+1)*STEP)-s
    return solid([(v*(c+t*dx),h,v*(s+t*dz))
                  for v,k in ((r,y),(R,Y)) for h in (k,k+thickness) for t in (a,b)])


def socket(i,h):
    """Alternating single and double tenons; stagger butt joints around drum."""
    for j in range(3):
        y = h+.4*j
        r = 1.55 if (i+j)%2 else 2.75
        yield 'drum',wedge(i,.32,r,y,y,.4)
        yield 'finger',wedge(i,r,3.2,y,y,.4)


def profile(t,h):
    return 3.2+8*t, h-(h-5)*(1-(1-t)**1.65)


def fan(i,h):
    yield from socket(i,h)
    yield 'crest',wedge(i,.08,3.2,h+3.6,h+1.2,.25)
    yield 'mast',wedge(i,.08,.32,0,0,h+3.6)
    for j in range(18):
        r,y = profile(j/18,h)
        R,Y = profile((j+1)/18,h)
        yield 'rafter',wedge(i,r,R,y,Y,.42,.4,.6)
        for a,b in ((0,.4),(.6,1)):
            yield "purlin",wedge(i,r,r+.2*(R-r),y+.24,y+.24+.2*(Y-y),.18,a,b)
        for k in range(3):
            d = abs((3*i+k)%12-5.5)+abs(j%9-4)
            color = 'straw' if d>4 else 'ochre' if d>2 else 'charcoal'
            yield color,wedge(i,r,R,y+.42,Y+.42,.18,k/3,(k+1)/3)
    yield 'valance',wedge(i,11,11.2,4.57,4.57,.43)
    # Match both end beds of the plate to the actual underside of the fan.
    r,y = profile(13/18,h)
    R,Y = profile(14/18,h)
    plate = wedge(i,r,R,4.65,4.65,.1)
    plate.vertices[2:4,1] = y
    plate.vertices[6:,1] = Y
    yield 'plate',plate
    yield 'post',wedge(i,r,R,0,0,4.65,.39,.61)
    for k in range(8):
        yield 'band',wedge(i,r-.05,r,.5+k*.49,.5+k*.49,.14,.39,.61)


def court(h):
    for i in range(N):
        yield from fan(i,h)
        yield 'earth',wedge(i,.08,10,-.75,-.75,.75)
        yield 'dais',wedge(i,.32,2.8,0,0,.36)
        if i%6 in (0,5):
            for j in range(4):
                r = 10+.35*j
                yield 'tread',wedge(i,r,r+.35,-.75,-.75,.6-.15*j)
            continue
        for j in range(3):
            r = 4+j*1.44
            for t in (.18,.74):
                yield 'leg',wedge(i,r,r+.58,0,0,.38,t,t+.08)
            yield 'seat',wedge(i,r,r+.58,.38,.38,.14)
            yield 'back',wedge(i,r+.48,r+.58,.52,.52,.54)
        yield 'wattle',wedge(i,8.4,8.65,0,0,1.5)
        for j in range(7):
            for k in range(11):
                d = abs(k-5)+abs(j-3)
                role = 'lime' if d in (2,4) else 'red' if d<4 else 'coal'
                yield role,wedge(i,8.65,8.74,.05+.2*j,.05+.2*j,.2,k/11,(k+1)/11)


def members():
    for x in (-27,0,27):
        for z in (-27,0,27):
            h = 23 if x==z==0 else 17 if x*z else 14
            for role,m in court(h):
                yield role,m.apply_translation((x,0,z))
