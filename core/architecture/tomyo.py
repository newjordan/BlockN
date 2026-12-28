"""Tōmyō — mountain lantern temple. Three tiers of pinned radial forks (Y up)."""
from math import pi
from trimesh.transformations import rotation_matrix
from .kaidanin import fan
from .kigumi import block, mitesaki, wedged_bent
from .kyozo import turn
from .uto import bored
from .yumedono import drum, sector


def fork(x,h,low,high):
    """Longitudinal grain along radius in the cheeks, vertical in the pendant.
    Local X of the drawbore becomes outward depth; taper the key across the fork.
    """
    for role,a,b,c,d,e,f in [('pendant',-.22,.22,low-h,high-h,-.14,.14),
                              ('cheekbeam',-.48,5.25,-.32,.32,-.36,-.14),
                              ('cheekbeam',-.48,5.25,-.32,.32,.14,.36)]:
        m = bored(a,b,c,d,e,f,0)
        v = m.vertices
        v[abs(v[:,1])<.05,1] *= 3-v[abs(v[:,1])<.05,2]
        m.apply_transform(rotation_matrix(pi/2,[0,1,0]))
        yield role,m.apply_translation([x,h,-7.2])
    k = block(-.52,.52,-.04,.04,-.04,.04)
    k.vertices[:,1] *= 3-k.vertices[:,0]
    yield 'lock',k.apply_translation([x,h,-7.2])


def bay():
    for level in range(3):
        h = 6+7*level
        r = 16-2*level
        for x in (-2,2):
            yield from fork(x,h,h-(3.5 if level else .68),h+(3.5 if level<2 else .68))
        # Back ends land on the innermost colonnade's through ring.
        yield 'tieplate',sector(11.68,12.32,h-.82,h-.32)
        yield from wedged_bent(4,-12,0 if not level else h-7-.32,h-.82)
        if level<2:
            yield 'rim',sector(7.52,7.8,h+.32,h+.66)
            yield 'rim',sector(11.23,11.51,h+.32,h+.66)
            for i in range(48):
                yield 'board',sector(7.5,11.6,h+.66,h+.8,i/24-1,(i+1)/24-1)
            for i in range(30):
                u = (i-14.5)/15
                yield 'picket',sector(7.56,7.67,h+.8,h+1.86,u-.014,u+.014)
            yield 'rail',sector(7.52,7.71,h+1.86,h+2)
        if r>12:
            for j in range(level+1):
                yield from wedged_bent(4.6,-r,7*j,7*j+(4.6 if j==level else 7))
        else:
            for x in (-4,4):
                yield 'neck',block(x-.2,x+.2,h-.32,h+.32,-12.2,-11.8)
        for x in (-1,1):
            yield from mitesaki(x*(4.6 if level<2 else 4),h+(-1.4 if level<2 else .32),-r,-1)
        inner,outer = (r-1.6 if level<2 else 1),r+4.6
        seat,rise = (h+.9,3.6) if level<2 else (h+2.6,11)
        for p in (r,r+1.8):
            yield 'plate',sector(p-.22,p+.22,seat-(.5 if level<2 else .48),
                                 seat+rise*((outer-p)/(outer-inner))**2)
        yield from fan(inner,outer,seat,rise,16,38,'kawara')
        yield 'fascia',sector(outer-.12,outer,seat-.21,seat+.32)
    yield 'header',sector(6.8,7.5,20.68,21.18)
    yield 'hammer',sector(.94,11.78,21.18,21.78,-.5,.5)
    yield 'journal',sector(.85,1.1,20.62,21.18)
    for p in (1.3,4,7,10):
        top = 22.6+11*((16.6-p)/15.6)**2
        yield 'prop',sector(p-.14,p+.14,21.78,top-.36,-.3,.3)
        yield 'purlin',sector(p-.16,p+.16,top-.36,top)
    for r,x in [(12,4),(14,4.6),(16,4.6)]:
        for s in (-x,x):
            yield "shoe",block(s-.45,s+.45,-.16,0,-r-.45,-r+.45)
    for i in range(60):
        yield 'board',sector(.9,11.7,-.16,0,i/30-1,(i+1)/30-1)
    for j in range(24):
        y = -.16-.5*j
        for k in range(10):
            yield 'ishi',sector(.1,17.5+.32*j,y-.5,y,k/5-1,(k+1)/5-1)


def lantern_face():
    for h in (1.2,7.2,13.2,19.2):
        yield 'spoke',sector(.58,5.25,h,h+.36,-.31,.31)
        yield 'gilt',sector(5.25,5.84,h,h+.36)
    for j in range(3):
        y = 1.56+6*j
        for i in range(8):
            a = i/4-1
            yield 'amber' if (i+j)%2 else 'paper',sector(5.42,5.46,y,y+5.64,a,a+.25)
            yield 'mullion',sector(5.46,5.6,y,y+5.64,a,a+.034)
            for k in range(5):
                for sign in (-1,1):
                    m = sector(5.6,5.65,y+k*1.128+.52,y+k*1.128+.608,a,a+.25)
                    v = m.vertices
                    v[:,1] += sign*.52*((v[:,0]>v[:,0].mean())*2-1)
                    yield 'tracery',m


def rotor(angle):
    yield from turn([('axle',drum(.58,.8,21.18))],angle)
    for i in range(8):
        yield from turn(lantern_face(),angle+i*pi/4)


def members(angle=.19):
    yield from rotor(angle)
    yield 'pivot',drum(.9,-.16,.8)
    for i in range(8):
        yield from turn(bay(),i*pi/4)
    yield 'relic',drum(1,32,34)
    yield 'spire',drum(.19,34,42)
    for i in range(9):
        yield 'gilt',drum(1.5-i*.13,34.4+.68*i,34.6+.68*i)
