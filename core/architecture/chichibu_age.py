"""Chichibu rising yatai palace. Imagined scissor lifts; external haulage. Y up, m."""
from math import acos, sqrt, pi
import trimesh
from .kigumi import block, mitesaki
from .kyozo import turn, seated_roof
from .woolhall import cut_stock
from .chichibu import roundwood


STOPS = (3, 4, 5, 5.7)


def pin(x,y,length):
    return trimesh.creation.cylinder(.16,length,sections=48).apply_translation([x,y,0])


def carriage(a,locked=True):
    """Two sliding cheeks per axle, cross-keyed to paired stationary stringers."""
    if not 3<=a<=5.7 or locked and a not in STOPS:
        raise ValueError('withdraw keys between stations')
    xs = [-6.4]+[x+d for x in sorted((*STOPS,*[-v for v in STOPS])) for d in (-.1,.1)]+[6.4]
    yield 'bed',block(-6.8,6.8,-1.3,-1,-.9,.9)
    for s in (-1,1):
        z = sorted((s*.62,s*.86))
        yield 'guide',cut_stock(xs,[-1,-.85,-.65,-.4],z,lambda i,j,k:not (i%2 and j==1))
    for x in (-a,a):
        for s in (-1,1):
            z = sorted((s*.36,s*.62))
            # Square eyes tangent to a round journal; lower mortise receives the key.
            shoe = cut_stock([-.42,-.16,-.1,.1,.16,.42],[-1,-.85,-.65,-.16,.16,.36],z,
                             lambda i,j,k:not (j==1 and i==2 or j==3 and 1<=i<=3))
            yield 'shoe',shoe.apply_translation([x,0,0])
        yield 'journal',pin(x,0,1.52)
        if locked:
            yield 'key',block(x-.1,x+.1,-.85,-.65,-1.1,1.1)


def rise(a):
    return 2*sqrt(36-a*a)


def lift(a,locked=True):
    yield from carriage(a,locked)
    h = rise(a)
    for role,m in carriage(a,locked):
        m.vertices[:,1:] *= -1
        yield role,m.apply_translation([0,h,0])
    yield 'pivot',pin(0,h/2,1)
    for s in (-1,1):
        xs = [-6.34]+[x+d for x in (-6,0,6) for d in (-.16,.16)]+[6.34]
        arm = cut_stock(xs,[-.32,-.16,.16,.32],sorted((0,s*.36)),lambda i,j,k:not (j==1 and i%2))
        arm.apply_transform(trimesh.transformations.rotation_matrix(s*acos(a/6),[0,0,1]))
        yield 'scissor',arm.apply_translation([0,h/2,0])


def facade(cloth):
    for x in (-5.4,-2.7,0,2.7,5.4):
        yield 'red',block(x-.19,x+.19,0,5,-6.2,-5.8)
        yield from mitesaki(x,5,-6,-1)
    for z in (-6,-7.8):
        yield 'plate',block(z,-z,6.8,7.12,z-.18,z+.18)
    yield 'lintel',block(-6,6,4.6,5,-6.42,-6.2)
    for j in range(-15,16):
        x = .38*j
        y = 3.8-.36*(j%3)
        yield cloth,block(x-.18,x+.18,y,4.94,-6.5,-6.42)
        yield 'gold',block(x-.18,x+.18,y,y+.1,-6.53,-6.5)
        yield 'stalk',block(x-.03,x+.03,0,1.3,-6.66,-6.57)
        for k in range(2):
            b = 1.3+.58*k
            yield 'amber' if (j+k)%3 else 'flame',roundwood(.175,.5,x,b,-6.62)
            yield 'ink',block(x-.1,x+.1,b+.5,b+.58,-6.72,-6.52)
    yield 'rail',block(-6.6,6.6,1,1.15,-6.78,-6.66)


def stage(cloth):
    for i in range(23):
        x = i*.6-6.6
        yield 'joist',block(x-.16,x+.16,-.52,-.16,-7,7)
    for j in range(50):
        z = j*.28-7
        yield 'board',block(-7,7,-.16,0,z,z+.28)
    for i in range(4):
        yield from turn(facade(cloth),i*pi/2)
    yield from seated_roof(9,8,5,7.15,20,(6,7.8),7.12)
    yield 'spire',roundwood(.32,3,0,12.31,0)
    for i in range(8):
        yield 'gold',roundwood(.9-.08*i,.16,0,12.31+.34*i,0)


def float_hall(index):
    a = STOPS[index]
    for z in (-4.8,0,4.8):
        for role,m in lift(a):
            yield role,m.apply_translation([0,3,z])
    for x in (-5,5):
        yield 'sole',block(x-.32,x+.32,1.45,1.7,-6,6)
    for z in (-4.8,0,4.8):
        yield 'axle',block(-5.4,5.4,.95,1.45,z-.25,z+.25)
        for s in (-1,1):
            wheel = trimesh.creation.annulus(.22,1.2,.56,sections=48)
            stub = trimesh.creation.cylinder(.22,.8,sections=48)
            rot = trimesh.transformations.rotation_matrix(pi/2,[0,1,0])
            for role,m in [('wheel',wheel),('stub',stub)]:
                yield role,m.apply_transform(rot).apply_translation([s*5.8,1.2,z])
    for role,m in stage(('plum','jade','blue','red')[index]):
        yield role,m.apply_translation([0,4.82+rise(a),0])


def members():
    yield 'street',block(-73,73,-.3,0,-40,14)
    for i in range(-3,4):
        for role,m in float_hall(abs(i)):
            yield role,m.apply_translation([21*i,0,-9*abs(i)])
