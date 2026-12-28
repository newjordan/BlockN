"""Maramureș-inspired hill court of five bell towers, metres, Y up."""
from math import pi, tan
import trimesh
from trimesh.transformations import rotation_matrix
from .garan import place, slope
from .kigumi import block
from .nishijin import line
from .surdesti import shake
from .woolhall import cut_stock


def hanger():
    """Outboard draw key bears against post and pitched end of tusk eye."""
    post = cut_stock([-.35,-.16,.16,.35],[-5,-.22,.22,.7],[5.65,6.35],
                     lambda i,j,k: i!=1 or j!=1)
    yield 'post',post
    arm = cut_stock([-.28,-.16,-.09,.09,.16,.28],[-.34,-.22,.22,.34],
                    [.9,5.65,6.35,6.55,6.88],
                    lambda i,j,k: k==0 or (j==1 and 1<=i<=3 and not(i==2 and k==2)))
    key = block(-.09,.09,-.51,.51,6.35,6.55)
    for role,m in [('yoke',arm),('key',key)]:
        v = m.vertices
        mask = abs(v[:,2]-6.55)<1e-7
        v[mask,2] += .14*v[mask,1]
        yield role,m


def sector():
    yield from hanger()
    yield 'rod',line([0,-.34,3.9],[0,-.88,3.9],.1)
    profile = [(.82,0),(.68,.22),(.47,1.24),(.32,1.4),(0,1.4),
               (0,1.28),(.32,1.22),(.58,.19),(.7,0),(.82,0)]
    bell = trimesh.creation.revolve(profile,sections=24)
    yield 'bronze',bell.apply_transform(rotation_matrix(-pi/2,[1,0,0])).apply_translation([0,-2.28,3.9])
    yield 'clapper',line([0,-2.5,3.9],[0,-1,3.9],.09)
    # Tangent rails, lattice and wind braces on the chord between posts.
    for h in (-4.9,-3.65,.53):
        yield 'rail',block(-2.3,2.3,h,h+.17,5.43,5.65).apply_transform(TURN)
    for i in range(-9,10):
        yield 'spindle',block(i*.23-.05,i*.23+.05,-4.73,-3.65,5.48,5.6).apply_transform(TURN)
    for s in (-1,1):
        yield 'brace',line([s*2.15,-3.5,5.54],[0,.53,5.54],.125).apply_transform(TURN)


TURN = rotation_matrix(pi/8,[0,1,0])


def hood(bottom,top,r,R,rows,cols):
    """Eight trapezoidal fields with radial shake seams."""
    def panel(a,b,c,d,t):
        m = block(a,b,c,d,0,t)
        x,y,z = m.vertices.T
        radius = r+(R-r)*y
        x *= radius*tan(pi/8)
        z += radius
        y[:] = bottom+(top-bottom)*y
        return m
    for j in range(rows):
        for i in range(cols):
            yield shake(i,j),panel(2*i/cols-1,2*(i+1)/cols-1,j/rows,(j+1)/rows,.07+.018*(j%2))
    for i in range(-3,4):
        yield 'spar',panel(i*.28-.024,i*.28+.024,0,1,.14).apply_translation([0,0,-.14])


def tower(levels):
    high = 5.7*levels
    yield 'drum',line([0,0,0],[0,high,0],.9)
    yield "king",line([0,high,0],[0,high+21,0],.14)
    yield 'gold',line([0,high+21,0],[0,high+25,0],.13)
    yield 'gold',block(-1,1,high+23,high+23.22,-.12,.12)
    for i in range(8):
        turn = rotation_matrix(i*pi/4,[0,1,0])
        for n in range(levels):
            for role,m in sector():
                yield role,m.apply_translation([0,5+n*5.7,0]).apply_transform(turn)
        yield "capbeam",block(-.21,.21,high,high+.33,0,6.98).apply_transform(turn)
        yield "king",line([0,high+.33,5],[0,high+2,5],.14).apply_transform(turn)
        for args in [(high-.7,high+2,8,5,8,16),(high+2,high+21,5,.16,32,10)]:
            for role,m in hood(*args):
                yield role,m.apply_transform(turn)


def walk():
    for x in range(-16,17,4):
        for z in (-2,2):
            yield 'pillar',block(x-.17,x+.17,0,4,z-.17,z+.17)
        yield 'tie',block(x-.17,x+.17,4,4.3,-2.5,2.5)
        yield 'king',block(x-.13,x+.13,4.3,7.3,-.13,.13)
    yield 'ridge',block(-19,19,7.3,7.5,-.14,.14)
    for s in (-1,1):
        yield 'plate',block(-19,19,4.3,4.6,s*2-.12,s*2+.12)
        for j in range(12):
            z = s*(j+.5)*.25
            for i in range(76):
                a = i*.5-19
                yield slope(shake(i,j),a,a+.5,z-.125,z+.125,lambda x,z:7.5-s*z*1.45,.09)


def members():
    for n in range(6):
        r = 44-2*n
        yield 'hill',block(-r,r,n-6,n-5,-r,r)
    yield from tower(4)
    for i in range(4):
        yield from place(walk(),(0,-24,0,24)[i],(24,0,-24,0)[i],i)
        yield from place(tower(2),(-24,-24,24,24)[i],(-24,24,24,-24)[i],scale=.72)
