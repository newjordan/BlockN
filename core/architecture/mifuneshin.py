"""Festival catamaran study, metres Y up. Folding bow apron faces -Z."""
from math import pi
import trimesh
from . import kondo, ukihashi, uto
from .kigumi import block


def hull():
    # Nine strakes per side; pinch and sweep both stems beyond the last bent.
    stations = list(range(-32,33,2))
    for a,b in zip(stations,stations[1:]):
        def shaped(m):
            x,y,z = m.vertices.T
            t = (abs(z)-22.26).clip(min=0)/9.74
            x *= (1-.89*t*t)*(1+.14*(y+3.6))
            y += 2.65*t*t
            return m
        yield 'keel',shaped(block(-4,4,-6.6,-6.3,a,b))
        for s in (-1,1):
            for i in range(9):
                y = -6.3+.3*i
                yield 'strake',shaped(block(*sorted((s*3.72,s*4)),y,y+.3,a,b))
        if abs(a+b)==62:
            yield 'stem',shaped(block(-3.72,3.72,-6.3,-3.6,a,b))
    for z in range(-22,23,2):
        rib = block(-3.72,3.72,-6.3,-3.6,z-.26,z+.26)
        rib.vertices[:,0] *= 1+.14*(rib.vertices[:,1]+3.6)
        yield 'ribwall',rib


def truss():
    # Three coaxial mortises: the hanging post is sandwiched between ties.
    def pierced(w,lo,hi,a,b):
        m = uto.bored(-w/2,w/2,lo+3.3,hi+3.3,a,b,0)
        m.vertices[[4,5,6,7,12,13,14,15],:2] *= 2.5
        return m.apply_translation([0,-3.3,0])
    yield 'pendant',pierced(.66,-3.6,-1,-.16,.16)
    yield 'drawkey',block(-.1,.1,-3.4,-3.2,-.65,.65)
    yield 'chord',block(-18,18,-1,-.6,-.36,.36)
    for s in (-1,1):
        yield 'cheek',pierced(32,-3.6,-3,*sorted((s*.16,s*.36)))
        yield 'heel',block(*sorted((11*s,12*s)),-3.6,-1,-.16,.16)
        brace = block(*sorted((.33*s,11*s)),-1.44,-1,-.16,.16)
        brace.vertices[:,1] -= (abs(brace.vertices[:,0])-.33)*2.16/10.67
        yield 'raker',brace


def apron(angle):
    """Lift out the threshold before swinging up, angle in radians."""
    if not 0 <= angle <= pi/2:
        raise ValueError('bow stop')
    rot = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for x in range(-6,7,2):
        for role,m in ukihashi.hinge(angle,-1):
            yield role,m.apply_translation([x,0,0])
        yield 'spar',block(x-.2,x+.2,-.27,.27,-8,-.78).apply_transform(rot)
        yield 'socket',block(x-.46,x+.46,-.2,.27,.78,2.36)
    for j in range(19):
        z = -8+.38*j
        yield 'apronboard',block(-7,7,.27,.4,z,z+.38).apply_transform(rot)
    if angle==0:
        yield 'bridgeplate',block(-7,7,.27,.4,-.78,.78)


def members(angle=0):
    for role,m in apron(angle):
        yield role,m.apply_translation([0,-.4,-24])
    for s in (-1,1):
        for role,m in hull():
            yield role,m.apply_translation([12*s,0,0])
        x = s*17.6
        for z in range(-22,23,2):
            yield 'standard',block(x-.1,x+.1,0,2.4,z-.1,z+.1)
            for j in range(5):
                y = 2.4+.17*j
                w = .38-.055*(j-2)**2
                yield 'light',block(x-w,x+w,y,y+.17,z-w,z+w)
            yield 'crown',block(x-.29,x+.29,3.25,3.35,z-.29,z+.29)
        for y in (.45,1.1):
            yield 'rail',block(x+s*.17-.07,x+s*.17+.07,y,y+.14,-22,22)
    for z in range(-22,23,2):
        for role,m in truss():
            yield role,m.apply_translation([0,0,z])
    for x in range(-17,18):
        start = -21.64 if abs(x)<=6 and x%2==0 else -23.22
        yield 'runner',block(x-.14,x+.14,-.6,-.13,start,23.22)
    for j in range(129):
        z = -23.22+.36*j
        yield 'deck',block(-18,18,-.13,0,z,z+.36)
    yield from kondo.members()
