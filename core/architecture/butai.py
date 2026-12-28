"""Cliff temple, metres Y up. Level stage meets the hall at z=1.2."""
import trimesh

from . import kondo
from .kigumi import block

AXES = range(-15, 16, 3)
ROWS = tuple(-2.5*i for i in range(7))
HEAD = -1.1


def pierced(x, z, foot, head, slots):
    """One continuous 600 mm post. Stitch four cheek grids around open tunnels.

    Faces numbered clockwise looking down, starting on the negative Z side.
    Keep the same edge subdivisions even on the two blind faces.
    """
    vertices, faces = [], []
    rings = []
    openings = {}
    levels = [foot]
    for y, axis in slots:
        openings[len(levels)] = axis
        levels.extend((y, y+.4))
    levels.append(head)
    for y in levels:
        ring = []
        for side in range(4):
            for u in (-.3, -.1, .1):
                a, b = u, -.3
                for _ in range(side):
                    a, b = -b, a
                ring.append(len(vertices))
                vertices.append((x+a, y, z+b))
        rings.append(ring)

    def quad(a,b,c,d):
        faces.extend(((a,b,c),(a,c,d)))

    for i, (low, high) in enumerate(zip(rings, rings[1:])):
        for j in range(12):
            k = (j+1)%12
            if j%3 == 1 and openings.get(i) == (j//3)%2:
                continue
            quad(low[j],high[j],high[k],low[k])
        if i in openings:
            j = 1+3*openings[i]
            a,b,c,d = j,j+1,j+6,j+7
            quad(low[a],low[d],low[c],low[b])
            quad(high[a],high[b],high[c],high[d])
            quad(low[a],high[a],high[d],low[d])
            quad(low[b],low[c],high[c],high[b])
    for ring, y in ((rings[0],foot),(rings[-1],head)):
        center = len(vertices)
        vertices.append((x,y,z))
        for j in range(12):
            a,b = ring[j], ring[(j+1)%12]
            faces.append((center,a,b) if y == foot else (center,b,a))
    return trimesh.Trimesh(vertices, faces, process=False)


def keys(x,y,z,axis):
    for upper in (True,False):
        m = block(-.36,.36,.3,.4,-.1,.1)
        v = m.vertices
        mask = v[:,1] == (.3 if upper else .4)
        v[mask,1] = .35+.09*v[mask,0]
        if axis == 0:
            v[:] = v[:,[2,1,0]]*[-1,1,1]
        yield 'kusabi', m.apply_translation([x,y,z])


def scaffold():
    yield 'shelf', block(-21,21,-21,-1.2,1.2,31)
    for i,z in enumerate(ROWS):
        grade = -3-2.5*i
        yield 'bench', block(-21,21,-21,grade,z-1.25,z+(1.25 if i else 1.2))
        slots = []
        for level in range(i+1):
            y = -2.55-2.5*level
            slots.extend(((y,1),(y+.52,0)))
            yield 'cross', block(-15.65,15.65,y,y+.3,z-.1,z+.1)
        for x in AXES:
            yield 'soseki', block(x-.55,x+.55,grade,grade+.32,z-.55,z+.55)
            yield 'mast', pierced(x,z,grade+.32,HEAD,sorted(slots))
            for y,axis in slots:
                yield from keys(x,y,z,axis)
            # Each down-slope tie starts at the first bent deep enough for it.
            y = -2.03-2.5*i
            yield 'long', block(x-.1,x+.1,y,y+.3,-15.65,z+.65)
            yield 'daito', block(x-.42,x+.42,HEAD,-.92,z-.42,z+.42)
        yield 'girder', block(-16.8,16.8,-.92,-.48,z-.22,z+.22)
    for i in range(56):
        x = -16.5+.6*i
        yield 'outrigger', block(x-.11,x+.11,-.48,-.12,-16.8,1.2)
    for i in range(60):
        z = -16.8+.3*i
        yield 'deck', block(-16.8,16.8,-.12,0,z,z+.3)


def parapet():
    for turn,start,end,offset in ((0,-16.5,16.5,-16.5),(1,-16.5,1.2,-16.5),
                                   (1,-16.5,1.2,16.5)):
        def stock(role,a,b,y,h,r):
            if turn:
                return role, block(offset-r,offset+r,y,h,a,b)
            return role, block(a,b,y,h,offset-r,offset+r)
        count = round((end-start)/1.5)
        pitch = (end-start)/count
        for i in range(count+1):
            u = start+i*pitch
            if i or not turn:
                yield stock('newel',u-.09,u+.09,0,1.22,.09)
                yield stock('bronze',u-.11,u+.11,1.22,1.3,.11)
            if i == count:
                continue
            for y in (.13,.8,1.02):
                yield stock('rail',u+.09,u+pitch-.09,y,y+.1,.06)
            for j in range(1,9):
                a = u+j*pitch/9
                yield stock('baluster',a-.03,a+.03,.23,.8,.03)


def members():
    yield from scaffold()
    yield from parapet()
    for role, mesh in kondo.members():
        if role != 'approach':
            yield role, mesh.apply_translation([0,-1.2,14])
