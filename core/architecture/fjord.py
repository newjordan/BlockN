"""Fjord stave sanctuary: wind-locked scissors over a pile-borne winter way."""
from itertools import product
import numpy as np
import trimesh
from . import stave, klokke
from .kigumi import block, solid, _U, _V, _W


def blade(side=1):
    """Boundary of one notched oak blank in diagonal coordinates.

    Remove the front half at the crossing, then broach a square taper
    through the remaining web. Coordinates along the grain are measured
    from the intersection, with a longer tail down to the wall plate.
    """
    cells = {(i,j,k) for i,j,k in product(range(5),range(3),range(2))
             if i in (0,4) or (k==1 and (i,j)!=(2,1))}
    vertices, faces, ids = [], [], {}

    def index(p):
        if p not in ids:
            i,j,k = p
            z = side*(k-1)*.24
            r = .092-.06*z
            u = (-4,-.22,-r,r,.22,2)[i]
            v = (-.22,-r,r,.22)[j]
            if i == 0:
                u -= v  # horizontal seat at y=4
            ids[p] = len(vertices)
            vertices.append((side*(u-v),8+u+v,z))
        return ids[p]

    for cell in sorted(cells):
        for axis in range(3):
            for sign in (-1,1):
                neighbour = list(cell)
                neighbour[axis] += sign
                if tuple(neighbour) in cells:
                    continue
                quad = []
                for a,b in ((0,0),(1,0),(1,1),(0,1)):
                    p = list(cell)
                    p[axis] += int(sign>0)
                    p[(axis+1)%3] += a
                    p[(axis+2)%3] += b
                    quad.append(index(tuple(p)))
                a,b,c,d = quad[::sign]
                faces.extend(((a,b,c),(a,c,d)))
    return trimesh.Trimesh(vertices,faces,process=False)


def crossing():
    yield 'rising', blade()
    yield 'falling', blade(-1)
    z = -.42+.84*_W
    r = .092-.06*z
    yield 'drift', solid(np.column_stack((2*r*(_U-_V),8+2*r*(_U+_V-1),z)))


def gallery():
    for i in range(176):
        z = -62+i*.25
        yield 'board', block(-4.4,4.4,0,.4,z,z+.25)
    for z in range(-61,-18,3):
        for role,m in crossing():
            yield role,m.apply_translation([0,0,z])
        yield 'transom', block(-4.6,4.6,-.5,0,z-.38,z+.38)
        for s in (-1,1):
            x = 4*s
            yield 'pile', stave._round_stock((x,-13,z),(x,-.5,z),.36)
            yield 'stanchion', stave._round_stock((x,.4,z),(x,3.6,z),.28)
            yield 'raker', stave._round_stock((x,-7,z+.16*s),(-x,-.5,z+.16*s),.16)
            for d in (-1,1):
                yield 'stud', block(x-.22,x+.22,4,7.6,z+d*.4-.16,z+d*.4+.16)
                if -61<=z+1.3*d<=-19:
                    yield 'knee', stave._round_stock((x,2.3,z),(x,3.6,z+1.3*d),.16)
    for s in (-1,1):
        x = 4*s
        for y in (3.6,7.6):
            yield 'plate', block(x-.31,x+.31,y,y+.4,-62,-18)
        for i in range(176):
            z = -62+i*.25
            yield 'wainscot', block(x-.08,x+.08,.4,1.65,z,z+.25)
            yield 'screen', block(x-.08,x+.08,4,7.6,z,z+(.25 if i%12<8 else .08))
        for i in range(45):
            z = -62+i
            u = 4.8*_U
            yield 'spar', solid(np.column_stack((u,12-u+.32*_V,z-.1+.2*_W))).apply_scale([s,1,1])
        for j in range(20):
            u = .24*(j+_U)
            for i in range(110):
                yield ('pine','tar','pitch')[(i+j*j)%3], solid(np.column_stack((
                    u,12.32-u+(.1+.08*_U)*_V,-62+.4*(i+_W)))).apply_scale([s,1,1])
    yield 'crest', block(-.2,.2,12.42,12.86,-62.3,-18)
    for i in range(87):
        yield 'comb', block(-.1,.1,12.86,13.3,-61.8+i*.5,-61.62+i*.5)
    for role,m in stave.stave_roofs():
        if role in ('dragon','jaw','horn','eye') and m.centroid[2]<0:
            yield role,m.apply_translation([0,-10,-43])


def members():
    yield from stave.members()
    yield from gallery()
    yield 'fjord', block(-29,29,-14,-12,-70,24)
    for i in range(8):
        yield 'rock', block(-17+i*.35,17-i*.35,-12+1.5*i,-10.5+1.5*i,-18,20)
    for s in (-1,1):
        for i in range(8):
            yield 'rock', block(-7+i*.26,7-i*.26,-12+1.5*i,-10.5+1.5*i,
                                -65+i*.25,-51-i*.25).apply_translation([s*12,0,0])
        for role,m in klokke.tower():
            yield role,m.apply_translation([s*12,0,-58])
