"""Asano river gold fair, Kanazawa. Imagined seven-ray leaf workshops, Y up."""
from math import cos, sin, tau
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .gojunoto import members as reliquary
from .kigumi import block, sori, tokyo, wedged_bent
from .woolhall import cut_stock


def saddle():
    """Split pillow on two integral horns; opposed tusks across the cap."""
    x = [-.83,-.66,-.38,-.18,.18,.38,.66,.83]
    z = [-.24,-.15,-.09,.09,.15,.24]
    def post(i,j,k):
        if not j:
            return True
        if j==1:
            return i!=3
        return i in (1,5) and 1<=k<=3 and not (j==3 and k==2)
    yield 'foot',cut_stock(x,[-3,-.18,0,.44,.58,.76],z,post)
    yield 'capwood',cut_stock(x,[0,.18,.44],z,lambda i,j,k: (i not in (1,5) or k in (0,4)) and (j or i!=3))
    for s in (-1,1):
        yield 'tusk',block(.52*s-.38,.52*s+.38,.44,.58,-.09,.09)
    yield 'pin',trimesh.creation.cylinder(.18,.62,sections=32)


def stroke(phase):
    # Solve for contact with the exported polygon, not its circumcircle.
    cam = trimesh.creation.cylinder(.55,.38,sections=32)
    cam.apply_translation((.2,0,0)).apply_transform(rotation_matrix(phase,[0,0,1]))
    cam.apply_translation((-3,-1,0))
    x,y,_ = cam.vertices.T
    lo,hi = -.02,.18
    for _ in range(36):
        a = (lo+hi)/2
        if max(y*cos(a)-x*sin(a)) > -.25:
            hi = a
        else:
            lo = a
    yield 'cam',cam
    turn = rotation_matrix(a,[0,0,1])
    yield 'lever',block(-3.9,3.5,-.25,.25,-.25,.25).apply_transform(turn)
    yield 'mallet',block(2.5,3.5,-1.6,-.25,-.41,.41).apply_transform(turn)


def mill(phase):
    for s in (-1,1):
        for role,m in saddle():
            yield role,m.apply_translation((0,3,.56*s))
    for role,m in stroke(phase):
        yield role,m.apply_translation((0,3,0))
    yield 'anvil',block(2.2,3.8,0,1.36,-.75,.75)
    yield 'leaf',block(2.4,3.6,1.36,1.4,-.51,.51)


def gallery(phase):
    yield 'ishi',block(-8,8,-.65,-.2,-21,21)
    for j in range(168):
        z = j/4-21
        yield 'board',block(-8,8,-.2,0,z,z+.248)
    for j in range(10):
        for role,m in mill(phase+j*tau/10):
            yield role,m.apply_translation((0,0,4*j-18))
    for j in range(11):
        z = 4*j-20
        yield "shaft",rod((-3,2,z-1.81),(-3,2,z+1.81),.15)
    for z in range(-20,21,4):
        yield 'stand',block(-3.32,-2.68,0,1.85,z-.25,z+.25)
        yield from wedged_bent(6,z,0,10)
        t = min(1,(23-abs(z))/8.75)
        apex = 10+6*(.48*t+.52*t*t)
        yield 'king',block(-.24,.24,9.61,apex,z-.21,z+.21)
        for s in (-1,1):
            yield from tokyo(6*s,10,z,s)
            yield 'brace',rod((6*s,6,z),(3*s,9.5,z),.23)
            yield 'spar',rod((6*s,10.7,z),(0,apex-.1,z),.19)
            if z<20:
                for y in (1.2,6,8.5):
                    yield 'red',block(6*s-.15,6*s+.15,y,y+.22,z,z+4)
                for j in range(16):
                    t = z+j/4
                    yield 'renji',block(6*s-.06,6*s+.06,6,8.5,t,t+.09)
                    yield 'leaf' if j%4 else 'red',block(6*s-.05,6*s+.05,0,1.2,t,t+.19)
                yield 'cord',rod((6*s,6,z+2),(6*s,5,z+2),.04)
                lamp = trimesh.creation.icosphere(1,.58).apply_scale([1,1.5,1])
                yield 'red',lamp.apply_translation((6*s,4.4,z+2))
    for s in (-1,1):
        yield 'keta',block(6*s-.24,6*s+.24,10.64,11,-21,21)
    yield from sori(9,23,8.75,6,10,18)
    yield 'ridge',block(-.32,.32,16,16.62,-14.5,14.5)
    for s in (-1,1):
        yield 'leaf',rod((0,16.3,14*s),(0,18,16*s),.35)


def members(phase=0):
    yield 'approach',rod((0,-1,0),(0,-.65,0),75)
    for role,m in reliquary():
        yield role,m.apply_translation((0,-.65,0))
    for j in range(7):
        turn = rotation_matrix(j*tau/7,[0,1,0])
        for role,m in gallery(phase+j*tau/7):
            yield role,m.apply_translation((0,0,-46)).apply_transform(turn)
