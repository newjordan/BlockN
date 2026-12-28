"""Cai Rang inspired river exchange. Woven sampans and indexing sunshades, Y up."""
from math import cos, sin, pi
import numpy as np
import trimesh
from .garan import place
from .hakama_shoro import rod
from .kanda import bored
from .kigumi import block, solid, _U, _V, _W


PITCH = pi/6
REACH = .8


def eye(x,y,z,left,right,half,depth):
    return bored(left/.45,right/.45,half/.45,0,depth).apply_scale(
        [.45,.45,1]).apply_translation([x,y,z])


def quadrant(angle, locked=True):
    """Paired cheek frames. Pull the outer peg before rotating the two-eye arm."""
    if locked and angle not in (-PITCH,0,PITCH):
        raise ValueError('between detents')
    for z in (-.22,.22):
        yield 'heel',eye(0,0,z,-.21,.4,.6,.16)
        for i in (-1,0,1):
            x = REACH*cos(i*PITCH)
            yield 'rack',eye(x,.4*i,z,.4-x,1.04-x,.2,.16)
    rotation = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    yield 'root',eye(0,0,0,-.18,.4,.14,.24).apply_transform(rotation)
    yield 'spar',eye(.8,0,0,-.4,2.95,.14,.24).apply_transform(rotation)
    yield 'axle',rod([0,0,-.36],[0,0,.36],.071)
    if locked:
        x,y = REACH*cos(angle),REACH*sin(angle)
        yield 'detent',rod([x,y,-.39],[x,y,.39],.071)


def shell(t,z):
    u = (z/8)**2
    return 2.65*t*(1-.94*u), -.72+1.85*t*t+1.32*u


def strip(vertices):
    # Match the diagonals on both skins so even twisted bow strips retain gauge.
    m = solid(vertices)
    m.faces[[7,9]] = [[2,3,6],[6,3,7]]
    return m


def weave():
    # The fore-and-aft strips alternate lift at each actual transverse hoop.
    for i in range(28):
        for j in range(32):
            t = (i+.025+.95*_U)/14-1
            z = (j+_W)*.5-8
            x,y = shell(t,z)
            lift = (-1)**(i+j)*.064*(1-2*_W)
            yield 'warp' if i%2 else 'cane',strip(np.c_[x,y+lift+.032*_V,z])
            t = (i+_U)/14-1
            z = j*.5-8+.076*_W
            x,y = shell(t,z)
            yield 'weft',strip(np.c_[x,y+.032*_V,z])
    for s in (-1,1):
        for j in range(-16,16):
            z = .5*(j+_W)
            x,y = shell(s,z)
            yield 'wale',solid(np.c_[x+.16*(_U-.5),y-.06+.18*_V,z])
        yield 'stem',block(-.24,.24,.55,2.73,8*s-.1,8*s+.1)


def boat(angle,dye):
    yield from weave()
    for j in range(-24,24):
        z = (j+.98*_W)*.25
        w = 1.98*(1-.94*(z/8)**2)
        yield 'board',solid(np.c_[w*(2*_U-1),.89+.11*_V,z])
    for z in (-3,0,3):
        yield 'thwart',block(-2.23,2.23,.7,.89,z-.16,z+.16)
        yield 'mast',block(-1.84,-1.46,1,3.4,z-.31,z+.31)
        for role,m in quadrant(angle):
            yield role,m.apply_translation([-1.65,4,z])
    for i in range(21):
        r = 1.26+.12*(i+_U)
        h = .14+.04*_V
        yield dye if i%6<4 else 'linen',solid(np.c_[
            -1.65+r*cos(angle)-h*sin(angle),4+r*sin(angle)+h*cos(angle),7*_W-3.5])
    # Fruit trays and the tall sample pole identifying a vendor's crop.
    for j in range(-4,5):
        yield 'tray',block(-.84,.84,1,1.16,j-.44,j+.44)
        for k in range(-2,3):
            for side in (-.19,.19):
                yield 'lime' if j%2 else 'pomelo',trimesh.creation.icosphere(
                    subdivisions=1,radius=.166).apply_translation([k*.33,1.32,j+side])
    yield 'pole',rod([0,.84,-5.4],[0,7.9,-5.4],.075)
    for i in range(6):
        yield 'pomelo',trimesh.creation.icosphere(subdivisions=1,radius=.21).apply_translation(
            [(-1)**i*.22,7.5-.3*i,-5.4])


def members():
    yield 'river',block(-18,18,-1,0,-28,28)
    for i in (-1,0,1):
        for j in (-1,0,1):
            yield from place(boat(((i+j+1)%3-1)*PITCH,('jade','ochre','red')[(i-j)%3]),
                             8*i,17*j+2*i,2 if i else 0)
