"""Negoro-inspired five-stupa mandala. Interpretive daitō, Y up, metres."""
from math import cos, sin, tau
import trimesh
from trimesh.transformations import rotation_matrix
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock
from .yumedono import drum
from .tahoto import tower
from .bonsho import rod


def spoke():
    """Through cantilever trapped on both column faces by opposed draw keys."""
    yield 'mast',cut_stock([-.6,-.32,.32,.6],[-13,-.5,.5,2],[-.6,.6],
                          lambda i,j,k: i!=1 or j!=1)
    arm = cut_stock([-.32,.32],[-.5,-.23,.23,.5],[-5,-.9,-.6,.6,.9,4],
                    lambda i,j,k: j!=1 or k not in (1,3))
    for s in (-1,1):
        face = arm.vertices[:,2]==s*.9
        arm.vertices[face,2] += .12*arm.vertices[face,0]
        key = block(-.95,.95,-.23,.23,.6,.9).apply_scale([1,1,s])
        face = abs(key.vertices[:,2])>.8
        key.vertices[face,2] += .12*key.vertices[face,0]
        yield 'sen',key
    yield 'cantilever',arm


def radial(parts,n):
    for j in range(n):
        turn = rotation_matrix(tau*j/n,[0,1,0])
        for role,m in parts():
            yield role,m.apply_transform(turn)


def shrine():
    for role,m in spoke():
        yield role,m.apply_translation([0,14,9])
    yield 'pad',block(-.9,.9,0,1,8.1,9.9)
    yield 'gold',block(-.68,.68,16,16.35,8.32,9.68)
    yield 'scarlet',block(-.48,.48,16.35,34,8.52,9.48)
    yield from mitesaki(0,34,9,1)
    yield 'brace',rod((0,29,9),(0,35.8,14),.32)

    yield 'cord',rod((0,13.5,5),(0,9,5),.05)
    yield 'gold',trimesh.creation.icosphere(2,.67).apply_scale([1,1.6,1]).apply_translation([0,8,5])


def screen():
    yield 'sill',block(-.43,.43,14.5,14.8,10.21,10.7)
    yield 'plaster',block(-.42,.42,14.8,24,10.3,10.6)
    yield 'scarlet',block(-.42,.42,24,25,10.3,10.6)
    for j in range(5):
        x = j*.168-.4
        yield 'renji',block(x,x+.09,25,33,10.36,10.54)
    for j in range(9):
        yield 'gold',block(-.42,.42,25+j,25.12+j,10.54,10.63)
    yield 'scarlet',block(-.42,.42,33,35.8,10.3,10.6)
    yield 'baluster',block(-.12,.12,20.5,22.6,13.3,13.54)
    for y in (20.9,21.5,22.6):
        yield 'scarlet',block(-.54,.54,y,y+.18,13.27,13.57)
    yield 'board',block(-.53,.53,20.2,20.5,10.6,13.8)
    yield 'strut',rod((0,17,10.5),(0,20.2,13.3),.14)


def porch():
    for j in range(-3,4):
        x = 4*j
        yield from mitesaki(x,13,16,1)
        yield 'pad',block(x-.6,x+.6,0,.6,15.4,16.6)
        yield 'brace',rod((x,9,16),(x,14.8,18),.23)
        if not x:
            continue
        yield 'sill',block(x-1.8,x+1.8,0,.6,15.81,16.19)
        yield 'scarlet',block(x-1.8,x+1.8,.6,4,15.84,16.16)
        for k in range(18):
            a = x-1.8+.2*k
            yield 'renji',block(a,a+.09,4,11,15.9,16.1)
        for k in range(8):
            yield 'gold',block(x-1.8,x+1.8,4+k,4.09+k,16.1,16.2)
    yield 'keta',block(-16,16,14.8,15.2,17.6,18)
    for j in range(15):
        yield 'approach',block(-4,4,-3,-2.8+.2*j,17+.4*(14-j),17.4+.4*(14-j))


def great_tower():
    yield 'court',block(-17,17,-3,0,-17,17)
    for j in range(-3,4):
        yield from wedged_bent(16,j*4,.6,13)
        for role,m in wedged_bent(16,j*4,.6,13):
            yield role,m.apply_transform(rotation_matrix(tau/4,[0,1,0]))
    yield from radial(porch,4)
    yield from radial(shrine,16)
    for i in range(16):
        a = i*tau/16
        def seat(r):
            x,z = r*sin(a),r*cos(a)
            t = (17-max(abs(x),abs(z)))/16.8
            return (x,34.55+11*(.48*t+.52*t*t),z)
        for j in range(1,14):
            yield 'spar',rod(seat(j),seat(j+1),.29)
        x,h,z = seat(14)
        yield 'prop',rod((x,35.8,z),(x,h,z),.21)
    yield from radial(screen,80)
    yield from sori(20,20,8,6,14,19)
    yield from sori(17,17,16.8,11,35,32)
    yield 'shinbashira',drum(1.25,0,47)
    yield 'spire',drum(.35,47,64)
    for j in range(9):
        y = 48+j*1.54
        yield 'gold',drum(3-.19*j,y,y+.36)
    yield 'gold',trimesh.creation.icosphere(2,1.25).apply_translation([0,65,0])


def members():
    yield 'terrace',block(-48,48,-4,-3,-48,48)
    yield from great_tower()
    for x in (-34,34):
        for z in (-34,34):
            yield 'court',block(x-13,x+13,-3.1,-3,z-13,z+13)
            for role,m in tower():
                yield role,m.apply_translation([x,-3,z])
