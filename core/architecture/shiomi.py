"""Shiomi: twin fixed sea keeps and a tide-following gate court. Metres, Y up."""
from math import asin, cos, pi, sin
from trimesh.creation import cylinder
from trimesh.transformations import rotation_matrix
from . import garan, sanmon, tenshukaku
from .kigumi import block
from .uto import bored


def mooring(tide):
    # Key through the pile arrests upward travel of the square sliding eye.
    pile = bored(-.12,.12,-3.5,.26,-.36,.36,0)
    yield 'guide',pile.apply_scale([3,3,1]).apply_translation([0,5,0])
    yield 'drift',block(-.12,.12,4.88,5.12,-1.14,1.14)
    eye = bored(-.08,.08,-.08,.08,-.3,.3,0)
    eye.apply_scale([10,10,1]).apply_transform(rotation_matrix(pi/2,[1,0,0]))
    yield 'eye',eye.apply_translation([0,tide+1.4,0])
    for x in (-.96,.96):
        yield 'fork',block(x-.16,x+.16,tide+1.1,tide+1.7,-.8,2)
    yield 'throat',block(-.8,.8,tide+1.1,tide+1.7,.8,2)


def pontoon():
    # Eight individually bulkheaded compartments under each transverse bent.
    for y in (-1.6,.68):
        yield 'skin',block(-1.8,1.8,y,y+.12,-16,8)
    for x in (-1.8,1.68):
        yield 'strake',block(x,x+.12,-1.48,.68,-16,8)
    for j in range(9):
        z = -16+j*2.985
        yield 'bulkhead',block(-1.68,1.68,-1.48,.68,z,z+.12)
    for x in (-1,1):
        yield 'keelson',block(x-.23,x+.23,.8,1.1,-16,8)


def bailey():
    for x in range(-34,36,4):
        yield from garan.place(pontoon(),x,0)
    for z in range(-16,8,2):
        yield 'girt',block(-36,36,1.1,1.7,z,z+.4)
    yield 'girt',block(-36,36,1.1,1.7,7.6,8)
    for i in range(216):
        x = -36+i/3
        for z in (-16,-8,0):
            yield 'raft',block(x,x+1/3,1.7,2,z,z+8)


def court():
    yield from garan.place(sanmon.members(),0,-4)
    for side in (-1,1):
        for role,m in garan.place(garan.gallery(-12,12),33*side,-4,3 if side>0 else 1):
            yield role,m.apply_translation([0,.22,0])


def gangway(tide):
    # Rigid eleven metre ribs pivot at the rear drum; nose rolls on deck.
    angle = asin(tide/11)
    turn = rotation_matrix(angle,[1,0,0])
    for z in (-11,0):
        wheel = cylinder(.25,3.1,sections=32)
        wheel.apply_transform(rotation_matrix(pi/2,[0,1,0]))
        yield 'drum',wheel.apply_translation([0,2.25-z*sin(angle),17.5+z*cos(angle)])

    def beam(role,a,b,c,d,e,f):
        m = block(a,b,c+.25,d+.25,e,f).apply_transform(turn)
        yield role,m.apply_translation([0,2.25,17.5])
    for x in (-1.25,0,1.25):
        yield from beam('rib',x-.13,x+.13,0,.28,-11,0)
    for j in range(44):
        yield from beam('slat',-1.6,1.6,.28,.4,-11+j/4,-10.75+j/4)
    for x in (-1.5,1.5):
        for z in range(-11,0,2):
            yield from beam('newel',x-.07,x+.07,.4,1.4,z,z+.14)
        yield from beam('rail',x-.08,x+.08,1.4,1.55,-11,0)


def members(tide=.75):
    if not -1.5<=tide<=1.5:
        raise ValueError('outside tidal range')
    yield 'sea',block(-54,54,-6,tide,-26,55)
    for x in (-26,26):
        yield 'reef',block(x-16,x+16,-6,2,17.5,48)
        for role,m in garan.place(tenshukaku.members(),x,34):
            yield role,m.apply_translation([0,2,0])
        yield from garan.place(gangway(tide),x,0)
    for x in (-32,-22,-16,-8,0,8,16,22,32):
        for z,turn in ((-18,0),(10,2)):
            yield from garan.place(mooring(tide),x,z,turn)
    for role,m in bailey():
        yield role,m.apply_translation([0,tide,0])
    for role,m in court():
        yield role,m.apply_translation([0,tide+2,0])
