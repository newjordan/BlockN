"""Lotus court: a suspended tengai and a slide-apart pedestal in the Great Hall."""
from math import pi, tan
import trimesh
from . import daibutsuden, nanendo
from .kigumi import block, _U, _V, _W

N = 32
SPLAY = tan(pi/N)
BEARING = 23+10*(.48/13+.52/169)-.18


def ring(a,b,y,h):
    m = block(-1,1,y,h,-b,-a)
    m.vertices[:,0] *= -m.vertices[:,2]*SPLAY
    return m


def jaws(a,b,y,h,width):
    for side in (-1,1):
        m = ring(a,b,y,h)
        mask = _U == (side<0)
        m.vertices[mask,0] = side*width[mask]
        yield m


def socket():
    """Split drum. Drive the two keys from opposite ends above each spoke."""
    yield 'sole',ring(3,3.6,19,19.25)
    for m in jaws(3,3.6,19.25,19.85,.16+0*_V):
        yield 'jaw',m
    yield 'crown',ring(3,3.6,19.85,20.1)
    yield 'spoke',block(-.16,.16,19.25,19.7,-8.4,-2.5)
    for upper in (False,True):
        m = block(-.16,.16,19.7,19.85,-3.8,-2.8)
        face = _V == (not upper)
        m.vertices[face,1] = 19.725+.1*_W[face]
        yield 'drive',m


def canopy():
    yield from socket()
    for j in range(11):
        r = 3.6+j*.4
        yield 'lacquer' if j%2 else 'leaf',ring(r,r+.4,19.7,19.8)
    yield 'rim',ring(8,8.4,19.7,20)
    for i in range(1,8):
        x = (i/4-1)*8.2*SPLAY
        if abs(x)<.2:
            continue
        for j in range(8-abs(i-4)):
            y = 19.7-j*.19
            yield 'pendant' if j%2 else 'leaf',block(x-.06,x+.06,y-.19,y,-8.24,-8.16)


def lotus():
    """Constant-section radial dovetail with a blind inner stop; withdraw toward -Z."""
    yield 'base',ring(.5,7.3,0,1.1)
    yield 'stop',ring(.5,6,1.1,2)
    for m in jaws(6,7.3,1.1,1.55,.37-.14*_V):
        yield 'groove',m
    m = block(-1,1,1.1,1.55,-7.3,-6)
    m.vertices[:,0] *= .37-.14*_V
    yield 'tail',m
    yield 'heel',ring(6,7.3,1.55,2)
    # Faceted, recurved blade, narrowed at the tip.
    profile = [(2,6.65,.56),(2.35,7.04,.64),(2.8,7.32,.57),(3.24,7.44,.32),(3.56,7.38,.025)]
    for (y,a,w),(h,b,v) in zip(profile,profile[1:]):
        m = block(-1,1,y,h,-.26,0)
        m.vertices[:,2] -= a+(b-a)*_V
        m.vertices[:,0] *= w+(v-w)*_V
        yield 'petal',m


def members():
    for role,m in daibutsuden.members():
        if role not in ('lotus','dais'):
            yield role,m
    for z in (-3.3,0,3.3):
        yield 'binder',block(-6.36,6.36,BEARING-.6,BEARING,z-.23,z+.23)
    for i in range(N):
        rot = trimesh.transformations.rotation_matrix(2*pi*i/N,[0,1,0])
        for role,m in canopy():
            yield role,m.apply_transform(rot)
        if i%8==0:
            yield 'hanger',block(-.18,.18,20.1,BEARING-.6,-3.48,-3.12).apply_transform(rot)
        for role,m in lotus():
            yield role,m.apply_transform(rot).apply_translation([0,0,1])
    for side in (-1,1):
        for role,m in nanendo.members():
            yield role,m.apply_translation([46*side,0,-8])
