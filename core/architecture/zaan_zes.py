"""Zaan Zes — opposing Dutch wind batteries on a timber canal wharves.
Y up, metres. Prescribed 2:1 takeoff; transmission gearing omitted.
"""
from math import asin, cos, sin, sqrt, pi
import trimesh
from .garan import place
from .kigumi import block
from .stave import _round_stock as rod
from .woolhall import cut_stock
from .zaan import tower, rotor


SITES = (-23,23)


def splice(slope=.12):
    """Twin opposed taper keys bind the forked lower pitman to its tongue."""
    if not .05 <= slope <= .16:
        raise ValueError('key slope')
    xs = [-.3,-.1,.1,.3]
    ys = [.35,1.8,2,2.16,2.84,3,3.2,4.65]
    zs = [-.2,-.08,.08,.2]
    for role,lower in [('fork',True),('tongue',False)]:
        def keep(i,j,k):
            if i==1 and j in (2,4):
                return False
            return (j==0 or (j<6 and k!=1)) == lower
        mesh = cut_stock(xs,ys,zs,keep)
        for v in mesh.vertices:
            if v[1] in (2.16,3):
                v[1] += (1 if v[1]<2.5 else -1)*slope*v[2]
        yield role,mesh
    for y,s in [(2,1),(2.84,-1)]:
        m = block(-.1,.1,y,y+.16,-.36,.36)
        for v in m.vertices:
            if v[1]>y:
                v[1] += s*slope*v[2]
        yield 'cotter',m


def pitman():
    yield from splice()
    for y in (0,5):
        ring = trimesh.creation.annulus(.16,.35,.4,sections=32)
        for v in ring.vertices:
            if max(abs(v[:2]))>.2:
                v[:2] *= .35/max(abs(v[:2]))
        yield 'eye',ring.apply_translation([0,y,0])


def crank():
    yield 'pin',rod([1,0,-.21],[1,0,.21],.158)
    for s in (-1,1):
        yield 'web',rod([0,0,s*.4],[1,0,s*.4],.19)
        yield 'shaft',rod([0,0,s*.4],[0,0,s*2],.17)
        yield 'boss',rod([1,0,s*.21],[1,0,s*.59],.19)


def saw():
    yield 'pin',rod([0,0,-.21],[0,0,.21],.158)
    for s in (-1,1):
        yield 'red',block(-2,2,-.27,.27,.4*s-.19,.4*s+.19)
        yield 'stile',block(1.8*s-.2,1.8*s+.2,-4.6,-.27,-.59,.59)
    yield 'red',block(-2,2,-5,-4.6,-.59,.59)
    yield "batten",block(-1.6,1.6,-.47,-.27,-.21,.21)
    for j in range(-9,10):
        x = .16*j
        yield 'blade',block(x-.015,x+.015,-4.6,-.47,-.16,.16)
        for i in range(40):
            y = -4.52+.1*i
            tooth = block(x-.015,x+.015,y,y+.06,-.25,-.16)
            tooth.vertices[:,1] += .5*(tooth.vertices[:,2]+.16)
            yield 'tooth',tooth


def groups():
    for x in SITES:
        yield 'sails',x,0,rotor(0)
        for z in (-4,0,4):
            yield 'wheel',x,z,crank()
            yield 'link',x,z,pitman()
            yield 'gate',x,z,saw()


def moving():
    for _,_,_,group in groups():
        yield from group


def battery():
    for role,m in tower():
        yield role,m.apply_translation([0,6,0])
    for j in range(60):
        x = -9+j*.3
        for y in (1,15.6):
            yield 'deck',block(x,x+.298,y-.4,y,-9,9)
    for z in range(-8,9,2):
        yield 'sill',block(-9,9,.16,.6,z-.25,z+.25)
        yield 'tie',block(-8,8,15,15.6,z-.32,z+.32)
        for s in (-1,1):
            x = 7*s
            yield 'mast',block(x-.32,x+.32,1,15,z-.32,z+.32)
            yield 'brace',rod([x,11,z],[4*s,15,z],.22)
            yield 'pile',rod([x,-1,z],[x,.16,z],.35)
            for j in range(56):
                if z<8 and not (j%18 in range(5,14) and z in (-6,-2,2,6)):
                    y = 1+j*.25
                    yield 'green',block(x+s*.4-.08,x+s*.4+.08,y,y+.245,z,z+2)
    for z in (-4,0,4):
        for s in (-1,1):
            yield 'guide',block(s*2.2-.2,s*2.2+.2,1,15,z-.6,z+.6)
            for side in (-1,1):
                yield 'rail',block(s*2-.4,s*2+.4,1,15,z+.7*side-.11,z+.7*side+.11)
    for z in (-6,-2,2,6):
        for s in (-1,1):
            yield 'post',block(1.3*s-.18,1.3*s+.18,1,12.5,z-.18,z+.18)
        yield 'bearer',block(-1.5,1.5,12.5,12.83,z-.19,z+.19)


def members(local=False):
    yield 'canal',block(-48,48,-1,0,-32,28)
    for x in SITES:
        yield from place(battery(),x,0)
        for i in range(15):
            a = x-7+i
            yield 'log',rod([a,.18,-28+i%4],[a,.18,-12],.47)
        for j in range(40):
            a = x-6.3+.3*j
            yield 'board',block(a,a+.298,.7,1,9,19)
    for i in range(240):
        a = -36+i*.3
        yield 'board',block(a,a+.298,.7,1,19,24)
    for z in (20,23):
        yield 'tie',block(-36,36,.3,.7,z-.22,z+.22)
        for x in range(-35,36,2):
            yield 'pile',rod([x,-1,z],[x,.3,z],.23)
    if local:
        yield from moving()
        return
    for kind,x,z,group in groups():
        angle = 1+z*pi/6
        h = 13+sin(angle)-sqrt(25-cos(angle)**2)
        if kind=="sails":
            for role,m in rotor(.5):
                yield role,m.apply_translation([x,6,0])
            continue
        turn = {"link":-asin(cos(angle)/5),"gate":0,"wheel":angle}[kind]
        mat = trimesh.transformations.rotation_matrix(turn,[0,0,1])
        mat[:3,3] = [x,13 if kind=="wheel" else h,z]
        for role,m in group:
            yield role,m.apply_transform(mat)
