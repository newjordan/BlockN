"""Sencha: mountain tea palace. Y up, indexed rolling contact, metres."""
from math import sin, cos
import trimesh
from . import kondo, urushi
from .renritsu import placed
from .kigumi import block
from .uto import bored


def cradle():
    # Radius 1.5, sagitta measured from the common tangent. Two forked
    # shoes receive a continuous stretcher, keyed independently at each end.
    for z in (-.55,.55):
        yield 'rocker',trimesh.convex.convex_hull(
            [[1.5*sin(i*.04),1.5*(1-cos(i*.04)),z+d]
             for i in range(-20,21) for d in (-.21,.21)])
        h = 1.5*(1-cos(.8))
        for d in (-.15,.15):
            fork = bored(-.21,.21,h-.62,.16,d-.06,d+.06,0)
            fork.vertices[:] = fork.vertices[:,[2,1,0]]*[-1,1,1]+[0,.62,z]
            yield 'fork',fork
        yield 'drawpin',block(-.29,.29,.58,.66,z-.04,z+.04)
    # Twin bores in one solid: join at midspan, removing mating faces.
    parts = []
    for a,b,c in ((-.82,0,-.55),(0,.82,.55)):
        m = bored(a,b,-.16,.16,-.09,.09,c)
        m.update_faces(abs(m.triangles[:,:,0].mean(1))>1e-8)
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[0,.62,0]
        parts.append(m)
    tie = trimesh.util.concatenate(parts)
    tie.merge_vertices()
    yield 'stretcher',tie
    for i in range(-12,13):
        yield 'bamboo',block(i*.08-.04,i*.08+.04,.78,.85,-.8,.8)
    yield 'leaf',block(-.89,.89,.85,.91,-.69,.69)
    for s in (-1,1):
        yield 'grip',block(s*.95-.05,s*.95+.05,.85,1.03,-.99,.99)


def table(index):
    if index not in range(-6,7) or int(index)!=index:
        raise ValueError('rocker stop')
    for z in (-.55,.55):
        yield 'track',block(-1.4,1.4,0,.24,z-.23,z+.23)
    angle = .04*index
    pose = trimesh.transformations.rotation_matrix(angle,[0,0,1],[0,1.5,0])
    for r,m in cradle():
        yield r,m.apply_transform(pose).apply_translation([-1.5*angle,.24,0])


def palace():
    for r,m in kondo.terrace():
        if r not in ('altar','altarleg','dais'):
            yield r,m
    yield from kondo.roof(False)
    yield from kondo.roof(True)
    for x in range(-8,9,4):
        for z in range(-4,5,4):
            for r,m in table((x+z)//2):
                yield r,m.apply_translation([x,1.2,z])
    for x in kondo.INNER:
        for z in (-6,6):
            yield "bolster",block(x-.23,x+.23,14.6,15,z-.23,z+.23)
        yield 'girder',block(x-.2,x+.2,5.6,6,-6,6)
    for j in range(60):
        yield 'board',block(-10.2,10.2,6,6.12,-6+j*.2,-5.8+j*.2)
    for x in range(-8,9,4):
        for z in (-3,3):
            for dx in (-1,1):
                for dz in (-1.7,1.7):
                    yield 'rack',block(x+dx-.07,x+dx+.07,6.12,9,z+dz-.07,z+dz+.07)
            for i in range(8):
                y = 6.3+i*.35
                for dx in (-.88,.88):
                    yield 'rail',block(x+dx-.05,x+dx+.05,y,y+.07,z-1.8,z+1.8)
                for j in range(30):
                    yield 'bamboo',block(x-.93,x+.93,y+.07,y+.11,z-1.8+.12*j,z-1.69+.12*j)
                yield 'leaf',block(x-.88,x+.88,y+.11,y+.17,z-1.7,z+1.7)


def steam():
    yield from urushi.chamber(0, furnished=False)
    for x in range(-12,13,3):
        for i in range(8):
            y = .42*i
            for r,rad,h in [('vat',1,.36),('hoop',1.05,.06)]:
                yield r,trimesh.creation.cylinder(radius=rad,segment=[[x,y,0],[x,y+h,0]])
                y += h


def members():
    yield from palace()
    yield 'ishi',block(-38,38,-13,0,-16,16)
    for s in (-1,1):
        yield from placed(steam(),28*s,0,True)
    for i in range(6):
        y,z = -2*(i+1),-22-6*i
        for s in (-1,1):
            yield 'earth',block(min(2*s,38*s),max(2*s,38*s),-13,y,z,z+6)
            for j in range(3):
                for k in range(36):
                    x = s*(2.5+k)
                    for r,w,h in [('hedge',.76,.66),('tips',.54,.22)]:
                        c = z+1+j*2
                        b = y if r=='hedge' else y+.66
                        yield r,block(x-.49,x+.49,b,b+h,c-w,c+w)
        for j in range(10):
            yield 'tread',block(-2,2,-13,y+.2*(j+1),z+.6*j,z+.6*j+.6)
