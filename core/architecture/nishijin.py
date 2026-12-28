"""Nishijin-inspired weaving court. Y up; indexed plain-weave sheds, metres."""
import trimesh
from . import kondo
from .kigumi import block
from .renritsu import turret
from .uto import bored


def line(a,b,r):
    return trimesh.creation.cylinder(radius=r, segment=[a,b], sections=8)


def joined(parts, axis):
    for m in parts:
        m.update_faces(~(m.triangles[:,:,axis]==0).all(axis=1))
    m = trimesh.util.concatenate(parts)
    m.merge_vertices()
    return m


def harness():
    # Two through mortises per stile; rails have vertical cross-key slots.
    for s in (-1,1):
        cheeks, ends = [], []
        for t in (-1,1):
            a,b = sorted((0,t*.54))
            m = bored(-.075,.075,a-.43*t,b-.43*t,-.07,.07,0)
            m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[.86*s,.43*t,0]
            cheeks.append(m)
            a,b = sorted((0,t*1.07))
            m = bored(2*a,2*b,-.08,.08,-.04,.04,1.9*t)
            m.vertices[:] = m.vertices[:,[0,2,1]]*[.5,-1,.5]+[0,.43*s,0]
            ends.append(m)
            yield 'cotter',block(.95*t-.02,.95*t+.02,.43*s-.095,.43*s+.095,-.02,.02)
        yield 'jamb',joined(cheeks,1)
        yield 'shaft',joined(ends,0)


def loom(pick=1):
    if pick not in (-1,1):
        raise ValueError('choose the odd or even shed')
    for s in (-1,1):
        x = 1.22*s
        yield 'sole',block(x-.09,x+.09,0,.15,-1.74,1.74)
        yield 'upright',block(x-.08,x+.08,.15,2.65,-.09,.09)
        for z in (-1.5,1.5):
            yield 'cheek',block(x-.08,x+.08,.15,1.55,z-.08,z+.08)
        yield 'roller',line([-1.14,1.33,1.5*s],[1.14,1.33,1.5*s],.12)
        yield 'pivotbed',block(x-.08,x+.08,.15,.42,1.12,1.28)
    yield 'fulcrum',line([-1.14,.34,1.2],[1.14,.34,1.2],.045)
    yield 'caprail',block(-1.32,1.32,2.65,2.79,-.16,.16)
    # Equal changes in drop length at the two ends of the overhead balance.
    yield 'sling',line([0,2.65,0],[0,2.3,0],.025)
    yield 'balance',line([0,2.3-.15*pick,-.13],[0,2.3+.15*pick,.13],.035)
    for s in (-1,1):
        z,dy = .13*s,.15*s*pick
        for role,m in harness():
            yield role,m.apply_translation([0,1.45+dy,z])
        # Side bridles leave the warp path clear.
        for u in (-1,1):
            yield 'bridle',line([0,2.3+dy,z],[.68*u,1.92+dy,z],.012)
            yield 'bridle',line([.68*u,.98+dy,z],[s*.18,.67+dy,z],.012)
        yield 'tieup',line([s*.18,.67+dy,z],[s*.18,.34+dy,z],.016)
        pedal = block(.18*s-.09,.18*s+.09,-.04,.04,-.98,1.28)
        pedal.vertices[:,1] += .34+dy*(1.2-pedal.vertices[:,2])/(1.2-z)
        yield 'pedal',pedal
        for i in range(12):
            x = (2*i-11.5+(s+1)/2)*.06
            eye = [x,1.45+dy,z]
            for u in (-1,1):
                yield 'heddle',line(eye,[x,eye[1]+u*.39,z],.006)
                yield 'indigo' if s<0 else 'silk',line(eye,[x,1.45,1.5*u],.018)
    yield 'shuttle',block(-.58,.58,1.4,1.5,-.65,-.52)


def members(pick=1):
    for role,m in kondo.members():
        if role not in ('altar','altarleg','dais'):
            yield role,m
    for s in (-1,1):
        for role,m in turret(s,False,5):
            yield role,m.apply_translation([28*s,0,0])
        for j in range(5):
            x = 28*s+(j-2)*2.35
            yield 'staff',line([x,0,-9],[x,14,-9],.07)
            yield 'finial',line([x-.92,13.8,-9],[x+.92,13.8,-9],.055)
            for i in range(15):
                y = 13.8-.64*i
                yield ('silk' if i%5==3 else ('indigo' if j%2 else 'brocade')),block(x-.84,x+.84,y-.64,y,-9.11,-9.07)
    for x in range(-8,9,4):
        for z in (-4,0,4):
            for role,m in loom(pick if (x+z)%8==0 else -pick):
                yield role,m.apply_translation([x,1.2,z])
