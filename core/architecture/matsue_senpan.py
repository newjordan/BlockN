"""Matsue Ōgi — imagined canal regatta; metres, Y up, fan axis Z."""
import numpy as np
from . import renritsu
from .gion_hashigo import eye
from .hikone_kaidan import journal
from .kigumi import block

SITES = [(20+12*i,3,-26+1.2*abs(i)) for i in range(-4,5)]
LEAVES = range(-6,7)


def axial(mesh):
    mesh.vertices[:] = mesh.vertices[:,[1,2,0]]
    return mesh


def hub(depth=.042):
    """Six longitudinal teeth register both cheeks and a replaceable round sleeve."""
    if not .015 <= depth <= .06:
        raise ValueError('spline depth')
    parts = [('shaft',journal(-.9,.9,.12)),('bush',journal(-.52,.52,.12,.22))]
    for s in (-1,1):
        m = eye(.71*s,.19,.12,.32,2.08)
        m.vertices[:,1:] *= -1
        parts.append(('cheekpost',m))
    for role,m in parts:
        v = m.vertices[:,1:]
        r = np.linalg.norm(v,axis=1)
        theta = np.arctan2(v[:,1],v[:,0])
        tooth = np.isclose(r,.12)&(np.cos(6*theta)>.5)
        v[tooth] *= 1+depth/.12
        yield role,axial(m)


def leaf(k):
    m = eye(k*.08,.038,.224,.28,.50)
    yield 'heel',axial(m)
    z = k*.08
    yield 'spoke',block(-.04,.04,.78,5.64,z-.035,z+.035)
    # Split the painted sun around the central stave; gold bands trace the rim.
    for i in range(20):
        for s in (-1,1):
            a = 1.6+i*.20
            m = block(*sorted((.04*s,.1*s)),a,a+.2,z-.019,z+.019)
            x,y,_ = m.vertices.T
            edge = abs(x)>.08
            x[edge] = s*y[edge]*np.tan(.1)
            role = 'gilt' if i in (0,2,17,19) else 'paper'
            if (3.72*np.sin(.20*k))**2+(a+.1-3.72*np.cos(.20*k))**2<1.65:
                role = 'sun'
            yield role,m


def boat():
    yield from hub()
    for i in range(-20,20):
        a = i*.25
        yield 'deck',block(a,a+.25,-2.52,-2.4,-1.42,1.42)
        for s in (-1,1):
            for j in range(6):
                m = block(a,a+.25,-3.72+j*.2,-3.52+j*.2,*sorted((s*1.28,s*1.42)))
                x,y,z = m.vertices.T
                z *= 1+.29*(y+2.52)
                x *= 1+.26*(y+2.52)
                yield 'wale' if j in (2,5) else 'hull',m
            if i%4==0:
                yield 'railpost',block(a,a+.11,-2.4,-1.9,*sorted((s*1.25,s*1.36)))
    yield 'sole',block(-3.44,3.44,-3.83,-3.72,-.926,.926)
    for s in (-1,1):
        yield 'rail',block(-5,5,-1.9,-1.8,*sorted((s*1.24,s*1.37)))
        m = block(*sorted((s*5,s*5.12)),-3.72,-2.52,-1.42,1.42)
        x,y,z = m.vertices.T
        x += s*1.3*(y+2.52)
        z *= 1+.29*(y+2.52)
        yield 'prow',m


def fleet():
    for p in SITES:
        for group in [boat(),*(leaf(k) for k in LEAVES)]:
            for role,m in group:
                yield role,m.apply_translation(p)


def members():
    yield from renritsu.members()
    yield 'canal',block(-42,82,-1.3,-.05,-33,-13)
    yield from fleet()
