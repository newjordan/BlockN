from collections import Counter
from math import pi, sin
import numpy as np
import pytest
from core.architecture.awa_ai import lift, pulley
from core.architecture.timber_monuments import builder


def audit(parts):
    for role,m in parts:
        v = m.vertices
        if role in ('stock','shoe'):
            r = np.linalg.norm(v[:,:2],axis=1)
            assert np.allclose(r[r<.3],.16) and (r<.3).sum()==4
            assert np.allclose(abs(v[:,2].mean()),.42)
            assert np.allclose(abs(v[r>.3,:2]).max(1),.44)
        elif role in ('journal','wheel'):
            assert np.allclose(m.bounds.mean(0),0)
            radii = np.linalg.norm(v[:,:2],axis=1)
            assert (radii.max() if role=='journal' else radii.min())==pytest.approx(.16 if role=='journal' else .17)
        else:
            assert np.allclose(abs(m.bounds.mean(0)),dict(strap=[.5,.28,.42],heel=[0,.51,.42],neck=[0,.72,.42])[role])


def test_split():
    parts = list(pulley())
    audit(parts)
    wood = sum(m.volume for r,m in parts if r in ('stock','shoe'))
    axle = 8*.16**2*sin(pi/8)
    assert wood == pytest.approx(.48*(.88**2-axle))
    assert .17*np.cos(pi/48)>.16


@pytest.mark.parametrize('role','stock shoe strap heel neck journal wheel'.split())
@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('sign',[-1,1])
def test_displaced(role,axis,sign):
    parts = list(pulley())
    next(m for r,m in parts if role==r).apply_translation(sign*.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts)


def test_stroke():
    for h in np.linspace(0,7,29):
        parts = list(lift(h))
        cords = [m for r,m in parts if r=='fall']
        assert sum(m.extents[1] for m in cords)==pytest.approx(22)
        for m in cords:
            x,y,z = m.bounds[0]
            assert any(abs(b.bounds[1,1]-y)<1e-8 and np.all(b.bounds[0,[0,2]]< [x,z]) and
                       np.all(b.bounds[1,[0,2]]>[x,z]) for r,b in parts if r in ('batten','ballast'))
        assert min(m.bounds[0,1] for r,m in parts if r=='indigo')==pytest.approx(h-12.8)
    with pytest.raises(ValueError):
        list(lift(7.01))


def test_terraces():
    counts = Counter()
    for r,m in builder('awa_ai')():
        counts[r]+=1
        if r=='vat':
            assert np.allclose(m.extents,[4,1.5,4])
    assert counts['hashira']==180 and counts['kusabi']==360
    assert counts['wheel']==counts['ballast']==160 and counts['vat']==80
    assert counts['kawara']==39520 and counts['rafter']==10400
