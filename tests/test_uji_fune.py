from collections import Counter
import numpy as np
import pytest
from core.architecture.uji_fune import ferry, jaw
from core.architecture.timber_monuments import builder


def seated(parts):
    sole,lid,a,b = parts
    for half in (sole,lid):
        for pin in (a,b):
            pts = pin.vertices
            lo,hi = half.bounds[:,1]
            for p in pts[(pts[:,1]>=lo)&(pts[:,1]<=hi)]:
                assert np.linalg.norm(half.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for _,m in jaw()]
    seated(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seated(parts)


def test_stock():
    parts = [m for _,m in jaw()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts[:2])==pytest.approx(1.44*(2*1.2-.44*.36)-2*.32*.26*1.2)


def test_run():
    for x in np.linspace(-16,16,65):
        stock = list(ferry(x))
        for role,m in stock:
            if role=='track':
                lo,hi = m.bounds
            if role in ('sole','lid'):
                assert lo[0]<m.bounds[0,0]<m.bounds[1,0]<hi[0]
                pts = m.vertices[np.isclose(m.vertices[:,1],lo[1] if role=='sole' else hi[1])]
                assert np.allclose(np.unique(pts[:,2])[3:5],[lo[2],hi[2]])
    with pytest.raises(ValueError):
        list(ferry(16.1))


def test_palace():
    c = Counter(role for role,_ in builder('uji_fune')())
    assert c['track']==10 and c['pin']==40 and c['hanger']==20
    assert c['plank']==200 and c['chest']==30 and c['kawara']>25000
