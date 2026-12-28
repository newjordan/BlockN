from collections import Counter
import numpy as np
import pytest
from core.architecture.lucerne import splice, gable
from core.architecture.timber_monuments import builder


def seated(parts):
    # Both faces of the dovetail bore must match the drift and both hook shoulders.
    for m,sign in zip(parts,[-1,1,0]):
        v = m.vertices
        for s in (-1,1):
            for z in (-1,1):
                depth = z*(.38 if sign else .58)
                points = [(.16*s,0,depth),(.256*s,.14*(sign or 1),depth)]
                if sign:
                    points.extend([(s,y,depth) for y in (-.21,.21)])
                    points.extend([(.55*s,y,depth) for y in (0,-s*.21)])
                else:
                    points.append((.256*s,-.14,depth))
                if not all(np.any(np.linalg.norm(v-p,axis=1)<1e-7) for p in points):
                    return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,shift):
    parts = [m for _,m in splice()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_stock():
    a,b,key = [m for _,m in splice()]
    assert all(m.is_volume for m in (a,b,key))
    assert a.volume+b.volume+key.volume*.76/1.16 == pytest.approx(16*1.1*.76)
    assert a.volume==pytest.approx(b.volume)
    key.apply_scale([.9,1,1])
    assert not seated([a,b,key])


def test_roof():
    for r,m in gable(2):
        x,y,z = m.vertices.T
        if r=='rafter':
            assert np.allclose(sorted(y+abs(z)),[10.8]*4+[11.1]*4)
        if r=='red':
            assert np.isclose(y+abs(z),10.54).sum()==4
            assert min(y)==6.4


def test_crossing():
    counts = Counter(r for r,m in builder('lucerne')())
    assert counts['hook']==counts['drift']==counts['counter']==45
    assert counts['pile']==66 and counts['joist']==288
    assert counts['azure']+counts['red']==1184
    assert counts['kawara']==28352
