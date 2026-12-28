from collections import Counter
import numpy as np
import pytest
from core.architecture.mino import row
from core.architecture.timber_monuments import builder


def seated(parts):
    for x,(journal,bearing,standard) in zip((-7,7),(parts[1:4],parts[4:7])):
        if not all(np.allclose(m.bounds.mean(0),[x,h,0],atol=1e-8,rtol=0)
                   for m,h in zip((journal,bearing,standard),(3.6,3.6,1.595))):
            return False
        if not np.isclose(standard.bounds[1,1],bearing.bounds[0,1]):
            return False
    return True


@pytest.mark.parametrize('index',range(1,7))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,delta):
    parts = [m for _,m in row(.13)]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_motion():
    for a in np.linspace(-.16,.16,65):
        parts = list(row(a))
        assert seated([m for _,m in parts])
        for role,m in parts:
            p = m.vertices[:,1:]-[3.6,0]
            if role in ('socket','journal','arbor'):
                flat = abs(p@[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]).max(1)
                assert flat.min()==pytest.approx(.14)
                assert np.count_nonzero(np.isclose(flat,.14))==(8 if role=='arbor' else 96)
            if role=='journal':
                assert np.linalg.norm(p,axis=1).max()==pytest.approx(.26)
            if role=='bearing':
                assert np.linalg.norm(p,axis=1).min()==pytest.approx(.265)
            if role in ('reed','batten'):
                assert abs(p[:,1]).max()<1.46 and m.bounds[0,1]>.16
    with pytest.raises(ValueError):
        list(row(.17))


def test_palace():
    c = Counter(r for r,m in builder('mino')())
    assert c['spire']==5 and c['arbor']==16 and c['socket']==96
    assert c['pulp']==48 and c['reed']==2880
    assert c['kawara']==40*sum(round(4.5*r) for r in [18]+[12,6]*5)


def test_roof_beds():
    from core.architecture.mino import lantern
    count = 0
    for role,m in lantern(16,0,True):
        if role=='keta':
            level = m.bounds[1,1]
        if role=="saddle":
            assert m.bounds[0,1]==pytest.approx(level)
            assert m.is_volume
            count += 1
        if count and previous=="saddle":
            assert role=="taruki"
            assert np.allclose(last.vertices[[2,3,6,7]],m.vertices[[0,1,4,5]])
        previous,last = role,m
    assert count>100
