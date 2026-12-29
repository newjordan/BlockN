from itertools import product
from collections import Counter
import pytest
import numpy as np
from core.architecture.merina_tandroka import horns, hall
from core.architecture.timber_monuments import builder


def seat(parts):
    for u,v in product((-.075,.075),repeat=2):
        for m,depths in zip(parts,[(-.34,-.14,.14,.34),(-.14,.14),(-.53,.53)]):
            for z in depths:
                target = [u-v,1.6*(u+v),z]
                assert np.linalg.norm(m.vertices-target,axis=1).min()<1e-8


@pytest.mark.parametrize('i,axis',list(product(range(3),repeat=2)))
def test_damage(i,axis):
    parts = [m for _,m in horns()]
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seat(parts)


@pytest.mark.parametrize('end',[.25,2.8])
def test_stock(end):
    parts = [m for _,m in horns(end)]
    seat(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    # Two bevelled strips less their common rhombus plus projecting pin ends.
    assert sum(m.volume for m in parts)==pytest.approx(3.2*((7.75+end-.25)*.68+.15**2*.38))


def test_heels():
    feet = []
    count = 0
    for role,m in hall(4,9):
        if role in ('fork','blade'):
            feet.append(m.vertices[np.isclose(m.vertices[:,1],20)])
        if role=='tie':
            assert len(feet)==2
            for p in feet:
                assert np.ptp(p[:,0])==pytest.approx(1)
                assert np.all(p>=m.bounds[0]-1e-8) and np.all(p<=m.bounds[1]+1e-8)
            feet.clear()
            count += 1
    assert count==10


def test_compound():
    c = Counter(r for r,m in builder('merina_tandroka')())
    assert c['fork']==c['blade']==c['pin']==c['tie']==36
    assert c['post']==144 and c['deck']==5
    assert c['hay']+c['reed']+c['ochre']==15872
