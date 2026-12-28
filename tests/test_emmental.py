from collections import Counter
import numpy as np
import pytest
from core.architecture.emmental import stirrup, vault
from core.architecture.timber_monuments import builder


def fit(parts):
    for cheek in parts[:2]:
        for key in parts[2:]:
            for x in cheek.bounds[:,0]:
                for z in key.bounds[:,2]:
                    ends = sorted(key.vertices[np.isclose(key.vertices[:,2],z),:2].tolist())
                    a,b = ends[:2],ends[2:]
                    for left,right in zip(a,b):
                        y = np.interp(x,[left[0],right[0]],[left[1],right[1]])
                        assert np.linalg.norm(cheek.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in stirrup()]
    fit(parts)
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in stirrup()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*.3*.48*5+2*(1.9-.6)*.4*.24)
    strips = [m for r,m in vault() if r in ('fir','larch')]
    assert sum(m.volume for m in strips)==pytest.approx(4*48*1.5*.96)


def test_exchange():
    c = Counter(r for r,_ in builder('emmental')())
    assert c['cheek']==c['cotter']==148 and c['cheese']==864
    assert c['rust']+c['brick']+c['clay']==36000
    assert c['prop']==132 and c['larch']==288
