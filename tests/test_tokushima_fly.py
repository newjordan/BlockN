from collections import Counter
import numpy as np
import pytest
from core.architecture.tokushima_fly import tackle, fly
from core.architecture.timber_monuments import builder


def fit(parts):
    pin,wheel = parts[-2:]
    for i,m in enumerate(parts[:2]+parts[6:8]):
        for x,y,_ in pin.vertices:
            if abs(x)<.01 or (-1)**i*y>1e-9:
                continue
            for z in m.bounds[:,2]:
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
        np.testing.assert_allclose(m.bounds[:,2],np.array([-.55,-.27])+.82*(i//2))
    for j in (0,6):
        for k in (2,4):
            bolt,head = parts[j+k:j+k+2]
            np.testing.assert_allclose(head.centroid,bolt.centroid-[0,.81,0],atol=1e-10)
            for x,y,z in bolt.vertices:
                m = parts[j+int(y>0)]
                assert np.linalg.norm(m.vertices-[x,max(y,-.46),z],axis=1).min()<1e-8
    np.testing.assert_allclose(pin.bounds[:,2],[-.68,.68])
    np.testing.assert_allclose(wheel.bounds[:,2],[-.22,.22])
    assert np.linalg.norm(wheel.vertices[:,:2],axis=1).min()==pytest.approx(.204)


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('index',range(14))
def test_fault(index,axis):
    parts = [m for _,m in tackle()]
    fit(parts)
    parts[index].apply_translation(.06*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in tackle()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:2]+parts[6:8])+parts[-2].volume*.56/1.36==pytest.approx(.98*1.46*.56-4*.08**2*1.46)


def test_counterstroke():
    for lift in np.linspace(0,10,41):
        lines = [m for r,m in fly(lift,20,0) if r=='line']
        np.testing.assert_allclose([m.bounds[0,1] for m in lines],[6+lift,16-lift]*2)
        assert sum(m.extents[1] for m in lines)==pytest.approx(36)
    with pytest.raises(ValueError):
        next(fly(11,20,1))


def test_theatres():
    c = Counter(r for r,_ in builder('tokushima_fly')())
    assert c['bridge']==9 and c['weight']==c['sheave']==18 and c['jaw']==36
    assert c['mat']==1440 and c['kusabi']==48 and c['kawara']>26000
