from collections import Counter
import numpy as np
import pytest
from core.architecture.hakusan import flight, ascent
from core.architecture.timber_monuments import builder


def registered(parts):
    for x,beam in zip((-2,0,2),parts[:3]):
        if not np.isclose(beam.bounds[:,0].mean(),x):
            return False
        for tread in parts[3:]:
            if not np.isclose(tread.bounds[:,0].mean(),0):
                return False
            edge = tread.vertices[:6,1:]
            if np.linalg.norm(edge[:,None]-beam.vertices[:,1:],axis=2).min(1).max()>1e-7:
                return False
    return True


@pytest.mark.parametrize('i',range(13))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    parts = [m for _,m in flight()]
    assert registered(parts)
    parts[i].apply_translation(axis*.03)
    assert not registered(parts)


def test_rib_fill():
    p = [m for _,m in flight()]
    assert all(m.is_volume for m in p)
    # Ten level tops average .1 above the pitch line, soffit .5 below.
    assert p[0].volume/.32+sum(m.volume/5 for m in p[3:])==pytest.approx(4*.6)
    for m in p:
        a,b = np.split(m.vertices,2)
        np.testing.assert_allclose(a[:,1:],b[:,1:])


def test_ascent():
    parts = list(ascent())
    t = np.array([m.bounds for r,m in parts if r=='tread'])
    np.testing.assert_allclose(t[:,1,1],np.arange(1,61)*.2)
    np.testing.assert_allclose(t[:,0,2],np.arange(60)*.4)
    for role,m in parts:
        v = m.vertices
        y = v[:,1]-.5*v[:,2]
        if role=='bent':
            np.testing.assert_allclose([min(y),max(y)],[-.94,-.5])
        if role=='pier':
            np.testing.assert_allclose(y[v[:,1]>-2],-.94)
        if role=='stringer':
            assert min(y)==pytest.approx(-.5)


def test_precinct():
    c = Counter(r for r,_ in builder('hakusan')())
    assert c['tread']==120 and c['stringer']==36 and c['ridge']==3
    assert c['pier']==28 and c['bent']==14
    assert c['kawara']==28*sum(round(a*4.5)+round(b*4.5) for a,b in
                               [(14,9),(18,9),(16,7),(22,9),(20,7),(18,5)])
