from collections import Counter
import numpy as np
import pytest
from core.architecture.nagano_hoshi import bogie, leaf
from core.architecture.timber_monuments import builder


def fit(parts):
    wheel,liner,axle,l,k,r,q,seat = parts
    for m in (wheel,liner,axle):
        np.testing.assert_allclose(m.bounds.mean(0),0,atol=1e-9)
    np.testing.assert_allclose(seat.bounds,[[-.45,.64,-.61],[.45,.84,.61]])
    for s,box,key in [(-1,l,k),(1,r,q)]:
        for x in (-.11,.11):
            for y in (-.11,.11):
                for z in (.32,.56):
                    assert np.isclose(box.vertices,[x,y,s*z]).all(1).any()
        for x in (-.055,.055):
            for y in (-.11,.11):
                for z in (.56,.68*(1+.18*y)):
                    assert np.isclose(axle.vertices,[x,y,s*z]).all(1).any()
        np.testing.assert_allclose(key.bounds.mean(0),[0,0,s*.642032])


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in bogie(0)]
    fit(parts)
    parts[part].apply_translation(.06*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_capture():
    parts = [m for _,m in bogie(0)]
    assert [m.euler_number for m in parts]==[0,0,-2,0,2,0,2,2]
    assert all(m.is_volume for m in parts)
    assert sum(parts[i].volume for i in (2,4,6))==pytest.approx(.22**2*1.68+2*.11*.12*.5)
    for lip in parts[3],parts[5]:
        x,y,z = lip.vertices.T
        assert min(abs(z[y>-.88]))>.28
        assert .12<min(abs(z))<.28
        assert max(y[abs(z)<.28])<-.84
    assert .194*np.cos(np.pi/64)>.19
    with pytest.raises(ValueError):
        next(leaf(1,9.01,17))


def test_rolling():
    samples = np.array([next(bogie(d))[1].vertices for d in np.linspace(-9,9,73)])
    radii = np.linalg.norm(samples[0,:,:2],axis=1)
    i = radii.argmax()
    angles = np.unwrap(np.arctan2(samples[:,i,1],samples[:,i,0]))
    np.testing.assert_allclose(np.diff(angles)*radii[i],-.25)
    assert np.max(abs(samples[:,:,1].min(1)+.6))<.00073


def test_precinct():
    c = Counter(r for r,_ in builder('nagano_hoshi')())
    assert c['wheel']==84 and c['box']==c['key']==168
    assert c['track']==14 and c['mat']==504 and c['ridge']==14
    assert c['kawara']==14*29*58
