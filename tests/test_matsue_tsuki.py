from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.matsue_tsuki import rocker, roll, members, PITCH
from core.architecture.timber_monuments import builder


def fit(beam,shoe,key):
    def at(mesh,x,y,z):
        assert np.linalg.norm(mesh.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y,z in product((-2.5*PITCH,.5*PITCH),(-.8,0),(-.22,.22)):
        for m in (beam,shoe):
            at(m,x,y,z)
    for x,d,z in product((-1.5*PITCH,-.5*PITCH),(-.1,.1),(-.5,-.22,.22,.5)):
        for m in [beam,key]+([shoe] if abs(z)<.3 else []):
            at(m,x,-.4+d*(1+.45*z),z)


@pytest.mark.parametrize('part,axis',list(product(range(3),repeat=2)))
def test_damage(part,axis):
    parts = [m for _,m in rocker()]
    fit(*parts)
    parts[part].apply_translation(np.eye(3)[axis]*.07)
    with pytest.raises(AssertionError):
        fit(*parts)


def test_straight_key():
    beam,shoe,key = [m for _,m in rocker()]
    assert key.volume==pytest.approx(.2*PITCH*1.46)
    assert beam.volume==pytest.approx(5.6-3*PITCH*.44*.8-PITCH*.2*.56)
    key.vertices[:,1] = np.where(key.vertices[:,1]<-.4,-.5,-.3)
    with pytest.raises(AssertionError):
        fit(beam,shoe,key)


def test_no_slip():
    shoe = dict(rocker())['shoe']
    for step in range(5):
        m = roll(shoe.copy(),step)
        v = m.vertices
        assert v[:,1].min()==pytest.approx(-2)
        contact = v[np.isclose(v[:,1],-2)]
        assert np.allclose(sorted(contact[:,0]),np.repeat((-step+np.array([-.5,.5]))*PITCH,4))
        assert contact[:,0].min()>-1.96
        assert contact[:,0].max()<1
        if step:
            assert contact[:,0].max()==pytest.approx(last)
        last = contact[:,0].min()


def test_canal():
    assert builder('matsue_tsuki') is members
    c = Counter(r for r,m in members())
    assert c['shoe']==c['cradle']==c['key']==c['bed']==20
    assert c['tread']==560 and c['ballast']==160 and c['hashira']==200
    assert c['gold']==10 and c['kawara']>30000
