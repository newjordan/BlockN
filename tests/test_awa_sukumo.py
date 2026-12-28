from collections import Counter
from math import pi, sin
import numpy as np
import pytest
from core.architecture.awa_sukumo import frame, bearing
from core.architecture.timber_monuments import builder


def fit(parts):
    seat,cap,left,right = parts
    for i,m in enumerate((seat,cap)):
        for j in range(9):
            a = j*pi/8
            for z in (-.3,.3):
                p = [.24*np.cos(a),(-1)**(1-i)*.24*sin(a),z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for peg in (left,right):
            for x,_,z in peg.vertices:
                for y in (0,1.1*i-.55):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for peg in (left,right):
        np.testing.assert_allclose(peg.bounds[:,1],[-.55,.74])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_shift(part,axis):
    parts = [m for _,m in bearing()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_bore():
    parts = [m for _,m in bearing()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.6*1.1*.6-8*.24**2*sin(pi/8)*.6+2*.14**2*.19)


def test_counterstroke():
    for a in np.linspace(-pi/6,pi/6,33):
        parts = {r:m for r,m in frame(a) if r in ('roller','ballast')}
        p,q = (parts[r].center_mass for r in ('roller','ballast'))
        np.testing.assert_allclose(p,[4*np.cos(a),4*sin(a),0],atol=1e-8)
        np.testing.assert_allclose(q,-.6*p,atol=1e-8)
    with pytest.raises(ValueError):
        list(frame(.53))


def test_procession():
    c = Counter(r for r,_ in builder('awa_sukumo')())
    assert c['seat']==c['journal']==20 and c['peg']==40
    assert c['spire']==10 and c['dye']==10 and c['resist']+c['indigo']==5120
    assert c['kawara']>38000 and c['kusabi']==224
