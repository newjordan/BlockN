from collections import Counter
from math import pi, tan
import numpy as np
import pytest
from core.architecture.tongyeong import collar, drum
from core.architecture.timber_monuments import builder


def seated(parts):
    for i in range(0,16,2):
        for neighbour in (i,i-2):
            delta = parts[i+1].vertices[:,None]-parts[neighbour].vertices
            if (np.linalg.norm(delta,axis=2).min(1)<1e-8).sum()!=8:
                return False
    return True


@pytest.mark.parametrize('i',range(16))
@pytest.mark.parametrize('axis',np.eye(3))
def test_damage(i,axis):
    parts = [m for _,m in collar()]
    assert seated(parts)
    parts[i].apply_translation(.03*axis)
    assert not seated(parts)


def test_closed_octagon():
    parts = [m for _,m in collar()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(8*tan(pi/8)*(2.12**2-1.6**2)*.36)
    for i in range(0,16,2):
        v = parts[i].vertices
        normal = np.array([-np.sin(i*pi/8),np.cos(i*pi/8)])
        distances = v[:,:2]@normal
        assert distances.min()==pytest.approx(1.6)
        assert distances.max()==pytest.approx(2.12)


def test_shell_and_feet():
    stock = list(drum())
    for role,m in stock:
        if role=='stave':
            assert np.linalg.norm(m.vertices[:,:2],axis=1).max()==pytest.approx(1.6)
            np.testing.assert_allclose(m.bounds[:,2],[-1.36,1.36])
        if role=='foot':
            assert m.bounds[1,1]==pytest.approx(min(p.bounds[0,1] for r,p in stock if r=='crown'))
            assert m.bounds[0,1]+2.68==pytest.approx(.2)


def test_court():
    c = Counter(r for r,_ in builder('tongyeong')())
    assert c['base']==5 and c['ridge']==5
    assert c['bow']==304 and c['cheek']==c['crown']==152
    assert c['stave']==1216 and c['stud']==1824 and c['foot']==38
    assert c['kawara']==24*sum(round(x*4.5) for x in [11,9]*8+[7]*4+[35,11,33,9])
