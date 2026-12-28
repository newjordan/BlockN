from collections import Counter
import numpy as np
import pytest
from core.architecture.toraja import X,Z,crib,height
from core.architecture.timber_monuments import builder


def registered(cross,rail,key):
    for p in key.vertices:
        m = cross if p[1]<3.3 else rail
        if not np.isclose(m.vertices,p).all(1).any():
            return False
        if not np.isclose(m.vertices,[p[0],3.3,p[2]]).all(1).any():
            return False
    return True


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('i',range(3))
def test_crib_damage(axis,part,i):
    parts = list(crib())
    for j,z in enumerate(Z):
        joint = [[m for role,m in parts if role==r][n].copy() for r,n in
                 [('cross',j),('long',i),('lock',5*i+j)]]
        assert registered(*joint)
        assert np.allclose(joint[2].centroid,[X[i],3.3,z])
        joint[part].apply_translation(.05*axis)
        assert not registered(*joint)


def test_court():
    assert sum(m.volume for r,m in crib() if r in ('cross','long','lock'))==pytest.approx(
        (5*10+3*18)*.36-15*.6**3)
    assert height(0,14)==23 and height(0,0)==14
    c = Counter(r for r,m in builder('toraja')())
    assert c['lock']==c['pile']==90
    assert c['reed']+c['straw']==20160
    assert c['rafter']==324 and c['mast']==12
