from collections import Counter
from math import pi, sin
import numpy as np
import pytest
from core.architecture.salzburg_musik import rib
from core.architecture.timber_monuments import builder


def check(parts):
    arches = [m for r,m in parts if r=='arch']
    assert len(arches)==16 and len(parts)==46
    assert np.allclose(arches[0].bounds[0,1],10)
    for i in range(15):
        left,right = arches[i:i+2]
        a,b = [m for _,m in parts[3*i+2:3*i+4]]
        def shared(m,n):
            return sum(np.min(np.linalg.norm(n.vertices-v,axis=1))<1e-8 for v in m.vertices)
        assert shared(left,right)==16
        assert shared(a,b)==4
        assert shared(a,left)==4 and shared(b,right)==4
    assert sum(m.volume for _,m in parts)==pytest.approx(8*24*sin(pi/16)*.64)


@pytest.mark.parametrize('index',range(46))
def test_damage(index):
    parts = list(rib())
    check(parts)
    parts[index][1].apply_translation([.025,-.04,.055])
    with pytest.raises(AssertionError):
        check(parts)


def test_basilica():
    c = Counter(r for r,_ in builder('salzburg_musik')())
    assert c['arch']==400 and c['lock']==c['draw']==375
    assert c['spire']==5 and c['mast']==90 and c['purlin']==17
    assert c['kawara']==80*296+60*248
