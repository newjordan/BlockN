from collections import Counter
import numpy as np
import pytest
from core.architecture.dzong import corbel
from core.architecture.timber_monuments import builder


def fit(parts):
    for j,m in enumerate(parts[:3]):
        for y in (.3*j,.3*(j+1)):
            for s in (-1,1):
                for z in (-.4,-.24):
                    p = [s*.07*(1+.38*y),y,z]
                    if not np.isclose(m.vertices,p).all(1).any():
                        return False
                    pin = parts[3].vertices
                    edge = pin[np.isclose(pin[:,2],z)&(pin[:,0]*s>0)]
                    if len(edge)!=2:
                        return False
                    a,b = edge
                    if not np.allclose(a+(b-a)*(y-a[1])/(b[1]-a[1]),p):
                        return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('axis',np.eye(3))
def test_slipped_beak(i,axis):
    parts = [m for _,m in corbel()]
    assert fit(parts) and all(m.is_volume for m in parts)
    for j,m in enumerate(parts[:3]):
        assert m.volume==pytest.approx(.3*(.44*(1.34+.46*j-.0975)-.14*.16*(1+.38*(.3*j+.15))))
    parts[i].apply_translation(.06*axis)
    assert not fit(parts)


def test_courts():
    c = Counter(r for r,_ in builder('dzong')())
    assert c['pin']==c['nose']==c['middle']==c['heel']==c['panel']==2*(48+14+36+2*(18+10))
    assert c['shake']==128*(24+14+4*18)
    assert c['tread']==32 and c['pin']>250
