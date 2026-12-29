from collections import Counter
import numpy as np
import pytest
from core.architecture.aizu_kome import members, saddle
from core.architecture.timber_monuments import builder


def audit(parts):
    post, guard, head, low, high = parts
    def contact(point,*meshes):
        for m in meshes:
            assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    for x in (-.2,.2):
        for s in (-1,1):
            contact([x,4,.2*s],guard,post)
            contact([x,4.24,.2*s],guard,head)
            contact([x,4.8,.2*s],head,post)
            contact([x,4.8,.12*s],post,low)
            contact([x,5.04,.12*s],post,high)
            contact([x,4.92+.09*x,.12*s],low,high)


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_shift(part,axis):
    parts = [m for _,m in saddle()]
    audit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts)


def test_stock():
    parts = [m for _,m in saddle()]
    assert all(m.is_volume and m.body_count==1 and m.area_faces.min()>1e-8 for m in parts)
    gross = (.96**2-2*.28**2)*3.6+2.84**2*.24+2.6*1.72*.56+.4**2*.48+1.6*.24**2
    assert sum(m.volume for m in parts)==pytest.approx(gross)


def test_precinct():
    assert builder('aizu_kome') is members
    c = Counter(role for role,_ in members())
    assert c['guard']==c['stilt']==c['head']==c['darkkey']==c['lightkey']==175
    assert c['spire']==7 and c['mast']==72 and c['tread']==196
