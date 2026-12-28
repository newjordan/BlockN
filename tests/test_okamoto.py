from collections import Counter
from math import cos, sin, pi
import numpy as np
import pytest
from core.architecture.okamoto import linkage
from core.architecture.timber_monuments import builder


def seated(parts):
    head,frame,left,p,q,right,r,s = parts
    for rail,link,pin in [(head,left,p),(frame,left,q),(head,right,r),(frame,right,s)]:
        c = pin.bounds.mean(0)
        if not np.isclose(c[2],.165):
            return False
        for stock,z in ((rail,.33),(link,0)):
            d = np.linalg.norm(stock.vertices[:,:2]-c[:2],axis=1)
            if np.isclose(d,.164).sum()!=64 or not np.isclose(stock.centroid[2],z):
                return False
    return True


@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in linkage(.32)]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_four_bar():
    for a in np.linspace(-.43,.43,45):
        parts = [m for _,m in linkage(a)]
        assert seated(parts) and all(m.is_volume for m in parts)
        head,frame,left,p,q,right,r,s = parts
        assert np.allclose(frame.centroid-head.centroid,[2.5*sin(a),-2.5*cos(a),0])
        for stock,length in [(head,2.9),(frame,2.9),(left,2.5),(right,2.5)]:
            assert stock.euler_number==-2
            assert stock.volume==pytest.approx(.3*((length+.58)*.58-32*.164**2*sin(pi/16)))
        assert left.bounds[1,2]<head.bounds[0,2]
        assert max(np.linalg.norm(p.vertices[:,:2]-p.centroid[:2],axis=1))<.164*cos(pi/32)
        assert abs(frame.centroid[0])+1.74<3.09


def test_village():
    c = Counter(k for k,_ in builder('okamoto')())
    assert c['link']==36 and c['pin']==72 and c['pulp']==9
    assert c['bamboo']==900 and c['rack']==56 and c['kawara']==15840
