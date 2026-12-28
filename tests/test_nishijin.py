import numpy as np
import pytest
from core.architecture import nishijin as n
from core.architecture.timber_monuments import builder


def test_frame():
    stock = list(n.harness())
    keys = [m for r,m in stock if r=='cotter']
    rails = [m for r,m in stock if r=='shaft']
    assert all(m.is_volume and m.euler_number==-2 for r,m in stock if r!='cotter')
    def captured():
        return len(keys)==4 and all(
            np.isclose(abs(k.centroid[0])-.02,.93) and
            k.bounds[0,1]<rail.bounds[0,1]<rail.bounds[1,1]<k.bounds[1,1] and
            all(np.isclose(rail.vertices[:,[0,2]],v[[0,2]]).all(1).any() for v in k.vertices)
            for k,rail in zip(keys,[rails[0]]*2+[rails[1]]*2))
    assert captured()
    keys[1].apply_translation([0,.15,0])
    assert not captured()
    keys.pop(1)
    assert not captured()


@pytest.mark.parametrize('pick',[-1,1])
def test_shed(pick):
    stock = list(n.loom(pick))
    def get(role):
        return [m for r,m in stock if r==role]
    def clear():
        for side,role in [(-1,'indigo'),(1,'silk')]:
            for strand in get(role)[::2]:
                low,high = strand.section([0,0,1],[0,0,-.65]).bounds[:,1]
                if (low<=1.5 if side*pick>0 else high>=1.4):
                    return False
        return True
    assert len(get('heddle'))==48 and clear()
    get('silk')[0].apply_translation([0,-.09*pick,0])
    assert not clear()
    def tied():
        for p,t in zip(get('pedal'),get('tieup')):
            z = t.centroid[2]
            mid = p.section([0,0,1],[0,0,z]).bounds[:,1].mean()
            if not np.isclose(mid,t.bounds[0,1]):
                return False
        return True
    assert tied()
    get('pedal')[0].apply_translation([0,.05,0])
    assert not tied()


def test_palace():
    assert sum(r=='cotter' for r,m in builder('nishijin')())==120
