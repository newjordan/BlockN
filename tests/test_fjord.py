from collections import Counter
import numpy as np
import pytest
from core.architecture import fjord
from core.architecture.timber_monuments import builder


def locked(parts):
    a,b,key = parts
    low,high = key.vertices.reshape(4,2,3).transpose(1,0,2)
    for blade in (a,b):
        for z in (0,blade.bounds[1,2] if blade is a else blade.bounds[0,2]):
            corners = low+(high-low)*(z-low[0,2])/(high[0,2]-low[0,2])
            for point in corners:
                if not np.any(np.all(np.isclose(blade.vertices,point),axis=1)):
                    return False
    return True


@pytest.mark.parametrize('piece',range(3))
@pytest.mark.parametrize('delta',np.eye(3)*.04)
def test_drift_damage(piece,delta):
    parts = [m for _,m in fjord.crossing()]
    assert locked(parts)
    parts[piece].apply_translation(delta)
    assert not locked(parts)


def test_lap_shoulders_and_seats():
    a,b,key = [m for _,m in fjord.crossing()]
    for blade,s in ((a,1),(b,-1)):
        assert blade.is_volume and blade.euler_number==0
        x,y,z = blade.vertices.T
        assert y.min()==pytest.approx(4) and max(y+s*x)==pytest.approx(12)
        # Opposite half-depth recesses share the four shoulder corners.
        for u in (-.22,.22):
            for v in (-.22,.22):
                assert np.any(np.all(np.isclose(blade.vertices,[u-v,8+u+v,0]),axis=1))
        assert not np.any((abs(y-8+s*x)<.4399)&(z*s<0))
    assert key.is_volume


def test_precinct():
    stock = list(builder('fjord')())
    c = Counter(role for role,_ in stock)
    assert c['bronze']==6 and c['mast']==60
    assert c['drift']==c['rising']==c['falling']==c['transom']==15
    assert c['raker']==c['pile']==30 and c['spar']==90
    for role in ('drift','transom'):
        assert sorted(round(m.bounds[:,2].mean(),5) for r,m in stock if r==role)==list(range(-61,-18,3))
