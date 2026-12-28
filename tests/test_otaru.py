from collections import Counter
from math import pi, sin, cos, tan
import numpy as np
import pytest
from core.architecture.otaru import drum
from core.architecture.timber_monuments import builder


def seated(parts):
    shaft = parts[0]
    if not np.allclose(shaft.bounds[:,1],[0,2]):
        return False
    for i in range(8):
        a = i*pi/4
        normal = [sin(a),0,cos(a)]
        if not np.isclose(max(shaft.vertices@normal),.32):
            return False
        key,stave = parts[1+4*i+(i+1)//2:][:2]
        for m in (key,stave):
            v = m.vertices
            r = v@normal
            if not np.allclose(abs(v@[cos(a),0,-sin(a)]),r*tan(pi/8)):
                return False
            if not np.allclose(m.bounds[:,1],[.2,1.8]):
                return False
            if np.isclose(r,.36+.08*v[:,1]).sum()!=4:
                return False
    return True


@pytest.mark.parametrize('index',[i for i,(role,_) in enumerate(drum()) if role in ('kusabi','stave','axle')])
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in drum()]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_octagon():
    stock = list(drum())
    assert all(m.is_volume for _,m in stock)
    volume = sum(m.volume for role,m in stock if role in ('kusabi','stave','axle'))
    assert np.isclose(volume,8*tan(pi/8)*(.75**2*1.6+.32**2*.4))
    for i,m in enumerate(m for role,m in stock if role=='kusabi'):
        r = m.vertices@[sin(i*pi/4),0,cos(i*pi/4)]
        for lift in np.linspace(0,1.6,41):
            assert np.isclose(min(.36+.08*(m.vertices[:,1]+lift)-r),.08*lift)


def test_station():
    c = Counter(role for role,_ in builder('otaru')())
    assert c['stave']==48 and c['sweep']==24 and c['lip']==96
    assert c['cord']==5040 and c['rod']==72 and c['tread']==72
    assert c['kawara']==17280 and c['nuki']==27
