from collections import Counter
import numpy as np
import pytest
from core.architecture.terengganu import lock
from core.architecture.timber_monuments import builder


def seated(parts):
    spine, *arms = parts
    for sign,arm in zip((-1,1),arms):
        for x,width in ((.12,.28),(.6,.16)):
            for y in (3.4,3.9):
                for z in (-width,width):
                    for m in (spine,arm):
                        if not np.any(np.linalg.norm(m.vertices-[sign*x,y,z],axis=1)<1e-8):
                            return False
    return True


@pytest.mark.parametrize('i', range(3))
@pytest.mark.parametrize('d', np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in lock()]
    assert seated(parts)
    parts[i].apply_translation(.02*d)
    assert not seated(parts)


def test_pockets():
    spine,west,east = [m for _,m in lock()]
    assert all(m.is_volume for m in (spine,west,east))
    assert spine.volume == pytest.approx(4*1.2*.9-2*.48*.44*.5)
    assert west.volume == pytest.approx(east.volume)
    assert spine.volume+2*east.volume == pytest.approx(4*1.2*.9+2*5.4*.32*.5)
    for arm in (west,east):
        for lift in np.linspace(0,.5,51):
            inside = arm.vertices[abs(arm.vertices[:,0])<=.6]
            assert np.all(inside[:,1]+lift>=3.4)
            assert np.all(abs(inside[:,2])<=.31-.25*abs(inside[:,0])+1e-9)


def test_palace():
    c = Counter(r for r,_ in builder('terengganu')())
    assert c['west']==c['east']==c['spine']==58
    assert c['ridge']==7 and c['tread']==140 and c['stilt']==174
    assert c['rafter']==9280 and c['ochre']+c['clay']==18560
