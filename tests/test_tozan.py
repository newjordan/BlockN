from collections import Counter
import numpy as np
import pytest
from core.architecture import tozan
from core.architecture.timber_monuments import builder


def fitted(parts):
    shaft,box,bush,wheel,end,key = parts
    def points(m,axes):
        return set(map(tuple,m.vertices[:,axes].round(6)))
    return (points(shaft,[0,1]) <= points(bush,[0,1]) and
            len(points(box,[0,1]) & points(bush,[0,1]))==48 and
            points(shaft,[0,1]) <= points(wheel,[0,1]) and
            points(key,[1,2]) <= points(end,[1,2]) and
            np.allclose([shaft.bounds[1,2],box.bounds[1,2],bush.bounds[1,2],end.bounds[0,2]],
                        wheel.bounds[0,2]) and np.isclose(wheel.bounds[1,2],key.bounds[0,2]))


@pytest.mark.parametrize('index',range(6))
def test_damage(index):
    stock = [m for _,m in tozan.wheelset()]
    parts = stock[:1]+stock[-5:]
    assert fitted(parts)
    parts[index].apply_translation([.05,.05,.05])
    assert not fitted(parts)


@pytest.mark.parametrize('t',np.linspace(0,1,9))
def test_counterbalance(t):
    stock = list(tozan.line(t))
    cables = [m.extents[0] for r,m in stock if r=='haul']
    assert len(cables)==2 and sum(cables)==pytest.approx(tozan.LENGTH-4.8)
    rails = [m.bounds for r,m in stock if r=='track']
    wheels = [m for r,m in stock if r=='wheel']
    assert len(wheels)==8
    for m in wheels:
        assert 0<=m.bounds[0,1]+1e-10<.0011
        assert any(np.isclose(m.centroid[2],b[:,2].mean()) and
                   b[0,0]<m.bounds[0,0]<m.bounds[1,0]<b[1,0] for b in rails)


def test_castle():
    c = Counter(r for r,m in builder('tozan')())
    assert c['wheel']==c['bush']==c['key']==24
    assert c['shinbashira']==4 and c['tracksleeper']==288 and c['bent']==48
    assert c["stair"]==600
    assert c["haul"]==6 and c['sheave']==3 and c.total()>30000
