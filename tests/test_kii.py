from collections import Counter
import numpy as np
import pytest
from core.architecture.kii import fork, flight
from core.architecture.timber_monuments import builder


def seated(parts):
    for m,w in zip(parts,(.36,.16,.52)):
        x,y,z = m.vertices.T
        hole = (abs(z+3)<.12)&(y>-.45)&(y<-.08)
        if not (hole.sum()>=8 and np.allclose(abs(z[hole]+3),.09)
                and np.allclose([min(x[hole]),max(x[hole])],[-w,w])
                and np.all(np.isclose(y[hole],-.34)|np.isclose(y[hole],-.18+.08*x[hole]))):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(3))
def test_shift(axis,index):
    parts = [m for _,m in fork()]
    assert seated(parts)
    parts[index].apply_translation(axis*.02)
    assert not seated(parts)


def test_draw():
    post,arm,pin = [m for _,m in fork()]
    assert post.volume == pytest.approx(5*.72*.8-.32*.54*.8-.4*.16*.18)
    assert arm.volume == pytest.approx(.32*(.54*4.65-.16*.18))
    for d in np.linspace(0,.9,46):
        x,y,z = (pin.vertices+[d,0,0]).T
        assert min(y)>=-.34 and max(y-.08*x)<=-.18+1e-9
    assert min(x)>.36


def test_helix():
    heights = []
    for i in range(25):
        h = 2+.25*(i-(i+5)//6)
        heights.extend(m.bounds[1,1] for role,m in flight(i,h) if role=='tread')
    assert np.allclose(np.diff(heights[:49]),[0,0]+[.125]*10+([0,0]+[.125]*10)*3)
    assert heights[-1]-heights[0]==5


def test_headland():
    c = Counter(r for r,m in builder('kii')())
    assert c['arm']==c['fork']==c['drift']==56
    assert c['tread']==672 and c['kawara']==14976 and c['mast']==3
