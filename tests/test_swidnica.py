from collections import Counter
import numpy as np
import pytest
from core.architecture.swidnica import suspension
from core.architecture.timber_monuments import builder


def seated(parts):
    for s,(lap,queen,pin,key) in zip((-1,1),(parts[:4],parts[4:])):
        if not np.allclose([m.bounds.mean(0) for m in (lap,queen,pin,key)],
                [[4.4*s,20.5,0],[4*s,(19.72+30-.9*3.62)/2,0],
                 [4*s,20.5,0],[.0568*s,20.5,0]]):
            return False
        x,y,z = key.vertices.T
        seam = abs(x)<.3
        if not np.allclose(x[seam],.24*z[seam]):
            return False
        x,y,z = queen.vertices.T
        if not np.allclose(y[y>25],30-.9*abs(x[y>25])):
            return False
    return True


@pytest.mark.parametrize('index', range(8))
@pytest.mark.parametrize('shift', .02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,shift):
    parts = [m for _,m in suspension()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_stock_balance():
    parts = [m for _,m in suspension()]
    for lap,queen,pin,key in (parts[:4],parts[4:]):
        mortise = .44*.34
        bore = .18*.36
        assert lap.volume == pytest.approx(10.4*.8-mortise-bore*(.8-.34)-.64*.18*.8)
        assert queen.volume == pytest.approx(.76*.8*5.4+1.28*mortise-bore*.34)
        assert pin.volume == pytest.approx(bore*1.26)
        assert key.volume == pytest.approx(.32*.36*1.72)
    parts[3].vertices[:,2] *= -1
    assert not seated(parts)


def test_cross():
    c = Counter(r for r,_ in builder('swidnica')())
    assert c['lap']==c['queen']==c['pin']==56
    assert c['wine']==c['blue']==384
    assert c['kawara']==26400 and c['copper']==3072
    assert c['ledger']==384 and c['post']==108
