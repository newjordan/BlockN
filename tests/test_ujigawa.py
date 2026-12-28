from collections import Counter
import numpy as np
import pytest
from core.architecture.ujigawa import drive, sieve
from core.architecture.timber_monuments import builder


def aligned(parts):
    shaft,wheel,roller,left,right,stop,keel,bearing = [m.bounds for m in parts]
    return np.allclose([
        shaft[1,0]-wheel[0,0],wheel[1,0]-roller[0,0],
        left[1,2]-roller[0,2],right[0,2]-roller[1,2],
        left[0,1]-stop[1,1],right[1,1]-keel[0,1],
        stop[0,2]-left[0,2],keel.mean(0)[2]-roller.mean(0)[2],
        bearing[0,1]+4.2,bearing.mean(0)[2],shaft.mean(0)[2],
        wheel.mean(0)[2],shaft.mean(0)[1]+3.35,wheel.mean(0)[1]+3.35,
        np.linalg.norm((roller-wheel).mean(0)[1:])-.32],0) and np.allclose(
            [left.mean(0)[0],right.mean(0)[0],stop.mean(0)[0],keel.mean(0)[0],
             roller.mean(0)[0],bearing.mean(0)[0]+.74],0)


@pytest.mark.parametrize('i',range(8))
@pytest.mark.parametrize('axis',np.eye(3))
def test_displacement(i,axis):
    p = [m for _,m in drive(.8)]
    assert aligned(p)
    p[i].apply_translation(axis*.02)
    assert not aligned(p)


def test_cycle():
    for a in np.linspace(0,2*np.pi,97):
        p = [m for _,m in drive(a)]
        assert aligned(p) and all(m.is_volume for m in p)
        roller = p[2].bounds
        assert roller[0,1] > p[5].bounds[1,1]
        assert roller[1,1] < p[6].bounds[0,1]
        assert np.isclose(np.linalg.norm(p[6].bounds.mean(0)[1:]+[.08,0]),2.4)


def test_linkage():
    for a in np.linspace(0,2*np.pi,13):
        stock = list(sieve(a))
        for i in (8,13,20,25):
            link = stock[i][1]
            assert link.is_volume and link.euler_number==-2
            for j in (i+1,i+3):
                pin = stock[j][1].bounds.mean(0)
                for m in (link,stock[j+1][1]):
                    r = np.linalg.norm((m.vertices-pin)[:,1:],axis=1)
                    assert np.isclose(r,.064).sum()==96
            assert np.isclose(stock[i+3][1].bounds.mean(0)[1],stock[6][1].bounds[1,1])


def test_exchange():
    c = Counter(r for r,_ in builder('ujigawa')())
    assert c['flywheel']==54 and c['pendant']==216 and c['pin']==432
    assert c['warp']==2484 and c['weft']==3834 and c['kawara']==15360
