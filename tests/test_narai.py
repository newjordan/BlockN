from collections import Counter
import numpy as np
import pytest
from core.architecture.narai import lift
from core.architecture.timber_monuments import builder


def seated(parts,stop):
    key = parts[-1]
    underside = parts[15-stop].vertices[[0,1,4,5]]
    x,y,z = underside.T
    slope = np.polyfit(key.vertices[[2,6],0],key.vertices[[2,6],1],1)
    return (np.allclose(np.polyval(slope,x),y) and
            np.allclose(key.bounds[:,2],[z.min(),z.max()]) and
            np.allclose(key.bounds[:,0],[-1.1,1.1]) and
            all(np.allclose(m.bounds[[0,1],:][:,[0,2]],[[a,-.2],[a+.3,.2]]) and
                np.isclose(m.bounds[1,1],key.bounds[0,1])
                for m,a in [(parts[3],-.75),(parts[8],.45)]))


@pytest.mark.parametrize('stop',[0,1,2])
@pytest.mark.parametrize('index',[3,8,-1,'tooth'])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(stop,index,delta):
    parts = [m for r,m in lift(stop)]
    assert seated(parts,stop)
    parts[15-stop if index=='tooth' else index].apply_translation(delta)
    assert not seated(parts,stop)


def test_travel():
    with pytest.raises(ValueError):
        list(lift(.5))
    for t in np.linspace(0,2,65):
        parts = [m for r,m in lift(t,False)]
        assert all(np.all(abs(m.bounds[:,[0,2]])<=.45) for m in parts[10:])
        assert parts[10].bounds[1,1]==22+2*t
        assert sum(m.volume for m in parts[10:])==pytest.approx(.9**2*14-3*.9*.4*.32)
        assert sum(m.volume for m in parts[:10])==pytest.approx((1.5**2-.9**2)*17-.6*.4*.5)


def test_post_road():
    c = Counter(r for r,m in builder('narai')())
    assert c['drift']==c['ridge']==12 and c['tooth']==36
    assert c['bronze']==720 and c['kawara']==28512
