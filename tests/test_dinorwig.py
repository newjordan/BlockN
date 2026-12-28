from collections import Counter
import numpy as np
import pytest
from core.architecture.dinorwig import cradle
from core.architecture.timber_monuments import builder


def inspect(parts,t):
    c,s = np.cos(t),np.sin(t)
    for i,x in [(0,-1.6),(4,1.6)]:
        bed,sole,beam,key = parts[i:i+4]
        assert np.allclose(bed.bounds.mean(0),[x,-2.3,0])
        assert 0<=sole.bounds[0,1]-bed.bounds[1,1]+1e-10<.0003
        def local(m):
            return (m.vertices-[x,0,-2*t])@[[1,0,0],[0,c,-s],[0,s,c]]
        arc = local(sole)
        arc = arc[arc[:,1]<-1]
        assert len(arc)==130 and np.allclose(abs(arc[:,0]),.42)
        assert np.allclose(np.linalg.norm(arc[:,1:],axis=1),2)
        for m,center in [(beam,.3),(key,.72)]:
            v = local(m)
            assert np.allclose(v.min(0)+v.max(0),[0,2*center,0])


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(part,delta):
    parts = [m for _,m in cradle(.22)]
    inspect(parts,.22)
    parts[part].apply_translation(delta)
    with pytest.raises(AssertionError):
        inspect(parts,.22)


def test_roll_and_fill():
    for t in np.linspace(-.36,.36,49):
        parts = [m for _,m in cradle(t)]
        inspect(parts,t)
    bed,sole,beam,key = parts[:4]
    assert all(m.is_volume for m in parts)
    area = np.trapezoid(np.sqrt(4-np.linspace(-1.6,1.6,65)**2),dx=.05)
    assert sole.volume==pytest.approx(.84*(area+.8*1.1-.3*.24))
    assert beam.volume==pytest.approx(.6*(8*1.1-.84*.8))
    assert key.volume==pytest.approx(1.78*.3*.24)


def test_exchange():
    c = Counter(r for r,_ in builder('dinorwig')())
    assert c['hashira']==256 and c['kusabi']==512
    assert c['sector']==c['rail']==c['key']==4 and c['slate']==36
    assert c['kawara']==41472 and c['rafter']==1152
