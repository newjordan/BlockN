from collections import Counter
from itertools import islice
import numpy as np
import pytest
from core.architecture.gassan import bent
from core.architecture.timber_monuments import builder


def seated(parts):
    fork,beam,key,tie = parts
    h = beam.bounds[0,1]
    def same(a,b):
        return np.allclose(a,b,rtol=0,atol=1e-9)
    if not same(fork.bounds[0,1],tie.bounds[1,1]) or not same(fork.bounds[1,1],h+.72):
        return False
    if not same(tie.bounds[:,[0,2]].mean(0),fork.bounds[:,[0,2]].mean(0)):
        return False
    for m,n in zip(parts,(16,8,8)):
        x,y,z = m.vertices.T
        bore = (y>h+.08)&(y<h+.69)&(abs(z)<.2)
        if bore.sum()!=n or not same(abs(z[bore]),.12):
            return False
        for side in (1,2):
            face = bore & ((y+.12*x<h+.4) if side==1 else (y+.12*x>h+.4))
            if face.sum()!=n//2 or not same(y[face]+side*.08*x[face],h+.04+.24*side):
                return False
    return same(beam.bounds[:,0],[-.32,.32]) and same(key.bounds[:,0],[-.94,.94])


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('direction',np.vstack((np.eye(3),-np.eye(3))))
def test_dislocation(index,direction):
    parts = [m for _,m in islice(bent(12,10),4)]
    assert seated(parts)
    parts[index].apply_translation(direction*.025)
    assert not seated(parts)


def test_release():
    parts = [m for _,m in islice(bent(6,5),4)]
    assert seated(parts)
    fork,beam,key,_ = parts
    assert fork.volume==pytest.approx((1.24*5.52-.64*.72)*.8-.6*.24**2)
    assert beam.volume==pytest.approx(.64*(4-.24**2))
    for d in np.linspace(0,1.56,53):
        x,y,z = (key.vertices+[-d,.12*d,0]).T
        # Affine margins on both planes: vertex bounds also cover the interior.
        assert min(y+.08*x)>=10.08-1e-10
        assert max(y+.16*x)<=10.32+1e-10
    assert max(x)<=fork.bounds[0,0]+1e-10


def test_precinct():
    counts = Counter(k for k,m in builder('gassan')())
    assert counts['fork']==counts['kusabi']==counts['mune']==36
    assert counts['tokyo']==216 and counts['lamp']==42 and counts['tread']==45
    assert counts['bark']+counts['cedar']==9792
