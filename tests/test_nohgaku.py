import numpy as np
import pytest
from core.architecture.nohgaku import members


@pytest.fixture(scope='module')
def parts():
    stock = {}
    for role, mesh in members():
        stock.setdefault(role, []).append(mesh.bounds)
    return {r: np.array(v) for r,v in stock.items()}


def test_bearings(parts):
    for top,base,n in [('beam','hijiki',2),('king','beam',1),('pier','shoe',1),
                       ('bearer','pier',3),('capbeam','stilt',2),('walk','stringer',3),
                       ('tier','joist',7),('joist','stud',1),('mat','tier',1)]:
        def supported(stock):
            a,b = stock.transpose(1,0,2)
            for lo,hi in parts[top]:
                overlap = np.minimum(b,hi)-np.maximum(a,lo)
                if ((abs(b[:,1]-lo[1])<1e-6)&(overlap[:,::2]>.01).all(1)).sum()<n:
                    return False
            return True
        assert supported(parts[base]), base
        assert not supported(parts[base][:len(parts[base])//2]), base


def test_diagonal_entrance(parts):
    def connected(stock):
        edges = np.linspace(-21.6,-3.6,73)
        line = stock[stock[:,0,0].argsort()]
        return (len(line)==72 and np.allclose(line[:,0,0],edges[:-1]) and
                np.allclose(line[:,1,0],edges[1:]) and np.allclose(line[:,1,1],1.25) and
                np.allclose(line[:,:,2].mean(1),4.8-(line[:,:,0].mean(1)+3.6)/3))
    assert connected(parts['walk'])
    assert not connected(np.delete(parts['walk'],37,axis=0))
    assert np.allclose(parts['board'][0,0,0],-3.6)
    assert len(parts['kusabi']) == 36


def test_playing_square(parts):
    def clear(stock):
        a,b = stock.transpose(1,0,2)
        return not (np.minimum(b,[2.8,4.5,2.8])-np.maximum(a,[-2.8,1.25,-2.8])>1e-7).all(1).any()
    stock = np.concatenate(list(parts.values()))
    assert clear(stock)
    assert not clear(np.vstack([stock,[[[0,1,0],[1,3,1]]]]))
    assert len(parts['mat']) == 15*12*2*6
