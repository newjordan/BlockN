import numpy as np
import pytest

from core.architecture.sanjusangendo import members


@pytest.fixture(scope='module')
def parts():
    stock = {}
    for role, mesh in members():
        stock.setdefault(role, []).append(mesh.bounds)
    return {r: np.array(v) for r,v in stock.items()}


def test_toshiya(parts):
    def clear(stock):
        a,b = stock.transpose(1,0,2)
        return not (np.minimum(b,[60,4,-8.5])-np.maximum(a,[-60,1.2,-11.5])>1e-7).all(1).any()
    stock = np.concatenate(list(parts.values()))
    assert clear(stock)
    assert not clear(np.vstack([stock,[[[10,1,-10],[11,2,-9]]]]))
    lane = parts['board'][parts['board'][:,1,2]<-8.39]
    assert np.allclose(lane[:,0,2],np.arange(8)*.4-11.6)
    assert np.allclose(lane[:, :, 0],[-60,60])
    assert len(parts['gilt']) == 960


def test_load_paths(parts):
    for top,base,n in [('king','nuki',1),('barge','hijiki',2),('gable','barge',1),
                       ('column','board',1),('gilt','lotus',1),('lotus','dais',1)]:
        def supported(stock):
            a,b = stock.transpose(1,0,2)
            for lo,hi in parts[top]:
                lap = np.minimum(b,hi)-np.maximum(a,lo)
                if ((abs(b[:,1]-lo[1])<1e-6)&(lap[:,::2]>.01).all(1)).sum()<n:
                    return False
            return True
        assert supported(parts[base]),base
        assert not supported(parts[base][parts[base][:,0,2]>1]),base


def test_five_scarf_lines(parts):
    def intact(halves,keys):
        for z in (-8.32,-4,0,4,8.32):
            def row(stock):
                return stock[np.isclose(stock[:,:,2].mean(1),z)]
            line = row(halves)
            if len(line)!=66 or len(row(keys))!=33:
                return False
            seams = np.arange(-16,17)*3.6
            if not np.allclose(row(keys)[:,:,0].mean(1),seams):
                return False
            if not np.allclose(line[::2,:,0],seams[:,None]+[-1.8,.65]):
                return False
            if not np.allclose(line[1::2,:,0],seams[:,None]+[-.65,1.8]):
                return False
        return True
    beams,keys = parts['kanawa'],parts['komisen']
    assert intact(beams,keys)
    assert not intact(beams[1:],keys)
    assert not intact(beams,keys[:-1])
