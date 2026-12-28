import numpy as np
from core.architecture.yakushi import mast, facade
from core.architecture.timber_monuments import builder


def test_drives_fill_opposed_jogs():
    parts = list(mast())
    def locked():
        keys = [m for role,m in parts if role=='drive']
        if len(keys)!=2:
            return False
        for i,key in enumerate(keys):
            lo,hi = key.bounds
            if lo[2]>-.6 or hi[2]<.6:
                return False
            for log,y in [(parts[i][1],lo[1]),(parts[i+1][1],hi[1])]:
                for x in (lo[0],hi[0]):
                    if not np.any(np.all(np.isclose(log.vertices,[x,y,.6]),axis=1)):
                        return False
        return True
    assert locked()
    assert np.isclose(sum(m.volume for _,m in parts),27*1.44+2*.42*.4*.28)
    parts[-1][1].apply_translation([0,0,.3])
    assert not locked()
    parts.pop()
    assert not locked()


def test_pentice_bearing():
    parts = list(facade(5.5,9))
    posts = [m for k,m in parts if k=='veranda']
    shoes = [m for k,m in parts if k=='shoe']
    plate = next(m for k,m in parts if k=='plate')
    def borne():
        return len(shoes)==len(posts)==6 and all(
            np.isclose(p.bounds[1,1],s.bounds[0,1]) and
            np.isclose(s.bounds[1,1],plate.bounds[0,1]) and
            np.allclose(p.centroid[[0,2]],s.centroid[[0,2]]) for p,s in zip(posts,shoes))
    assert borne()
    shoes[1].apply_translation([0,.1,0])
    assert not borne()
    shoes.pop()
    assert not borne()


def test_twin_wells():
    stock = [(k,m.bounds) for k,m in builder('yakushi')()]
    assert len(stock)>20000 and sum(k=='kurin' for k,b in stock)==18
    assert sum(k=='drive' for k,b in stock)==4
    def clear():
        return not any(k in ('joist','board') and np.all(lo<[x+.6,28,.6]) and
                       np.all(hi>[x-.6,1,-.6]) for k,(lo,hi) in stock for x in (-16,16))
    assert clear()
    stock.append(('joist',np.array([[12,8,-.1],[20,8.6,.1]])))
    assert not clear()
