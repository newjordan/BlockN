import numpy as np
from core.architecture import kasuga
from core.architecture.timber_monuments import builder


def test_saddle_capture():
    parts = dict(kasuga.lantern())
    tie = next(m for r,m in kasuga.gallery(-2,2) if r=='nuki')
    def closed():
        if 'lock' not in parts:
            return False
        a,b = tie.bounds
        lock = parts['lock'].bounds
        lip = parts['hook'].vertices[:, :2]
        return (all(np.any(np.all(np.isclose(lip,[x,b[1]]),axis=1)) for x in (a[0],b[0]))
                and np.allclose(lock[:,0],[a[0],b[0]]) and np.isclose(lock[1,1],a[1])
                and np.isclose(parts['crown'].bounds[1,1],lip[:,1].min()))
    assert closed()
    parts['hook'].apply_translation([.08,0,0])
    assert not closed()
    parts['hook'].apply_translation([-.08,0,0])
    assert closed()
    del parts['lock']
    assert not closed()


def test_four_approaches():
    parts = [(r,m.bounds.copy()) for r,m in builder('kasuga')()]
    assert sum(r=='hook' for r,_ in parts)==156
    def clear():
        return all(not any(np.all(b[0]<[x+.9,2.1,-18+5*i]) and np.all(b[1]>[x-.9,.001,-35])
                           for _,b in parts) for i,x in enumerate([-25.5,-8.5,8.5,25.5]))
    assert clear()
    next(b for r,b in parts if r=='path')[:,1] += .4
    assert not clear()


def test_porch_bearing():
    parts = list(kasuga.porch())
    caps = [m.bounds.copy() for r,m in parts if r=='lintel']
    rails = [m for r,m in parts if r=='purlin' and abs(m.centroid[0])>1]
    def seated():
        return len(rails)==2 and all(np.isclose(m.bounds[0,1],b[1,1]) and
            m.bounds[0,2]<=b[0,2]<b[1,2]<=m.bounds[1,2] for m in rails for b in caps)
    assert seated()
    rails[0].apply_translation([0,.1,0])
    assert not seated()
