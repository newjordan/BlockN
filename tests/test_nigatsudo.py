import numpy as np
from core.architecture import nigatsudo
from core.architecture.timber_monuments import builder


def test_locked_arm():
    parts = list(nigatsudo.bent())
    def locked():
        keys = [m.bounds for r,m in parts if r=='tusk']
        lips = [m.bounds for r,m in parts if r=='lip']
        forks = [m.bounds for r,m in parts if r=='fork']
        if len(keys)!=2 or len(lips)!=4 or len(forks)!=4:
            return False
        for i,key in enumerate(keys):
            lo,hi = lips[2*i:2*i+2]
            left,right = forks[2*i:2*i+2]
            if not (np.allclose(key[:,1],[lo[1,1],hi[0,1]]) and
                    np.allclose(key[:,2],lo[:,2]) and np.allclose(key[1,2],[left[0,2],right[0,2]]) and
                    key[0,0]<left[0,0]<right[1,0]<key[1,0]):
                return False
        return True
    assert locked()
    key = next(m for r,m in parts if r=='tusk')
    key.apply_translation([0,.02,0])
    assert not locked()
    key.apply_translation([0,-.02,0])
    assert locked()
    parts.remove(next(pair for pair in parts if pair[0]=='fork'))
    assert not locked()


def test_stage_bearing():
    parts = list(nigatsudo.balcony())
    def supported():
        sleepers = [m.bounds for r,m in parts if r=='sleeper']
        return len(sleepers)==11 and all(np.isclose(a[1],17.5) and np.isclose(b[1],17.82)
                                          for a,b in sleepers)
    assert supported()
    next(m for r,m in parts if r=='sleeper').apply_translation([0,.03,0])
    assert not supported()


def test_procession():
    parts = list(builder('nigatsudo')())
    assert sum(r=='tusk' for r,m in parts)==16
    assert sum(r=='torch' for r,m in parts)==10
    steps = np.array([m.bounds for r,m in parts if r=='tread'])
    # Long climbing roof stock spans many steps; check its clearance in
    # grade-relative coordinates rather than treating it as a vertical wall.
    for role,m in nigatsudo.ascent():
        if role in ('purlin','ridge'):
            assert np.min(m.vertices[:,1]-(57+m.vertices[:,2])/2)>2.38
    bounds = np.array([m.bounds for r,m in parts if r not in ('purlin','ridge')])
    def clear():
        if not np.allclose(steps[:,1,1],np.arange(1,101)*.18):
            return False
        lane = bounds[(bounds[:,0,0]<1)&(bounds[:,1,0]>-1)]
        for a,b in steps:
            if ((lane[:,0,1]<b[1]+2.2)&(lane[:,1,1]>b[1]+.001)&
                (lane[:,0,2]<b[2]-.001)&(lane[:,1,2]>a[2]+.001)).any():
                return False
        return True
    assert clear()
    steps[50,:,1] += .04
    assert not clear()
    steps[50,:,1] -= .04
    assert clear()
    bounds = np.vstack([bounds,[[[-1,10,-38],[1,12,-37]]]])
    assert not clear()
