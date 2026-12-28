import numpy as np
from core.architecture import daisho
from core.architecture.timber_monuments import builder


def test_sloping_mortises():
    for side in (-1,1):
        stock = dict(daisho.bent(0,side))
        def fitted():
            if 'sashihijiki' not in stock:
                return False
            v = stock['sashihijiki'].vertices.copy()
            bore = stock['hashira'].vertices[[4,5,6,7,12,13,14,15]].copy()
            for points in (v,bore):
                points[:,1] -= side*.5*points[:,2]
            return (np.allclose(v[:,:2].min(0),bore[:,:2].min(0)) and
                    np.allclose(v[:,:2].max(0),bore[:,:2].max(0)) and
                    v[:,2].min()<bore[:,2].min()<bore[:,2].max()<v[:,2].max())
        assert fitted()
        stock['sashihijiki'].apply_translation([0,0,.25])
        assert not fitted()
        del stock['sashihijiki']
        assert not fitted()


def test_ramp():
    boards = np.stack([m.bounds for r,m in daisho.ramp() if r=='board'])
    def continuous():
        return (np.allclose(boards[:-1,1,1:],boards[1:,0,1:]+[.12,0]) and
                np.allclose(boards[-1,1,1:],[9.62,-12]))
    assert continuous()
    boards[43,:,1] += .1
    assert not continuous()


def test_fork_seating():
    forks,beams = [],[]
    count = 0
    for role,m in builder('daisho')():
        count += 1
        if role=='fork':
            forks.append(m.vertices.copy())
        if role=='keta':
            beams.append(m.bounds)
    assert count>10000
    def seated():
        if len(forks)!=12 or len(beams)!=2:
            return False
        for v in forks:
            a,b = min(beams,key=lambda pair:abs(pair[0,2]-v[:,2].mean()))
            seat = v[np.isclose(v[:,1],a[1]),2]
            if len(seat)!=4 or not np.allclose([seat.min(),seat.max()],[a[2],b[2]]):
                return False
        return True
    assert seated()
    forks[4][:,2] += .1
    assert not seated()
