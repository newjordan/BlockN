import numpy as np
from core.architecture.shiosai import joint, members, turntable, N


def engaged(p):
    if 'tusk' not in p:
        return False
    k = p['tusk'].vertices
    n = p['nose'].vertices[[1,3,5,7]]
    return (np.allclose(k[::2,2],-8.32-(k[::2,1]+.62)/6)
            and np.allclose(k[1::2,2],p['tongue'].bounds[0,2])
            and np.allclose(n[:,2],-8.32-(n[:,1]+.62)/6)
            and np.allclose(k[[2,6]],n[[1,3]]))


def test_tusk():
    p = dict(joint())
    assert all(m.is_volume for m in p.values()) and engaged(p)
    p['tusk'].apply_translation([0,.05,0])
    assert not engaged(p)
    del p['tusk']
    assert not engaged(p)


def rolling(d):
    return len(d)==2*N and all(np.allclose(b[:,1],[-1.32,-.88]) for b in d)


def test_turn():
    def pose(a):
        return [(r,m) for r,m in turntable(a) if r in ('roller','rib','tusk')]
    p,q = pose(0),pose(.73)
    rollers = [m.bounds.copy() for r,m in p if r=='roller']
    assert rolling(rollers) and not rolling(rollers[:-1])
    rollers[0][:,1] -= .04
    assert not rolling(rollers)
    for (r,m),(_,n) in zip(p,q):
        assert np.allclose(m.vertices,n.vertices)==(r=='roller')


def clear(parts):
    return min(20+m.bounds[0,2] for r,m in parts if r=='bridge')>9.04


def test_procession():
    p = [(r,m) for r,m in members() if r in ('bridge','barrel','tusk','board')]
    assert sum(r=='barrel' for r,m in p)==2 and sum(r=='tusk' for r,m in p)==N
    for r,m in p:
        if r=='board':
            assert np.linalg.norm(m.vertices[:,[0,2]]+[0,20],axis=1).max()<9.04
    assert clear(p)
    next(m for r,m in p if r=='bridge').apply_translation([0,0,-.1])
    assert not clear(p)
