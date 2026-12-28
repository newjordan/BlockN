import numpy as np
from core.architecture import nikko as n
from core.architecture.timber_monuments import builder


def test_crosskey():
    journal,stub,left,right,key = [m for _,m in n.shoe()]
    assert all(m.is_volume for m in (journal,stub,left,right,key))
    def seated():
        if key is None:
            return False
        for m in (stub,left,right):
            rim = m.vertices[np.abs(m.vertices[:,2])<.1]
            if not np.allclose([rim.min(0)[1:],rim.max(0)[1:]],key.bounds[:,1:]):
                return False
            if not key.bounds[0,0]<rim[:,0].min()<rim[:,0].max()<key.bounds[1,0]:
                return False
        return True
    assert seated()
    key.apply_translation([.16,0,0])
    assert not seated()
    key = None
    assert not seated()


def test_rotary_clearance():
    for angle in (0,.27):
        parts = list(n.portals(angle))
        assert sum(r=='folio' for r,_ in parts)==672
        def clear():
            for role,m in parts:
                if role in ('transom','standard'):
                    continue
                x,_,z = m.vertices.T
                if np.max(np.hypot(abs(x)-2.7,z))>1.51:
                    return False
            return True
        assert clear()
        next(m for r,m in parts if r=='wheel').apply_translation([0,0,.2])
        assert not clear()


def test_procession():
    parts = [(r,m.bounds.copy()) for r,m in builder('nikko')()]
    steps = [b for r,b in parts if r=='step']
    def continuous():
        return len(steps)==80 and np.allclose([b[1,1] for b in steps],np.arange(1,81)*.2)
    assert continuous()
    steps[42][:,1] -= .12
    assert not continuous()
    assert not any(np.all(b[1]>[-1,8.001,-13]) and np.all(b[0]<[1,10.2,13]) for _,b in parts)
