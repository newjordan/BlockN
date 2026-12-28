import numpy as np
from core.architecture import matsuyama as castle
from core.architecture.timber_monuments import builder


def test_butterfly_seats_in_both_knees():
    low,high,key,*_ = [m for _,m in castle.elbow()]
    def fitted():
        if key is None or not np.allclose(key.bounds[:,2],[-.27,.27]):
            return False
        for m in (low,high):
            lip = m.vertices[(m.vertices[:,1]>3.8)&(m.vertices[:,1]<4.2)&(m.vertices[:,2]>0),:2]
            if len(lip)!=4 or not all(np.any(np.all(np.isclose(key.vertices[:,:2],p),axis=1)) for p in lip):
                return False
        return True
    assert fitted()
    key.apply_translation([.04,0,0])
    assert not fitted()
    key = None
    assert not fitted()


def test_stair_grade():
    treads = [m.bounds.copy() for r,m in castle.flight(9.6) if r=='tread']
    def climbs():
        return len(treads)==48 and all(np.allclose(b[1],[2+4*(i//6)+.4*(i%6),9.8+.2*i,2.5])
            and np.isclose(b[1,0]-b[0,0],.4) for i,b in enumerate(treads))
    assert climbs()
    treads[18][:,1] += .2
    assert not climbs()
    treads.pop(18)
    assert not climbs()


def test_gate_passages():
    parts = [(r,m.bounds.copy()) for r,m in builder('matsuyama')()]
    assert len(parts)>10000
    assert sum(r=='butterfly' for r,_ in parts)==32
    def open_gate(k):
        x,y = k*44,k*9.6
        return not any(np.all(a<[x+5,y+3,1.8]) and np.all(b>[x-5,y+.001,-1.8]) for _,(a,b) in parts)
    assert all(open_gate(k) for k in range(3))
    next(b for r,b in parts if r=='deck' and abs(b[0,2])<.3)[:,1] -= 3
    assert not open_gate(0)
