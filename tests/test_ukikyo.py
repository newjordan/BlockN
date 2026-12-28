import numpy as np
from core.architecture import ukikyo as u
from core.architecture.timber_monuments import builder


def test_radial_lap():
    parts = dict(u.saddle())
    def seated():
        for role in ('spoke','head'):
            if role not in parts:
                return False
            v = parts[role].vertices
            lip = v[np.isclose(v[:,1],.24)][:,[0,2]]
            if len(lip)!=4 or not np.allclose(abs(lip-[3.7,0]),.16):
                return False
        return True
    assert seated()
    parts['head'].apply_translation([.09,0,0])
    assert not seated()
    del parts['head']
    assert not seated()


def test_screw_seams_and_doors():
    edges = []
    for i in range(200):
        deck = [m.vertices for role,m in u.sector(i) if role=='ramp']
        edges.append(np.array(deck)[:,u._V==1,:])
    def connected():
        if len(edges)!=200:
            return False
        v = np.array(edges)
        a,b = v[:-1,:,1::2],v[1:,:,::2]
        return (np.allclose(a[:,:,:,:2],b[:,:,:,:2]) and np.allclose(a[:,:,:,2],-b[:,:,:,2])
                and np.allclose(v[0,:,:,1],2) and np.allclose(v[-1,:,:,1],14))
    assert connected()
    edges[85][:,:,1] += .1
    assert not connected()
    edges.pop(85)
    assert not connected()


def test_library_suspension_and_access():
    parts = [(r,m.bounds.copy()) for r,m in builder('ukikyo')()]
    assert len(parts)>18000
    assert sum(r=='spoke' for r,_ in parts)==50
    ties = [b for r,b in parts if r=='clasp']
    def hung():
        return len(ties)==20 and all(np.isclose(b[1,1],12.6) or np.isclose(b[0,1],23) for b in ties)
    assert hung()
    ties[0][:,1] -= .1
    assert not hung()
    def clear():
        return not any(np.all(a<[23,17,1]) and np.all(b>[-23,14.001,-1]) for _,(a,b) in parts)
    assert clear()
    next(b for r,b in parts if r=='pier')[:,2] += 8
    assert not clear()
