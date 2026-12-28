import numpy as np
from core.architecture import sanbutsu
from core.architecture.timber_monuments import builder


def test_socket_and_level_bearing():
    (_,brace),(_,lower),(_,upper),(_,back),(_,beam) = sanbutsu.bent(1)
    def seated():
        for x in lower.bounds[:,0]:
            for y in (lower.bounds[1,1],upper.bounds[0,1]):
                for z in (lower.bounds[0,2],back.bounds[0,2]):
                    if not np.any(np.all(np.isclose(brace.vertices,[x,y,z]),axis=1)):
                        return False
        head = brace.vertices[np.isclose(brace.vertices[:,1],beam.bounds[0,1])]
        return len(head)==4 and np.all(head>=beam.bounds[0]) and np.all(head<=beam.bounds[1])
    assert seated()
    brace.apply_translation([0,0,-.2])
    assert not seated()
    brace.apply_translation([0,0,.2])
    assert seated()
    beam.apply_translation([0,.1,0])
    assert not seated()


def test_suspended_transoms():
    parts = list(sanbutsu.gallery())
    def supported():
        shoes = [m.bounds for r,m in parts if r=='shoe']
        for role,m in parts:
            if role=='transom':
                lo,hi = m.bounds
                if sum(np.isclose(b[1,1],lo[1]) and b[0,0]<=lo[0]<hi[0]<=b[1,0]
                       and lo[2]<b[:,2].mean()<hi[2] for b in shoes)!=2:
                    return False
        return True
    assert supported()
    parts.remove(next(p for p in parts if p[0]=='shoe'))
    assert not supported()


def test_pilgrim_route():
    parts = [(r,m.bounds.copy()) for r,m in builder('sanbutsu')()]
    assert sum(r=='raker' for r,_ in parts)==22
    assert sum(r=='altar' for r,_ in parts)==3
    boards = sorted((b for r,b in parts if r in ('board','walk')),key=lambda b:b[0,0])
    def clear():
        return (np.allclose([a[1,0] for a in boards[:-1]],[b[0,0] for b in boards[1:]])
                and all(np.isclose(b[1,1],20) for b in boards)
                and not any(np.all(b[0]<[29,22.2,-7]) and np.all(b[1]>[-29,20.001,-8.2]) for _,b in parts))
    assert clear()
    boards[52][:,1] += .3
    assert not clear()
