import numpy as np
from core.architecture import daito
from core.architecture.timber_monuments import builder


def test_reciprocal_notches():
    parts = dict(daito.bracket(9))
    def fits():
        if 'hoop' not in parts:
            return False
        a,b = parts['spoke'].bounds
        c,d = parts['hoop'].bounds
        return all(any(np.allclose(p,[x,.3,z]) for p in m.vertices)
                   for m in parts.values() for x in (a[0],b[0]) for z in (c[2],d[2]))
    assert fits()
    parts['spoke'].apply_translation([0,.08,0])
    assert not fits()
    parts['spoke'].apply_translation([0,-.08,0])
    assert fits()
    del parts['hoop']
    assert not fits()


def test_mitres():
    hoops = [m for r,m in daito.members() if r=='hoop']
    assert len(hoops)==32
    def closed():
        for tier in (hoops[::2],hoops[1::2]):
            for m,n in zip(tier,tier[1:]+tier[:1]):
                dist = np.linalg.norm(m.vertices[:,None]-n.vertices,axis=2)
                if (dist<1e-7).sum()!=4:
                    return False
        return True
    assert closed()
    hoops[-1].apply_translation([.1,0,0])
    assert not closed()


def test_mandala_approach():
    parts = [(r,m.bounds.copy()) for r,m in builder('daito')()]
    assert len(parts)>20000 and sum(r=='mandala' for r,_ in parts)==16
    def clear():
        return not any(np.all(a<[.8,3.1,-4]) and np.all(b>[-.8,1.001,-14]) for _,(a,b) in parts)
    assert clear()
    next(b for r,b in parts if r=='board')[:,1] += .2
    assert not clear()
