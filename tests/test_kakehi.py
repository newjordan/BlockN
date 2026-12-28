import numpy as np
from core.architecture.kakehi import viaduct, cascade, block, grade


def test_bed_seams_and_drainage():
    beds = [m for r,m in viaduct() if r=='bed']
    def continuous():
        z = 0
        for m in beds:
            a,b = m.bounds[:,2]
            if a!=z or not np.allclose(m.bounds[:,1],[grade(b)-.1,grade(a)]):
                return False
            z = b
        return z==80
    assert continuous()
    beds.pop(64)
    assert not continuous()


def test_girder_seats():
    parts = list(viaduct())
    caps = [m for r,m in parts if r=='beam']
    def seated():
        for r,m in parts:
            if r=='girder':
                for z in m.bounds[:,2]:
                    if not any(c.bounds[0,2]<z<c.bounds[1,2] and
                               abs(c.bounds[:,1][1] - grade(c.bounds[0,2])+.7)<1e-8 for c in caps):
                        return False
        return True
    assert seated()
    caps.pop(10)
    assert not seated()


def test_spillway_continuity_and_blockage():
    parts = [(r,m.bounds) for r,m in cascade() if r!='rice']
    pools = [b for r,b in parts if r=='water']
    lips = [b for r,b in parts if r=='lip']
    falls = [b for r,b in parts if r=='fall']
    assert len(pools)==len(lips)==len(falls)==8
    for i,(p,l,f) in enumerate(zip(pools,lips,falls)):
        assert p[1,1]==f[0,1]<f[1,1]==l[1,1]
        assert l[1,2]==f[0,2] and p[0,0]<f[0,0]<f[1,0]<p[1,0]
        if i:
            assert np.allclose(pools[i-1][1,1:], [l[1,1],l[0,2]])
    def clear():
        return all(min(np.minimum(l[1],b[1])-np.maximum(l[0],b[0]))<1e-8
                   for l in lips for r,b in parts if r not in ('lip','water'))
    assert clear()
    parts.append(('log',block(1.8,2.2,13,14,87.9,88).bounds))
    assert not clear()
