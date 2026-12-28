from collections import defaultdict
import numpy as np
from core.architecture.tofukuji import fork, crossing
from core.architecture.timber_monuments import builder


def test_raked_mortises():
    for run in (-4.58,-1.98,1.98,4.58):
        parts = list(fork(run))
        def locked():
            if len(parts)!=4:
                return False
            key = parts[-1][1]
            for _,stock in parts[:3]:
                assert stock.is_volume and stock.euler_number==0
                for z in stock.bounds[:,2]:
                    a,b = key.bounds[:,2]
                    if not a<z<b:
                        return False
                    face = stock.vertices[np.isclose(stock.vertices[:,2],z),:2]
                    for p in key.vertices[::2,:2]:
                        if not np.any(np.linalg.norm(face-p,axis=1)<1e-7):
                            return False
            return True
        assert locked()
        role,key = parts.pop()
        assert not locked()
        parts.append((role,key.apply_translation([.03,0,0])))
        assert not locked()


def test_fan_bearings():
    p = defaultdict(list)
    for role,m in crossing(21):
        p[role].append(m)
    assert len(p['ray'])==40 and len(p['drawkey'])==40
    def bearing():
        for i,m in enumerate(p['ray']):
            for end,stock in enumerate((p['bolster'][i//4],p['girder'][(i//4)%2])):
                a,b = stock.bounds
                face = m.vertices[np.isclose(m.vertices[:,1],m.bounds[end,1])]
                if not (np.allclose(face[:,1],stock.bounds[1-end,1]) and
                        (face[:,[0,2]]>=a[[0,2]]).all() and (face[:,[0,2]]<=b[[0,2]]).all()):
                    return False
        return True
    assert bearing()
    p['bolster'][7].apply_translation([0,-.02,0])
    assert not bearing()


def test_ravine():
    p = defaultdict(list)
    for role,m in builder('tofukuji')():
        if role in ('girder','drawkey','tread','terrace','ridge','shoe'):
            p[role].append(m.bounds.copy())
    assert len(p['drawkey'])==120 and len(p['shoe'])==30
    assert len(p['girder'])==len(p['terrace'])==6
    assert np.allclose(np.array(p['girder'])[:,1,1]+.42,[15,15,21,21,27,27])
    def connected():
        for i in range(4):
            stairs = np.array(p['tread'][30*i:30*i+30])
            levels = [p['terrace'][i][1,1],*stairs[:,1,1]]
            if not (np.allclose(np.diff(levels),.2) and np.isclose(levels[-1],p['terrace'][i+2][1,1])):
                return False
        return True
    assert connected()
    p['tread'][68][:,1] -= .08
    assert not connected()
