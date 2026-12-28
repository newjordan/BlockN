import numpy as np
from core.architecture import matsue
from core.architecture.timber_monuments import builder


def test_shear_keys_and_straps():
    parts = list(matsue.paired(5,2.8))
    keys = [m for r,m in parts if r=='spline']
    straps = [m.bounds for r,m in parts if r=='strap']
    def engaged():
        if len(straps)!=6 or len(keys)!=3:
            return False
        for i,key in enumerate(keys):
            for j,(_,post) in enumerate(parts[:2]):
                for y in key.bounds[:,1]:
                    if not np.any(np.all(np.isclose(post.vertices[:,:2],[key.bounds[j,0],y]),axis=1)):
                        return False
                b = straps[2*i+j]
                if not np.allclose([b[0,1],b[1-j,2]],[key.bounds[1,1],post.bounds[j,2]]):
                    return False
        return True
    assert engaged()
    keys[1].apply_translation([.04,0,0])
    assert not engaged()
    keys[1].apply_translation([-.04,0,0])
    assert engaged()
    straps.pop()
    assert not engaged()


def test_open_shaft():
    parts = list(matsue.well())
    assert sum(r=='crib' for r,_ in parts)==72
    def open_bore():
        return all(not (np.all(m.bounds[0]<[-4.01,3.81,.99]) and np.all(m.bounds[1]>[-5.99,.201,-.99]))
                   for r,m in parts if r!='rope')
    assert open_bore()
    parts[0][1].apply_translation([.5,0,0])
    assert not open_bore()


def test_gate_to_cellar():
    parts = [(r,m.bounds.copy()) for r,m in builder('matsue')()]
    assert sum(r=='spline' for r,_ in parts)==48
    bridge = [b for r,b in parts if r=='bridge']
    def traversable():
        return len(bridge)==12 and all(np.isclose(a[1,2],b[0,2]) for a,b in zip(bridge,bridge[1:])) and all(
            not (np.all(b[0]<[.9,5.25,-3]) and np.all(b[1]>[-.9,3.001,-23.2])) for _,b in parts)
    assert traversable()
    bridge[4][:,1] += .5
    assert not traversable()
