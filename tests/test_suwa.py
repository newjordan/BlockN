import numpy as np
from core.architecture.suwa import shears, haul
from core.architecture.timber_monuments import builder


def test_raked_mortises():
    left,right,tie,*keys = [m for r,m in shears() if r in ('shear','yoke','drive')]
    def fitted():
        if len(keys)!=4:
            return False
        for i,post in enumerate((left,right)):
            lower,upper = keys[2*i:2*i+2]
            tunnel = post.vertices[8:]
            def included(points,mesh):
                return all(np.any(np.all(np.isclose(mesh.vertices,v),axis=1)) for v in points)
            if not (included(tunnel[tunnel[:,1]<15],tie) and
                    included(tunnel[tunnel[:,1]>15],upper) and
                    included(lower.vertices[lower.vertices[:,1]>15.23],upper) and
                    included(lower.vertices[lower.vertices[:,1]<15.23],tie)):
                return False
        return True
    assert fitted()
    keys[0].apply_translation([.08,0,0])
    assert not fitted()
    keys.pop(0)
    assert not fitted()


def test_pickup():
    stock = list(haul())
    falls = [m for r,m in stock if r=='fall']
    def connected():
        for m in falls:
            x,_,z = m.bounds.mean(0)
            for role,y in [('sling',3),('yoke',14.7)]:
                if not any(r==role and np.all(b.bounds[0]<=[x,y+1e-6,z]) and
                           np.all(b.bounds[1]>=[x,y-1e-6,z]) for r,b in stock):
                    return False
        return len(falls)==4 and all(np.allclose(m.bounds[:,1],[3,14.7]) for m in falls)
    assert connected()
    falls[1].apply_translation([0,.3,0])
    assert not connected()
    falls.pop(1)
    assert not connected()


def test_suspended_clearance():
    stock = [(r,m.bounds.copy()) for r,m in builder('suwa')()]
    assert sum(r=='onbashira' for r,_ in stock)==4
    loads = [b for r,b in stock if r=='trunk']
    sled = [b for r,b in stock if r in ('runner','bolster','chock')]
    def clear():
        return not any(np.all(a<hi) and np.all(b>lo) for a,b in loads for lo,hi in sled)
    assert len(loads)==2 and clear()
    loads[0][:,1] -= .5
    assert not clear()
