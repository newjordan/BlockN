import numpy as np
from core.architecture import niomon
from core.architecture.timber_monuments import builder


def test_wedge_bearings():
    stock = list(niomon.gallery())
    shoes = [m for r,m in stock if r=='shoe']
    runners = [m for r,m in stock if r=='runner']
    heads = [m.bounds for r,m in stock if r=='shaft']

    def fitted():
        if len(shoes)!=len(heads) or len(shoes)!=24:
            return False
        for shoe,head in zip(shoes,heads):
            a,b = shoe.bounds
            v = shoe.vertices
            top = v[v[:,1]>a[1]]
            runner = min(runners,key=lambda m: abs(m.bounds.mean(0)[0]-a[0]))
            z0,y0 = runner.bounds[0,[2,1]]
            z1,y1 = runner.bounds[1,[2,1]]
            pitch = (y1-y0-.41)/(z1-z0)
            if not (np.isclose(a[1],head[1,1]) and
                    np.allclose([a[0],b[0]],runner.bounds[:,0]) and
                    np.allclose(top[:,1],y0+pitch*(top[:,2]-z0))):
                return False
        return True
    assert fitted()
    shoes[8].apply_translation([0,0,.09])
    assert not fitted()
    shoes[8].apply_translation([0,0,-.09])
    assert fitted()
    shoes.pop()
    assert not fitted()


def test_stair():
    treads = np.stack([m.bounds for r,m in niomon.gallery() if r=='tread'])
    def climb():
        return (np.allclose(treads[:,1,1],np.arange(1,121)*.1) and
                np.allclose(treads[:-1,1,2],treads[1:,0,2]))
    assert climb()
    treads[55,:,1] += .13
    assert not climb()


def test_procession():
    parts = [(r,m.bounds.copy()) for r,m in builder('niomon')()]
    assert len(parts)>20000 and sum(r=='pedestal' for r,_ in parts)==2
    assert sum(r=='hashira' for r,_ in parts)>=36
    def clear():
        return not any(np.all(a<[1.5,8.4,9]) and np.all(b>[-1.5,6,-9]) for _,(a,b) in parts)
    assert clear()
    parts.append(('bar',niomon.block(-2,2,7,8,0,1).bounds))
    assert not clear()
