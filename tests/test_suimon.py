import numpy as np
import pytest
from core.architecture import suimon as s
from core.architecture.timber_monuments import builder


def test_retention():
    parts = dict(s.drive())
    shaft = parts['arbor']
    assert shaft.is_volume and shaft.euler_number==0
    tunnel = shaft.vertices[np.isclose(abs(shaft.vertices[:,1]-3.5),.07)]
    assert len(tunnel)==8
    def seated():
        if 'dog' not in parts:
            return False
        a,b = parts['dog'].bounds
        return (a[0]<tunnel[:,0].min() and b[0]>tunnel[:,0].max() and
                np.allclose([a[1:],b[1:]],[tunnel.min(0)[1:],tunnel.max(0)[1:]]) and
                np.isclose(b[2],parts['cog'].bounds[0,2]))
    assert seated()
    parts['dog'].apply_translation([.4,0,0])
    assert not seated()
    del parts['dog']
    assert not seated()


def test_mesh_at_each_index():
    with pytest.raises(ValueError):
        list(s.lock(5))
    for n in range(5):
        stock = list(s.lock(n))
        lugs = [m.bounds.copy() for r,m in stock if r=='lug']
        cogs = [m for r,m in stock if r=='cog']
        assert len(cogs)==16 and len(lugs)==12
        assert np.isclose(min(m.bounds[0,1] for r,m in stock if r=='leaf'),-4+n*.5)
        # Clip the tooth outlines to the rack's swept tip strip.
        intervals = []
        for m in cogs:
            p = m.vertices[:len(m.vertices)//2,:2]
            assert min(p[:,0])>.18
            ys = list(p[p[:,0]<=.4,1])
            for (x,y),(u,v) in zip(p,np.roll(p,1,axis=0)):
                if (x-.4)*(u-.4)<0:
                    ys.append(y+(v-y)*(.4-x)/(u-x))
            if ys:
                intervals.append((min(ys),max(ys)))
        def meshed():
            return any(a<3.5<b for a,b in intervals) and all(
                b<lo[1] or a>hi[1] for a,b in intervals for lo,hi in lugs)
        assert meshed()
        lugs[6-n][:,1] += .25
        assert not meshed()


def test_patrol_span():
    parts = [(r,m.bounds.copy()) for r,m in builder('suimon')()]
    beams = [b for r,b in parts if r=='girder' and np.isclose(b[1,0],16)]
    piers = [b for r,b in parts if r=='pier']
    assert len(beams)==2 and len(piers)==6
    def supported():
        return all(sum(np.isclose(b[0,1],p[1,1]) and p[0,2]<b[0,2]<b[1,2]<p[1,2]
                       and b[0,0]<p[0,0]<p[1,0]<b[1,0] for p in piers)==3 for b in beams)
    assert supported()
    piers[2][:,1] -= .1
    assert not supported()
