from trimesh.proximity import closest_point_naive
import numpy as np
from core.architecture.daigo import collar
from core.architecture.timber_monuments import builder


def test_drive():
    stock = list(collar())
    mast, journal, low, high = [m for _,m in stock[:4]]
    tunnel = mast.vertices[np.abs(mast.vertices[:,2])<.2]
    def locked():
        return (np.allclose(low.bounds[:,2],journal.bounds[:,2]) and
                np.isclose(low.bounds[0,1],journal.bounds[1,1]) and
                np.isclose(high.bounds[1,1],tunnel[:,1].max()) and
                np.isclose(journal.bounds[0,1],tunnel[:,1].min()) and
                all(np.any(np.all(np.isclose(high.vertices,v),axis=1))
                    for v in low.vertices if v[1]>38.56))
    assert locked()
    high.apply_translation([.2,0,0])
    assert not locked()


def test_chain_bearings():
    stock = list(collar())
    for s in (-1,1):
        eyes = [m for r,m in stock if r=='chain' and m.centroid[0]*s>0]
        axles = [m for r,m in stock if r=='axle' and m.centroid[0]*s>0]
        def hung():
            if len(eyes)!=7:
                return False
            for j,m in enumerate(eyes):
                if np.argmin(m.extents)!=(j%2)*2:
                    return False
                # Contact at the inner poles of consecutive links or journal.
                for d in (-1,1):
                    pole = m.bounds.mean(0)+[0,d*.22,0]
                    other = eyes[j+d] if 0<=j+d<7 else axles[int(d>0)]
                    if closest_point_naive(other,[pole])[1][0]>1e-7:
                        return False
            return True
        assert hung()
        eyes[2].apply_translation([.09,0,0])
        assert not hung()
        eyes.pop(2)
        assert not hung()


def test_well():
    stock = [(r,m.bounds.copy()) for r,m in builder('daigo')()]
    assert sum(r=='sutra' for r,_ in stock)==2304
    foot,head = next(b for r,b in stock if r=='shinbashira')
    floors = [b for r,b in stock if r in ('joist','board','ishi','nuki')]
    def free():
        return not any(np.all(a<head+.1) and np.all(b>foot-.1) for a,b in floors)
    assert free()
    next(b for b in floors if b[0,1]>8 and b[0,0]==.9 and b[0,2]<0<b[1,2])[0,0] = .4
    assert not free()
