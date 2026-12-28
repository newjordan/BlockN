import numpy as np
from core.architecture import toshodaiji
from core.architecture.timber_monuments import builder


def test_housed_feet():
    parts = list(toshodaiji.rainbow())
    beam = parts[0][1]
    assert all(m.is_volume for _,m in parts)
    def fitted():
        legs = [m for role,m in parts if role=='frog']
        if len(legs)!=2:
            return False
        bottoms = np.vstack([m.vertices[np.isclose(m.vertices[:,1],m.bounds[0,1])] for m in legs])
        sockets = beam.vertices[np.isclose(beam.vertices[:,1],.74)]
        return len(bottoms)==len(sockets)==8 and all(
            np.min(np.linalg.norm(bottoms-point,axis=1))<1e-7 for point in sockets)
    assert fitted()
    parts[1][1].apply_translation([.05,0,0])
    assert not fitted()
    parts[1][1].apply_translation([-.05,0,0])
    assert fitted()
    parts.pop(2)
    assert not fitted()


def test_crown_bearings():
    parts = list(toshodaiji.hall())
    def seated():
        crowns = [m.bounds for r,m in parts if r=='crown']
        legs = [m.bounds for r,m in parts if r=='frog']
        beams = [m.bounds for r,m in parts if r=='keta']
        if (len(crowns),len(legs),len(beams))!=(45,90,5):
            return False
        for i,(a,b) in enumerate(crowns):
            left,right = legs[2*i:2*i+2]
            lo,hi = beams[i//9]
            if not (np.allclose([left[1,1],right[1,1]],a[1]) and
                    a[0]<left[1,0]==right[0,0]<b[0] and
                    np.isclose(b[1],lo[1]) and a[2]<lo[2]<hi[2]<b[2]):
                return False
        return True
    assert seated()
    next(m for r,m in parts if r=='crown').apply_translation([0,.04,0])
    assert not seated()


def test_processional_aisle():
    bounds = np.array([m.bounds for _,m in builder('toshodaiji')()])
    def clear():
        lo,hi = bounds.transpose(1,0,2)
        return not ((lo<[2,4,6.5]).all(1)&(hi>[-2,1.401,-15]).all(1)).any()
    assert clear()
    bounds = np.vstack([bounds,[[[-1,1.4,-6],[1,3,-5]]]])
    assert not clear()
