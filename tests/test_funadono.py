import numpy as np
import pytest
from core.architecture import funadono
from core.architecture.timber_monuments import builder


def test_wedge_contact():
    bed,drive,*guides = [m for _,m in funadono.keel(0)]
    def fitted():
        seam = bed.vertices[bed.vertices[:,1]>1.4]
        return len(guides)==2 and all(np.any(np.all(np.isclose(drive.vertices,p),axis=1))
            for p in seam) and np.allclose([guides[0].bounds[1,2],guides[1].bounds[0,2]],
                                          drive.bounds[:,2])
    assert fitted()
    drive.apply_translation([.15,0,0])
    assert not fitted()
    drive.apply_translation([-.15,0,0])
    guides.pop()
    assert not fitted()


def test_payout():
    for travel in (0,6.5,13):
        stock = list(funadono.launch(travel))
        lines = [m.bounds.copy() for r,m in stock if r=='line']
        runners = [m.bounds for r,m in stock if r=='runner']
        assert sum(r=='drive' for r,_ in stock)==15
        def tethered():
            return len(lines)==2 and all(np.isclose(a[0,2],15-travel) and
                np.isclose(a[1,2],21) and any(np.isclose(b[1,2],a[0,2]) and
                np.isclose(b[:,0].mean(),a[:,0].mean()) for b in runners) for a in lines)
        assert tethered()
        lines[0][:,2] += .1
        assert not tethered()
        lines.pop(0)
        assert not tethered()
    with pytest.raises(ValueError):
        list(funadono.launch(13.1))


def test_mast_runout():
    stock = [(r,m.bounds.copy()) for r,m in builder('funadono')()]
    assert len(stock)>15000
    mast = next(b for r,b in stock if r=='mast')
    def clear():
        return not any(np.all(a<mast[1]) and np.all(b>mast[0]-[0,1.04,13])
            for r,(a,b) in stock if r in ('tie','nuki','kawara','taruki','king'))
    assert clear()
    next(b for r,b in stock if r=='tie' and b[0,2]<0<b[1,2])[:,1] -= 6
    assert not clear()
