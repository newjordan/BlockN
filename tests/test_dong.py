from collections import Counter
import numpy as np
import pytest
from core.architecture.dong import frame
from core.architecture.timber_monuments import builder


def fitted(stock):
    for i in range(4):
        mast,*horns = stock[5*i:5*i+5]
        x,y,z = mast.bounds[1]-[.38,0,.38]
        for j,h in enumerate(horns):
            center = [x+(.27 if j>=2 else -.27),y+.28,z+(.27 if j%2 else -.27)]
            if not np.allclose(h.bounds,center+np.outer([-1,1],[.11,.28,.11])):
                return False
        for axis,beam in enumerate([stock[20+i%2],stock[22+i//2]]):
            # Eight vertices per notch: four at the bed and four at the mouth.
            v = beam.vertices-[x,y,z]
            lap = v[np.max(abs(v[:,::2]),axis=1)<.38]
            if len(lap)!=8 or not np.allclose(abs(lap[:,::2]),.16):
                return False
            if not np.allclose(sorted(lap[:,1]),[0 if axis else .28]*4+[.28 if axis else .56]*4):
                return False
    return True


@pytest.mark.parametrize('piece',range(24))
@pytest.mark.parametrize('axis',np.eye(3))
def test_displaced_crossing(piece,axis):
    stock = [m for _,m in frame(1.18,9)]
    assert fitted(stock)
    stock[piece].apply_translation(.08*axis)
    assert not fitted(stock)


def test_tower():
    counts = Counter(role for role,m in builder('dong')())
    assert counts['mast']==52 and counts['horn']==208
    assert counts['warp']==counts['weft']==26
    assert counts['ring']==104 and counts['lattice']==1152
    assert counts['stave']==384 and counts['hide']==96
    assert counts['kawara']>20000 and counts['rib']>10000
