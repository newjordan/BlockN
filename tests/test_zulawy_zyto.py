from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.zulawy_zyto import trestle
from core.architecture.timber_monuments import builder


def fit(parts,draw):
    for x,i in [(-7,1),(7,3)]:
        for a,y,z in product((x-.07,x+.07),(7.43,7.57),(-.5,-.24,-.12,.12,.24,.5)):
            point = [a,y-(draw if abs(z)<.2 else 0),z]
            for k in (i+1,i if abs(z)<.2 else 0):
                assert np.linalg.norm(parts[k][1].vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = list(trestle())
    parts[i][1].apply_translation(.035*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.016)


@pytest.mark.parametrize('draw',[0,.016,.035])
def test_draw(draw):
    parts = list(trestle(draw))
    fit(parts,draw)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(20+2*(.9*6.5+.14**2*.44))


def test_bourse():
    c = Counter(r for r,m in builder('zulawy_zyto')())
    assert c['joist']==900
    assert c['girder']==51 and c['drift']==102 and c['fan']==816
    assert c['kawara']==18144 and c['rye']==960
