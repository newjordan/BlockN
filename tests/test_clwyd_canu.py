from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.clwyd_canu import heel, stave, turn
from core.architecture.timber_monuments import builder


def fit(parts,rake):
    fork,tie,lower,upper = parts
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,s in product([37.7,38.3],[-1,1]):
        for m in [fork,tie]:
            for y in [12.35,13.05]:
                corner(m,x,y,.32*s)
        for m,h in [(lower,12.35),(upper,13.05)]:
            corner(m,x,h,s*1.25)
            corner(m,x,12.7+rake*s*1.25,s*1.25)


@pytest.mark.parametrize('rake',[.08,.16,.23])
def test_fold(rake):
    parts = [m for _,m in heel(rake)]
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,0,2,2]
    assert sum(m.volume for m in parts)==pytest.approx(2*2.4*1.8+28*.64*1.4+.6*.7*.7)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in heel()]
    parts[i].apply_translation(.1*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.16)


def test_fan_seams():
    for x in range(8,42):
        m = stave(x,x+1,0,.2,roof=True)
        assert m.is_volume
        a,b = [turn(m.copy(),i).vertices for i in (0,1)]
        np.testing.assert_allclose(a[a[:,2]>0],b[b[:,2]<.06*(x+1)],atol=1e-9)


def test_choirs():
    c = Counter(role for role,m in builder('clwyd_canu')())
    assert c['fork']==c['ash']==c['yew']==42 and c['string']==1176
    assert c['bench']==c['back']==3072 and c['tread']==570
    assert c['slate']+c['copper']+c['kawara']==11424
