from collections import Counter
import numpy as np
import pytest
from core.architecture.hakone_yosegi import slide, screen
from core.architecture.timber_monuments import builder


def check(parts,x):
    bed,left,right,*stock = parts
    np.testing.assert_allclose(bed.bounds,[[-4,0,-.32],[4,.12,.32]])
    for m,s in ((left,-1),(right,1)):
        np.testing.assert_allclose(m.centroid,[3.95*s,.32,0],atol=1e-9)
    for j in range(2):
        for k,m in enumerate(stock[j*3:j*3+3]):
            for u,y,z in m.vertices:
                assert min(abs(y-.12-.2*j),abs(y-.32-.2*j))<1e-8
                w = .08+.5*abs(y-.32)
                if k==2:
                    assert abs(abs(u-x)-1.9)<1e-8 and abs(u)<=3.900001
                    assert abs(abs(z)-w)<1e-8
                else:
                    assert abs(abs(u)-3.9)<1e-8
                    assert min(abs(z*(2*k-1)-q) for q in (.32,w))<1e-8


@pytest.mark.parametrize('index',range(9))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.01)
def test_damage(index,delta):
    parts = [m for _,m in slide(.5)]
    check(parts,.5)
    parts[index].apply_translation(delta)
    with pytest.raises(AssertionError):
        check(parts,.5)


def test_travel():
    for x in np.linspace(-2,2,81):
        parts = [m for _,m in slide(x)]
        check(parts,x)
        assert sum(m.volume for m in parts)==pytest.approx(8*.64*.52-(7.8-3.8)*.4*(.08+.18))
    with pytest.raises(ValueError):
        list(slide(2.01))
    assert sum(m.volume for _,m in list(screen(0))[-432:])==pytest.approx(3.6*4.8*.06)


def test_hive():
    c = Counter(role for role,_ in builder('hakone_yosegi')())
    assert c['shinbashira']==7 and c['hashira']==168 and c['runner']==84
    assert c['taruki']==10080 and c['maple']==4536 and c['back']==42
