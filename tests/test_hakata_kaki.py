from collections import Counter
import numpy as np
import pytest
from core.architecture.hakata_kaki import chassis, members
from core.architecture.timber_monuments import builder


def audit(parts):
    pole,head,low,high,band = parts
    def meets(p,*stock):
        for m in stock:
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s in (-1,1):
        x = -3+.2*s
        for t in (-1,1):
            for h in (1.8,2.6):
                meets([x,h,-6+.2*t],pole,head)
            meets([x,2.6,-6+.12*t],pole,low)
            meets([x,2.84,-6+.12*t],pole,high)
            meets([x,2.72+.022*s,-6+.12*t],low,high)
            for h in (1,3):
                meets([-3+.45*s-.05*t,h,-6-.45*s-.05*t],band)
    assert band.euler_number==0


@pytest.mark.parametrize('index',[0,2,3,4,5])
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    stock = [m for _,m in chassis()]
    parts = [stock[i] for i in (0,2,3,4,5)]
    audit(parts)
    stock[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts)


def test_balance():
    parts = [m for _,m in chassis()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    joint = .4**3+1.3*.24**2+(.2*(1.12*2.2-.9*2))
    assert sum(m.volume for m in parts)==pytest.approx(2*22*.8**2+7*12*.8**2+14*joint)


def test_palace():
    assert builder('hakata_kaki') is members
    c = Counter(role for role,_ in members())
    assert c['hemp']==c['sunkey']==c['firekey']==98
    assert c['head']==49 and c['pole']==14 and c['spire']==7
    assert c['lamp']==720 and c['mast']==120
