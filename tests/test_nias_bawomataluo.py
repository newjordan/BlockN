from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nias_bawomataluo import saddle, house
from core.architecture.timber_monuments import builder


def fit(parts):
    for pin,p in zip(parts[2:],(-.25,.25)):
        for a,b in product((-.09,.09),repeat=2):
            def corner(z):
                return np.array([p+(a+b)/2*(1+p*z),3.5+(b-a)/2*(1+p*z),z])
            for z in (-.64,.64):
                assert np.linalg.norm(pin.vertices-corner(z),axis=1).min()<1e-8
            for brace,d in zip(parts,(.42,-.42)):
                for z in (0,d):
                    assert np.linalg.norm(brace.vertices-corner(z),axis=1).min()<1e-8


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in saddle()]
    fit(parts)
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_lap():
    parts = [m for _,m in saddle()]
    assert all(m.is_volume for m in parts)
    blank = (2*12*1.2-1.2**2)*.5*.84
    def pins(h):
        return .18**2*2*h*(1+(.25*h)**2/3)
    assert sum(m.volume for m in parts[:2])==pytest.approx(blank-pins(.42))
    assert sum(m.volume for m in parts[2:])==pytest.approx(pins(.64))


def test_bearing():
    stock = list(house())
    for role,m in stock:
        if role not in ('east','west'):
            continue
        for y,r,k in ((.5,'ishi',1),(6.5,'cap',0)):
            face = m.vertices[np.isclose(m.vertices[:,1],y)]
            assert len(face)>=4
            assert any(abs(b.bounds[k,1]-y)<1e-8 and (face>=b.bounds[0]).all()
                       and (face<=b.bounds[1]).all() for name,b in stock if name==r)


def test_street():
    c = Counter(r for r,_ in builder('nias_bawomataluo')())
    assert c['east']==c['west']==50 and c['drift']==100
    assert c['reed']+c['straw']==19200 and c['palm']+c['fibre']==14112
