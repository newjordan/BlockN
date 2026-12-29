from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.saimaa_purje import members, partners, SIDES
from core.architecture.timber_monuments import builder


def fit(parts):
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for y,s,t in product((0,.72),SIDES,SIDES):
        jaw = parts[0 if s>0 else 2]
        hook = parts[1 if t>0 else 3]
        corner(jaw,.4*t,y,.4*s)
        for x,z in ((.5,.68),(.65,.68),(.65,.9),(1,.9)):
            corner(jaw,t*x,y,s*z)
            corner(hook,t*x,y,s*z)


@pytest.mark.parametrize('index,axis',list(product(range(4),range(3))))
def test_slip(index,axis):
    parts = [m for _,m in partners()]
    fit(parts)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('index',[1,3])
def test_lost_return(index):
    parts = [m for _,m in partners()]
    area = 2*1.8-.8**2+2*(.24*2.3+2*.5*.25)
    assert sum(m.volume for m in parts)==pytest.approx(area*.72)
    v = parts[index].vertices
    v[np.isclose(v[:,2],.68),2] = .86
    with pytest.raises(AssertionError):
        fit(parts)


def test_fleet():
    assert builder('saimaa_purje') is members
    counts = Counter(r for r,_ in members())
    assert counts['mast']==150 and counts['jaw']==counts['hook']==600
    assert counts['pipe']==405 and counts['seat']==4030
    assert counts['pontoon']==45 and counts['stage']==5 and counts['bridge']==8
