from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.riga_skana import truss, soffit
from core.architecture.timber_monuments import builder


def fit(parts,slope):
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for c,i in [(-6,1),(6,4)]:
        for x,z,y in product((-.32,.32),(-.48,.48),(16,17)):
            for m in (parts[0],parts[i]):
                corner(m,x,y,c+z)
        for x,z,s in product((-.6,.6),(-.2,.2),(-1,1)):
            corner(parts[0],x,16.5+s*.22,c+z)
            corner(parts[i],x*.32/.6,16.5+s*.22,c+z)
            key = parts[i+1+(s>0)]
            a = x*1.8+s*.16
            corner(key,a,16.5+s*.22,c+z)
            corner(key,a,16.5+slope*a,c+z)


@pytest.mark.parametrize('slope',[.04,.09,.14])
def test_draw(slope):
    parts = [m for _,m in truss(slope)]
    fit(parts,slope)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    # Tie, exposed post shafts and toes, plus the protruding key ends.
    extra = 2*2.16*(.22-.16*slope)*.4-1.2*.44*.4
    assert sum(m.volume for m in parts)==pytest.approx(
        32*1.2+2*(1.12*1.24*(10+.4*.62)+.36*.64*.96+extra))


@pytest.mark.parametrize('i,k',list(product(range(7),range(3))))
def test_shift(i,k):
    parts = [m for _,m in truss()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_shells():
    counts = Counter()
    for role,m in builder('riga_skana')():
        counts[role] += 1
        if role=='sling':
            x = m.bounds[:,0].mean()
            assert m.bounds[1,1]==16
            for _,y,z in m.vertices:
                if y<16:
                    j = int(np.floor(z))
                    assert y==pytest.approx(.4+(j+1-z)*soffit(x,j)+(z-j)*soffit(x,j+1))
        if role=='queen':
            _,y,z = m.vertices.T
            np.testing.assert_allclose(y[y>=27]+.4*abs(z[y>=27]),29.648)
    assert counts['tie']==19
    assert counts['queen']==counts['sea']-81==counts['sun']==38
    assert counts['sling']==152 and counts['rib']==494
    assert counts['pipe']==81 and counts['bench']==1224
