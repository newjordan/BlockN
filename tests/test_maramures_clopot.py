from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.maramures_clopot import course, spire, CORNERS
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for i,(x,z) in enumerate(CORNERS):
        low,high,dog = parts[i%2],parts[2+i//2],parts[4+i]
        for y in (0,.3,.6):
            for a,b in product((-1,1),repeat=2):
                point = [x+.08*a,y,z+.08*b]
                for m in ([low,dog] if y==0 else [high,dog] if y==.6 else [low,high]):
                    assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-7
                if y==.3:
                    for m in (low,high):
                        shoulder = [x+(.3-d)*a,y,z+(.3-d)*b]
                        assert np.linalg.norm(m.vertices-shoulder,axis=1).min()<1e-7


@pytest.mark.parametrize('d',[.03,.06,.09])
def test_laps(d):
    parts = [m for _,m in course(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    # Union of four waisted prisms minus four hourglass intersections
    assert sum(m.volume for m in parts)==pytest.approx(24*(.6-d)-2.4*(.36-1.2*d+4*d*d/3))


@pytest.mark.parametrize('i,a',list(product(range(8),range(3))))
def test_damage(i,a):
    parts = [m for _,m in course()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.06)


def test_helix():
    skin = np.array([m.vertices for r,m in spire() if r in ('ash','blue','slate')])
    assert len(skin)==3840
    for step in (1,48):
        matches = np.linalg.norm(skin[:-step,:,None]-skin[step:,None],axis=-1)<1e-7
        assert np.all(matches.sum((1,2))==4)


def test_carillon():
    c = Counter(r for r,_ in builder('maramures_clopot')())
    assert (c['dog'],c['cross'],c['king'],c['bronze'])==(400,200,5,2165)
    assert c['ash']+c['blue']+c['slate']==19200
