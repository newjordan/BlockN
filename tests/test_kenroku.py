from collections import Counter
import numpy as np
import pytest
from core.architecture.kenroku import crown, STEP
from core.architecture.timber_monuments import builder


def seated(parts):
    # Each insert must share both full radial walls with its own half-comb.
    for i in (0,19):
        band,lid,jaw = parts[i:i+3]
        for m,lo,hi,r,s in [(band,0,.16,.88,.96),(lid,.68,.8,.42,.88),(jaw,0,.68,.42,.88)]:
            radii = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
            if not np.allclose([*m.bounds[:,1],radii.min(),radii.max()],[lo,hi,r,s]):
                return False
        for j,m in enumerate(parts[i+3:i+19]):
            if not np.allclose(m.bounds[:,1],[.43,.68]):
                return False
            a = np.arctan2(m.centroid[0],m.centroid[2])
            if not np.isclose(np.cos(a-(j+.5+16*(i>0))*STEP),1):
                return False
            if np.max(np.min(np.linalg.norm(m.vertices[:,None]-jaw.vertices,axis=2),axis=1))>1e-7:
                return False
    return True


@pytest.fixture(scope='module')
def stock():
    return [m for _,m in crown()]


@pytest.mark.parametrize('index',[0,1,2,3,18,19,20,21,22,37])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(stock,index,delta):
    parts = stock.copy()
    parts[index] = stock[index].copy().apply_translation(delta)
    assert not seated(parts)


def test_filled_comb(stock):
    assert seated(stock)
    area = 16*(.88**2-.42**2)*(2*np.sin(.26*STEP)+np.sin(.48*STEP))
    assert sum(m.volume for i,m in enumerate(stock) if i%19>=2)==pytest.approx(area*.68)


def test_garden():
    counts = Counter(r for r,_ in builder('kenroku')())
    assert counts['jaw']==48 and counts['cord']==counts['ferrule']==768
    assert counts['pillar']==288 and counts['rafter']==1728
