from collections import Counter
import numpy as np
import pytest
from core.architecture.gujo import tipper
from core.architecture.timber_monuments import builder


def fitted(parts):
    axis = parts[0].bounds.mean(0)
    for m,z in zip(parts[1:],[-.6,-.6,.6,.6,0]):
        v = m.vertices-axis
        if not np.isclose(v[:,2].mean(),z):
            return False
        if np.isclose(np.linalg.norm(v[:,:2],axis=1),.12 if z else .115).sum()!=(34 if z else 64):
            return False
    return True


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(i,shift):
    parts = [m for r,m in tipper(.1) if r in ('pin','bed','lid','hub')]
    assert fitted(parts)
    parts[i].apply_translation(shift)
    assert not fitted(parts)


def test_balance():
    # First moments around pin; assumed kg/m³, full trough ignoring narrow drain.
    for angle in np.linspace(-.12,.12,49):
        stock = dict(tipper(angle))
        assert all(m.is_volume for m in stock.values())
        dry = sum(stock[r].volume*stock[r].center_mass[0]*density
                  for r,density in [('hub',700),('bamboo',650),('ballast',2400)])
        water = 1000*np.pi*.26**2/2*4*(1.32*np.cos(angle)-.53*np.sin(angle))
        assert dry<0<dry+water
    with pytest.raises(ValueError):
        list(tipper(.13))


def test_split():
    bed,lid = [m for r,m in tipper(0) if r in ('bed','lid')][:2]
    assert bed.bounds[1,1]==pytest.approx(lid.bounds[0,1])
    assert bed.volume+lid.volume==pytest.approx(.24*(.58**2-16*.12**2*np.sin(np.pi/16)))


def test_palace():
    c = Counter(r for r,m in builder('gujo')())
    assert c['bamboo']==140 and c['fork']==c['lid']==280
    assert c['ridge']==8 and c['kusabi']==352 and c['kawara']>18000


def test_roof_closure():
    from core.architecture.gujo import gallery
    crest = np.vstack([m.vertices for r,m in gallery(10) if r=='kawara'])
    crest = crest[np.isclose(crest[:,1],16.1)]
    assert np.allclose(np.max(abs(crest[:,::2]),axis=0),[3.4,.5])
