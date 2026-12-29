from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.albaola_ontzi import cradle, shell, whaler
from core.architecture.timber_monuments import builder


def fit(parts,slope):
    sleeper,sole,fold,keel = parts
    for x,z in product((-.5,.5),(-.44,.44)):
        for m,h in ((sleeper,.5),(sole,.5),(sole,.9+x*slope),(fold,.9+x*slope),(fold,1.3)):
            assert np.linalg.norm(m.vertices-[x,h,z],axis=1).min()<1e-8
    np.testing.assert_allclose(keel.bounds[:,2],[-.44,.44])
    assert keel.bounds[0,1]==pytest.approx(1.3)
    np.testing.assert_allclose(keel.bounds[:,0],[-25,25])


@pytest.mark.parametrize('slope',[.1,.22,.35])
def test_fold(slope):
    parts = [m for _,m in cradle(slope)]
    fit(parts+[next(whaler(True))[1]],slope)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(3+.52*1.22+.88*.8)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in cradle()]+[next(whaler(True))[1]]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.22)


def test_loft():
    for x,s,j in product((-25,-12,0,23),(-1,1),range(24)):
        m = shell(x,x+1,j,s,.25,.39)
        n = shell(x+1,x+2,j,s,.25,.39)
        np.testing.assert_allclose(m.vertices[4:],n.vertices[:4],atol=1e-9)
    c = Counter(r for r,m in builder('albaola_ontzi')())
    assert c['fold']==c['sole']==50 and c['rib']==4800
    assert c['strake']==4000 and c['wale']==1600 and c['tile']==13728
