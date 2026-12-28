from collections import Counter
import numpy as np
import pytest
from core.architecture.martapura import guide
from core.architecture.timber_monuments import builder


def fitted(stock,tide):
    bounds = np.array([m.bounds for m in stock])
    lo,hi = bounds.transpose(1,0,2)
    overlap = np.minimum(hi[:,None],hi)-np.maximum(lo[:,None],lo)
    if np.any(np.triu((overlap>1e-8).all(2),1)):
        return False
    if not np.allclose(bounds[:2,:,1],[[-6,4],[4,4.3]]):
        return False
    if not np.allclose(bounds[-1],[[-.52,tide,-1.1],[.52,tide+.8,-1]]):
        return False
    for i in range(4):
        lap,web,shoe = bounds[2+i*3:5+i*3]
        axis = 2 if i%2==0 else 0
        sign = 1 if i<2 else -1
        if not np.allclose(sorted(sign*shoe[:,axis]),[.42,.55]):
            return False
        if not np.allclose(shoe[:,2-axis],[-.39,.39]) or not np.allclose(shoe[:,1],[tide,tide+.8]):
            return False
        for part,w in ((lap,1),(web,.55)):
            if not np.allclose(sorted(sign*part[:,axis]),[.55,1]):
                return False
            if not np.allclose(part[:,2-axis],[-w,w]) or not np.allclose(part[:,1].mean(),tide+.2+.4*((i+(w<1))%2)):
                return False
    return np.allclose((lo[:2]+hi[:2])[:,[0,2]],0)


@pytest.mark.parametrize('part',range(15))
@pytest.mark.parametrize('delta',.03*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    stock = [m for _,m in guide(.7)]
    assert fitted(stock,.7)
    stock[part].apply_translation(delta)
    assert not fitted(stock,.7)


def test_slide():
    for t in np.linspace(-2,2,81):
        stock = [m for _,m in guide(t)]
        assert fitted(stock,t)
        assert sum(m.volume for m in stock[2:-1:3]+stock[3:-1:3])==pytest.approx(.8*(4-1.1**2))
    with pytest.raises(ValueError):
        list(guide(2.1))


def test_market():
    c = Counter(role for role,m in builder('martapura')(tide=-2))
    assert (c['ridge'],c['pile'],c['shoe'],c['float'],c['counter'],c['post'])==(10,20,80,368,280,640)
