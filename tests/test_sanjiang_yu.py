from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sanjiang_yu import nest, LANES
from core.architecture.timber_monuments import builder


def fit(parts,d):
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for side,x in enumerate((-3,3)):
        tie = parts[5+6*side]
        for i,z in enumerate(LANES):
            pin = parts[6+6*side+i]
            for a,b in product((-1,1),repeat=2):
                shoulder = (x+.32*a,.36,z+.32*b)
                for m in (tie,parts[i]):
                    hit(m,shoulder)
                for y,m in [(0,parts[i]),(.72,tie)]:
                    r = .1+d*(y-.36)
                    p = x+r*a,y,z+r*b
                    hit(m,p)
                    hit(pin,p)


@pytest.mark.parametrize('d',[0,.05,.1])
def test_stock(d):
    parts = [m for _,m in nest(4,d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.72*.64*(40+18.4-10*.64))


@pytest.mark.parametrize('i,k',list(product(range(17),range(3))))
def test_damage(i,k):
    parts = [m for _,m in nest(4)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.05)


def test_bridge():
    counts = Counter()
    spans = []
    for role,m in builder('sanjiang_yu')():
        counts[role] += 1
        if role=='span' and abs(m.vertices[:,2].mean())<.1:
            spans.append(m.bounds[:,0])
    spans = np.array(sorted(spans,key=lambda a:a[0]))
    np.testing.assert_allclose(spans[:-1,1],spans[1:,0])
    assert spans[0,0]==-72 and spans[-1,1]==72
    assert (counts['arm'],counts['comb'],counts['lock'])==(150,60,300)
    assert counts['spire']==5 and counts['ring']==33*8 and counts['rib']==33*8*80
