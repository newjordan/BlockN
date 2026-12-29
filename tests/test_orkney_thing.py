from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.orkney_thing import floor
from core.architecture.timber_monuments import builder


def fit(parts,d):
    keel,oak,left,right = parts
    def hit(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,key in [(-1,left),(1,right)]:
        for x,y,z in product((.24,.62),(15,16),(-.25,.25)):
            hit(keel,s*x,y,z)
            hit(oak,s*x,y,z)
        for x,z in product((.32,.54),(-.25,.25)):
            for m in (oak,key):
                hit(m,s*x,16,z)
                hit(m,s*x,16.3+s*d*z,z)


@pytest.mark.parametrize('draft',[.04,.09,.16])
def test_stock(draft):
    parts = [m for _,m in floor(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(3.2+3*.8+2*(.38*.5*.6+.22*.3*1.18))


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in floor()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_ring():
    counts = Counter(role for role,_ in builder('orkney_thing')())
    assert counts['keel']==counts['floor']==136
    assert counts['tusk']==counts['mast']==272
    assert counts['rib']==4352
    assert counts['sea']+counts['tar']==17408
