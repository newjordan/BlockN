from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.asante_kente import ridge_lock
from core.architecture.timber_monuments import builder


def fit(parts):
    fork, heel, tongue, lo, hi = parts
    for sign,beam,pin,y in ((-1,heel,lo,.15),(1,tongue,hi,.69)):
        for m,d in ((fork,.63),(beam,.3),(pin,.86)):
            for z,h,dx in product((-d,d),(y,y+.16),(-.08,.08)):
                p = [sign*(.3+.18*z)+dx,h,z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,z in product((-.72,.72),(-.3,.3)):
        for m in (heel,tongue):
            assert np.linalg.norm(m.vertices-[x,.5,z],axis=1).min()<1e-8


@pytest.mark.parametrize('idx,axis',list(product(range(5),range(3))))
def test_damage(idx,axis):
    parts = [m for _,m in ridge_lock()]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in ridge_lock()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.44*1.26*7.2+2.56*.6+2*.16**2*.46)


def test_palace():
    counts = Counter(r for r,_ in builder('asante_kente')())
    assert counts['fork']==counts['heel']==counts['tongue']==37
    assert counts['drift']==counts['post']==74 and counts['step']==42
    assert sum(counts[k] for k in ('straw','reed','hay'))==11840
