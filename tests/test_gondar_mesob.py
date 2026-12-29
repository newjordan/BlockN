from collections import Counter
from itertools import product
import pytest
import numpy as np
from core.architecture.gondar_mesob import crown,T
from core.architecture.timber_monuments import builder


def register(parts,p):
    for key,s,h in zip(parts[2:],(-1,1),(8.23,8.68)):
        for x,y in product((-.1,.1),(h,h+.18)):
            for mesh,d in zip([*parts[:2],key],[.6,.34,.99]):
                for z in (-d,d):
                    assert np.linalg.norm(mesh.vertices-[x+s*p*z,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in crown(9,8)]
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        register(parts,.18)


@pytest.mark.parametrize('p',[.1,.18,.24])
def test_stock(p):
    parts = [m for _,m in crown(9,8,p)]
    register(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    # Integrate mitred width 2T(9-z) against the pitched head 1.48+.55z.
    stock = 2*T*(9*1.48*1.2-.55*2*.6**3/3)+7*1.14*1.02+2*.2*.18*.78
    assert sum(m.volume for m in parts)==pytest.approx(stock)


def test_feast():
    c = Counter(role for role,m in builder('gondar_mesob')())
    assert c['drum']==c['eucalyptus']==128
    assert c['key']==256 and c['rib']==1280
    assert c['bench']==144 and c['tread']==64
