from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.asante_ntumpan import STATIONS, veranda, drum
from core.architecture.timber_monuments import builder


def check(parts,p):
    for i,x in enumerate(STATIONS):
        fork,lower,upper = [m for _,m in parts[1+3*i:4+3*i]]
        for pin,a,y in ((lower,x-.28,9.4),(upper,x+.28,10)):
            for u,v,s in product((-1,1),repeat=3):
                for m,d in ((pin,.75),(fork,.6),(fork,.26),(parts[0][1],.26)):
                    assert np.linalg.norm(m.vertices-[a+u*p,y+v*p,s*d],axis=1).min()<1e-8


@pytest.mark.parametrize('p',[.06,.09,.12])
def test_pair(p):
    parts = list(veranda(p))
    check(parts,p)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(50*.52*1.4+9*(10*1.44-1.4*1.2*.52+2*.3*(2*p)**2))


@pytest.mark.parametrize('i,d',list(product([0,1,2,3,25,26,27],range(3))))
def test_damage(i,d):
    parts = list(veranda())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.09)


def test_school():
    assert all(m.is_volume for _,m in drum(0,0,0,2))
    c = Counter(r for r,m in builder('asante_ntumpan')())
    assert c['fork']==72 and c['peg']==144 and c['plate']==8
    assert c['shell']==c['hide']==168 and c['rail']==240
    assert sum(c[r] for r in ('straw','reed','honey'))==12800
