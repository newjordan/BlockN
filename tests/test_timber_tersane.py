from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.timber_tersane import cradle
from core.architecture.timber_monuments import builder


def fits(parts):
    bed,left,pin,right,key = parts
    def corner(m,p):
        return np.min(np.linalg.norm(m.vertices-p,axis=1))<1e-8
    for s,jaw,tusk in [(-1,left,pin),(1,right,key)]:
        for x,y,z in product([3.65,4.55],[.55,1.05],[-.22,.22]):
            if not all(corner(m,[s*x,y,z]) for m in [jaw,bed]):
                return False
        for y,z in product([.55,1.05],[-.09,.09]):
            for x in (4.55,4.75+.1*(y-.8)):
                if not corner(bed,[s*x,y,z]):
                    return False
                if not all(corner(tusk,[s*(x+(.1*(h-y) if x>4.6 else 0)),h,z]) for h in (.22,1.52)):
                    return False
    return True


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    parts = [m for _,m in cradle()]
    assert fits(parts)
    parts[i].apply_translation(axis*.03)
    assert not fits(parts)


def test_stock():
    bed,jaw,key,*_ = [m for _,m in cradle()]
    assert bed.volume==pytest.approx(7.3*.8*.9+2*(1.55*.5*.44-.2*.5*.18))
    assert jaw.volume==pytest.approx(.9*(1.6*1.08-.5*.44))
    assert key.volume==pytest.approx(1.3*.207*.18)


def test_arsenal():
    c = Counter(r for r,m in builder('timber_tersane')())
    assert c['jaw']==c['tusk']==102 and c['bed']==51
    assert c['arch']==1254 and c['kawara']==10032
    assert c['rib']==1980 and c['strake']==1152
