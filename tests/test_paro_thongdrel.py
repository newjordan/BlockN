from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.paro_thongdrel import corbel, textile
from core.architecture.timber_monuments import builder


def check(parts,p):
    for i,(_,m) in enumerate(parts):
        for z in ((-1,.65) if i<3 else [(-1,.65)[i-3]]):
            for x,d,h in product((-p,p),(-p,p),(.5*i,.5*i+.5) if i<3 else (-.18,1.5)):
                assert np.linalg.norm(m.vertices-[x,h,z+d],axis=1).min()<1e-8
        if i<3:
            for x,z in product((-.42,.42),(1,1.35)):
                for h in ([.5*i+.12] if i else [])+([.5*i+.62] if i<2 else []):
                    assert np.linalg.norm(m.vertices-[x,h,z],axis=1).min()<1e-8


@pytest.mark.parametrize('p',[.07,.1,.14])
def test_shear_steps(p):
    parts = list(corbel(p))
    check(parts,p)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(.84*.5*15+2*.18*(2*p)**2)


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = list(corbel())
    parts[i][1].apply_translation(.05*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.1)


def test_festival():
    c = Counter(role for role,_ in builder('paro_thongdrel')())
    assert c['drift']==264 and c['jade']==132 and c['tread']==300 and c["string"]==24
    assert len(list(textile()))==49*57+4
    assert c['rim']+c['copper']==3*(2*sum(48-j+24-j for j in range(23))+1)
