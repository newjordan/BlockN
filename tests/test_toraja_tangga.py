from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toraja_tangga import fork, sail
from core.architecture.timber_monuments import builder


def fit(parts,w):
    # Match each corner of the flared seats to its key, including both waist arrises.
    for s,key in zip((-1,1),parts[2:]):
        for d,t,y in product((-.2,0,.2),(-1,1),(-.28,0)):
            point = [s*(.3+d),y,t*w*(1+4*abs(d))]
            mates = parts[:2] if not d else [parts[int(d<0)]]
            for m in [key,*mates]:
                assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('w',[.06,.09,.13])
def test_keys(w):
    parts = [m for _,m in fork(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.2**2*1.6)


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(.11*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_courses():
    grid = np.array([m.vertices for r,m in sail() if r!='crest']).reshape(80,60,8,3)
    for axis in (0,1):
        a = np.moveaxis(grid,axis,0)
        d = a[:-1,...,None,:]-a[1:,...,None,:,:]
        assert ((np.linalg.norm(d,axis=-1)<1e-8).sum(axis=(-2,-1))==4).all()


def test_stair():
    c = Counter(r for r,_ in builder('toraja_tangga')())
    assert c['fork']==c['mast']==c['spine']==63
    assert c['rib']==c['butterfly']==126
    assert c['tread']==230 and c['link']==56
