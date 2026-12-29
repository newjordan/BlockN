from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.svan_krili import crib, mantle
from core.architecture.timber_monuments import builder


def fit(parts,w):
    # Probe all nine horizontal contact patches at every crossing, both faces.
    for i,k in product(range(2),repeat=2):
        for a,b in product((-.27,0,.27),repeat=2):
            x,z = 12*i-6+a,12*k-6+b
            y = .2*(1+int(abs(a)<w)+int(abs(b)<w))
            for m,sign in [(parts[2*k],1),(parts[2*i+1],-1)]:
                f = m.triangles[m.face_normals[:,1]*sign>.99]
                hits = f[((f.min(1)[:,[0,2]]<[x,z])&(f.max(1)[:,[0,2]]>[x,z])).all(1)]
                assert len(hits) and np.allclose(hits[:,:,1],y)


@pytest.mark.parametrize('w',[.08,.14,.22])
def test_crossings(w):
    parts = [m for _,m in crib(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*(14-.72)*.72*.8)


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in crib()]
    parts[i].apply_translation(np.eye(3)[axis]*.17)
    with pytest.raises(AssertionError):
        fit(parts,.14)


def test_snow_seams():
    grid = np.array([m.vertices for _,m in mantle(45)]).reshape(17,36,8,3)
    for axis in (0,1):
        a = np.moveaxis(grid,axis,0)
        d = a[:-1,...,None,:]-a[1:,...,None,:,:]
        assert ((np.linalg.norm(d,axis=-1)<1e-8).sum(axis=(-2,-1))==4).all()


def test_assembly():
    c = Counter(r for r,_ in builder('svan_krili')())
    assert c['hook']==c['return']==51*6
    assert c['gold']==9+51*8 and c['seat']==384
    assert c['rib']==9*4*17 and c['tie']==51*5
