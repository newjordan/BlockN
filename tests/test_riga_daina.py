from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.riga_daina import shoe, tree
from core.architecture.timber_monuments import builder


def fit(parts, travel):
    fork,slider,tusk = parts
    # The four corners on each tusk cross-section register at both cheek mouths.
    for x,y,z in tusk.vertices:
        for width in (.32,.84):
            p = [np.sign(x)*width,y,z]
            assert np.linalg.norm(fork.vertices-p,axis=1).min()<1e-8
    assert tusk.bounds[:,0]==pytest.approx([-1.08,1.08])
    slot = slider.vertices[np.abs(slider.vertices[:,2]-travel)<.8]
    assert np.unique(slot[:,0])==pytest.approx([-.32,.32])
    assert np.unique(slot[:,1])==pytest.approx([.36,.71,.95,1.48])
    assert np.unique(slot[:,2])==pytest.approx([travel-.36,travel+.36])
    assert slot[:,2].min()<=tusk.bounds[0,2] and slot[:,2].max()>=tusk.bounds[1,2]


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_displacement(part,axis):
    parts = [m for _,m in shoe()]
    fit(parts,0)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,0)


def test_slide():
    for d in np.linspace(-.24,.24,49):
        parts = [m for _,m in shoe(d)]
        fit(parts,d)
        assert all(m.is_volume for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(
            1.68*1.3*2-.64*.94*2+.64*1.12*3.2-.64*.48*.24+.48*.24**2)
    for d in (-.241,.241):
        with pytest.raises(ValueError):
            list(shoe(d))


def test_shell():
    for x in range(-40,41,10):
        pad,oak,fork,slider,tusk,*rest = [m for _,m in tree(x)]
        assert oak.bounds[1,1]==pytest.approx(fork.bounds[0,1])
        assert slider.bounds[1,1]==pytest.approx(rest[8].bounds[0,1])
        for arm in rest[18:]:
            for p in arm.vertices[arm.vertices[:,1].argsort()[-4:]]:
                assert min(abs(p[1]-np.interp(p[2],c.bounds[:,2],
                    sorted(c.vertices[:,1])[:4:2][::-1])) for c in rest[:18]
                    if c.bounds[0,2]<=p[2]<=c.bounds[1,2])<1e-8
    c = Counter(r for r,_ in builder('riga_daina')())
    assert c['fork']==9 and c['arm']==54 and c['bench']==2816
    assert c['arch']==3040 and c['pine']+c['honey']==23040
