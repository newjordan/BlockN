from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.roros_slede import runner, members
from core.architecture.timber_monuments import builder


def check(parts,draw):
    fork,blade,*pins = parts
    assert np.allclose(fork.bounds,[[-10,-.5,-.48],[1.5,.5,.48]])
    assert np.allclose(blade.bounds,[[-1.5,-.5,-.48],[10,.5,.48]])
    for s,pin in zip((-1,1),pins,strict=True):
        for m,levels in ((fork,(-.48,-.19,.19,.48)),(blade,(-.19,.19)),
                         (pin,(-.72-1.3*draw,.72-1.3*draw))):
            for z,y,w in product(levels,(-.17,.17),(-.12,.12)):
                corner = [s*(.7-z/3)+w,y,z]
                assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-9
        for x,y,z in product((-1.5,1.5),(-.5,.5),(-.19,.19)):
            for m in (fork,blade):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('step',range(27))
def test_withdrawal(step):
    parts = [m for _,m in runner(step/26)]
    check(parts,step/26)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(20*.96+2*.24*.34*(1.44-.96))
    if step==26:
        assert all(m.bounds[1,2]<-.48 for m in parts[2:])


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in runner()]
    parts[i].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,0)


def test_wrong_rake():
    parts = [m for _,m in runner()]
    parts[-1].vertices[:,2] *= -1
    parts[-1].invert()
    with pytest.raises(AssertionError):
        check(parts,0)


def test_palace():
    assert builder('roros_slede') is members
    n = Counter(r for r,_ in members())
    assert n['fork']==n['blade']==n['king']==85
    assert n['pin']==n['mast']==170
    assert n['ski']==3850 and n['rafter']==1470 and n['seat']==2800
