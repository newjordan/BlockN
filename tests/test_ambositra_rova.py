from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.ambositra_rova import console
from core.architecture.timber_monuments import builder


def fit(parts,f):
    ledger,arm,pin = [m.vertices for _,m in parts]
    for s in (-1,1):
        for z,y in product((-.4,.6),(-.56,0)):
            for v in (ledger,arm):
                assert np.linalg.norm(v-[s*(.29+f*(.6-z)),y,z],axis=1).min()<1e-8
        for z in (-.09,.09):
            for v,y in ((arm,0),(pin,0),(ledger,-1),(pin,-1.12)):
                assert np.linalg.norm(v-[s*.09,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('f',[.12,.22,.31])
def test_housing(f):
    parts = list(console(f))
    fit(parts,f)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(4*1.2+.58*3*.56+.18**2*.12)
    assert parts[1][1].volume==pytest.approx((4*.58+f-.18**2)*.56)


@pytest.mark.parametrize('i,d',list(product(range(3),repeat=2)))
def test_damage(i,d):
    parts = list(console())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.22)


def test_citadel():
    counts = Counter()
    for role,m in builder('ambositra_rova')():
        if role in ('amber','rust'):
            assert m.euler_number==-8
        counts[role]+=1
    assert counts['drift']==counts['rose']==counts['ledger']==210
    assert counts['amber']+counts['rust']==2160
    assert counts['horn']==20 and counts['tread']==300
