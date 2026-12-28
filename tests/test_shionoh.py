from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.shionoh import clamp, raft
from core.architecture.timber_monuments import builder


def fit(parts):
    for i,x in enumerate((-.54,.54)):
        cheek = parts[2+5*i]
        for j,s in enumerate((-1,1)):
            for p in product((x-.08,x+.08),(-.48,-.12),(s*.34,s*.74)):
                if not all(np.isclose(m.vertices,p).all(1).any() for m in (parts[j],cheek)):
                    return False
            lo,hi = parts[3+5*i+2*j:5+5*i+2*j]
            for u,z in product((-.34,.34),(s*.74,s*.9)):
                for key,y in ((lo,-.39),(hi,-.21),(lo,-.3+.16*u),(hi,-.3+.16*u)):
                    if not np.isclose(key.vertices,[x+u,y,z]).all(1).any():
                        return False
    return True


@pytest.mark.parametrize('part',range(12))
@pytest.mark.parametrize('axis',np.eye(3))
def test_clamp_damage(part,axis):
    parts = [m for _,m in clamp()]
    assert fit(parts)
    assert parts[0].volume==pytest.approx(15.46*.6*.4-2*.16*.36*.4)
    assert parts[2].volume==pytest.approx(.4*.6*.68+2*.16*(.36*.7-.16*.18))
    parts[part].apply_translation(axis*.035)
    assert not fit(parts)


@pytest.mark.parametrize('h',[-1.5,0,1.5])
def test_travel(h):
    for role,m in raft(h):
        a,b = m.bounds
        if role=='guide':
            assert (a[1],b[1])==pytest.approx((-6,2.3))
        if role=='float':
            assert b[1]==pytest.approx(h-.6)
        if role in ('fork','cheek'):
            assert [a[1],b[1]]==pytest.approx([h-.6,h])
            d = np.abs(m.vertices[:,[0,2]])
            d -= [14.5,6 if d[:,1].mean()<12 else 18]
            assert abs(d[:,1 if role=='fork' else 0]).min()==pytest.approx(.34)


def test_precinct():
    c = Counter(role for role,m in builder('shionoh')())
    assert c['float']==75 and c['guide']==c['stop']==24
    assert c['fork']==c['cheek']==48 and c['kusabi']>=192
    assert c['walk']==144 and c['mat']==2880
