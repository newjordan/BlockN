from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.torshavn_olav import bent
from core.architecture.timber_monuments import builder


def fit(parts):
    tie = parts[0]
    for s,n in [(-1,1),(1,5)]:
        knee,strut,a,b = parts[n:n+4]
        def meets(m,p):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for x,y,z in product([4,4.5],[9,9.2],[-.6,.6]):
            for m in (tie,knee):
                meets(m,[s*x,y,z])
        for p in strut.vertices:
            if p[1]==6:
                assert abs(p[0])<=7 and np.isclose(abs(p[0]-s*7.0),0,atol=.22+1e-9)
            else:
                assert p[1]==8.5 and 4<=abs(p[0])<=4.5
            assert abs(p[2])==pytest.approx(.12)
        for w in (a,b):
            for x,y,z in w.vertices:
                for h in (9.2,9.8):
                    meets(tie,[x if s*x<8.1 else x+s*.1*(h-y),h,z])
                    meets(knee,[8*s,h,z])


@pytest.mark.parametrize('part,axis',list(product(range(9),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in bent()]
    fit(parts)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts)


def test_closure():
    parts = [m for _,m in bent()]
    assert all(m.is_volume for m in parts)
    # Full shaft and crossbar envelopes plus projecting knees and keyed heads.
    assert sum(m.volume for m in parts)==pytest.approx(
        2*(10.4+3*.5+.11*2*2.5*.24/1.2)*1.2+14*1.2+4*(.6*.6*.3+.74*.2*.18))
    with pytest.raises(AssertionError):
        fit([m for _,m in bent(0)])


def test_regatta():
    c = Counter(r for r,_ in builder('torshavn_olav')())
    assert c['thwart']==85 and c['knee']==170 and c['wedge']==340
    assert c['stripe']+c['clinker']==5040
    assert c['moss']+c['sod']+c['grass']==23760
