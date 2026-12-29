from collections import Counter
import numpy as np
import pytest
from core.architecture.stirling_royal import pendant, members
from core.architecture.timber_monuments import builder


def audit(parts):
    beam,drop,*pins = parts
    for x,pin in zip((5.6,6.06),pins):
        for a in (x,x+.14):
            for b in (11.34,11.48):
                for s in (-1,1):
                    for m in (pin,beam,drop):
                        assert np.linalg.norm(m.vertices-[a,b,s*.19],axis=1).min()<1e-9
                    for m in (pin,drop):
                        assert np.linalg.norm(m.vertices-[a,b-.008,s*.11],axis=1).min()<1e-9


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in pendant()]
    audit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts)


def test_missing_draw_and_stock():
    parts = [m for _,m in pendant()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((5.8*.9+1.16*1.35)*.76+2*.14**2*.34)
    pin = parts[-1]
    pin.vertices[abs(pin.vertices[:,2])<.12,1] += .008
    with pytest.raises(AssertionError):
        audit(parts)


def test_precinct():
    assert builder('stirling_royal') is members
    c = Counter(role for role,_ in members())
    assert c['floor']==5 and c['collar']==53
    assert c['hammer']==c['pendant']==c['queen']==106 and c['peg']==212
    assert c['bow']==2544
