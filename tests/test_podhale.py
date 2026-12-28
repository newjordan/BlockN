from collections import Counter
import numpy as np
import pytest
from core.architecture.podhale import crown
from core.architecture.timber_monuments import builder


def audit(parts):
    # All hewn pieces are orthogonal. A positive common volume means failed seating.
    low, high = np.array([m.bounds for _,m in parts]).transpose(1,0,2)
    overlap = np.minimum(high[:,None],high)-np.maximum(low[:,None],low)
    assert not np.triu((overlap>1e-8).all(axis=2),1).any()
    for i,(role,m) in enumerate(parts):
        if role in ('plate','lap'):
            partner = 'lap' if role=='plate' else 'plate'
            assert any(r==partner and abs(overlap[i,j,1])<1e-8 and
                       min(overlap[i,j,[0,2]])>.799999 for j,(r,_) in enumerate(parts))
        if role=='drop':
            ends = [j for j,(r,_) in enumerate(parts) if r=='ear' and
                    abs(overlap[i,j,1])<1e-8 and overlap[i,j,0]>.109999 and overlap[i,j,2]>.399999]
            assert len(ends)==(4 if high[i,1]-low[i,1]>1 else 2)
        if role=='bearer':
            assert max(abs(low[i,2]),abs(high[i,2]))==pytest.approx(.4)
        if role=='cotter':
            contacts = (overlap[i,:,1]>-1e-8)&(overlap[i,:,0]>0)&(overlap[i,:,2]>0)
            assert {'drop','tie' if low[i,1]>10 else 'bearer'} <= {parts[j][0] for j in np.flatnonzero(contacts)}


def test_crown():
    parts = list(crown())
    audit(parts)
    # Union of crossed logs, less four through holes per level.
    volume = sum(m.volume for role,m in parts if role not in ('drop','ear','cotter'))
    assert volume == pytest.approx((24+8-1.6)*.8**2+10*.8*.5-4*.4**2*1.3)
    assert sum(role=='cotter' for role,_ in parts)==8


@pytest.mark.parametrize('role,axis', [('lap',1),('horn',2),('plate',1),('drop',0),
                                       ('ear',0),('cotter',0),('cotter',1),('bearer',2)])
@pytest.mark.parametrize('index', [0,-1])
def test_displacement(role,axis,index):
    parts = list(crown())
    m = [m for r,m in parts if r==role][index]
    m.apply_translation(np.eye(3)[axis]*(.03 if index==0 else -.03))
    with pytest.raises(AssertionError):
        audit(parts)


def test_precinct():
    counts = Counter(r for r,_ in builder('podhale')())
    assert counts['ridge']==5 and counts['post']==120 and counts['lap']==120
    assert counts['cotter']==480 and counts['rafter']==7280 and counts['spindle']==2880
    assert counts['kawara']+counts['larch']+counts['copper']==29120
