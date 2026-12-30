from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.petajavesi_holvi import pendentive, crossing, turn


def seats(logs,d):
    for j,(lower,upper) in enumerate(zip(logs,logs[1:])):
        for s,t,u,v in product((-1,1),(-1,1),(-1,1),(0,d)):
            p = [12.75-.5*j+s*.16,21.6+j*.6+v,t*.67+u*.33]
            for log in (lower,upper):
                assert np.linalg.norm(log.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('d',[.08,.16,.24])
def test_ridges(d):
    logs = [m for _,m in pendentive(d)]
    seats(logs,d)
    assert all(m.is_volume and m.body_count==1 for m in logs)
    assert sum(m.volume for m in logs)==pytest.approx(7*1.3*.6*2*(1.25+3*.46))


@pytest.mark.parametrize('i,k',list(product(range(7),range(3))))
def test_damage(i,k):
    logs = [m for _,m in pendentive()]
    logs[i].apply_translation(np.eye(3)[k]*.05)
    with pytest.raises(AssertionError):
        seats(logs,.16)


def test_crossing():
    parts = list(crossing())
    counts = Counter(r for r,_ in parts)
    assert counts['lamina']==576 and counts['spring']==8
    assert counts['sap']==16 and counts['heart']==12
    rings = [m for r,m in parts if r=='spring']
    for m,n in zip(rings,rings[1:]+rings[:1]):
        assert sum(np.linalg.norm(n.vertices-p,axis=1).min()<1e-8 for p in m.vertices)==4
    for _,m in turn(((r,m) for r,m in parts if r=='sap'),-1):
        if np.isclose(m.bounds[1,1],25.2) and m.centroid[0]>9:
            assert m.bounds[0,0]<9.5 and m.bounds[1,0]>10.5
    for r,m in parts:
        if r=='lamina':
            assert 25.85-1e-8<=m.bounds[0,1]<m.bounds[1,1]<=36.47+1e-8
