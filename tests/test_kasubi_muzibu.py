from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture import kasubi_muzibu as hall
from core.architecture.timber_monuments import builder


def fit(parts,w):
    post,upper,lower,*ties = parts
    def check(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,z in product((-.34,.34),(9.78,10.22)):
        check(upper,x,10.2,z)
        check(lower,x,10.2,z)
        check(post,np.sign(x)*.38,10,z)
    for tie,a in zip(ties,(-.22,.22-w)):
        for x,y,z in product((a,a+w),(9.76-w,9.76),(9.58,10.42)):
            check(post,x,y,z)
            check(tie,x,y,z)


@pytest.mark.parametrize('w',[.06,.09,.14])
def test_lap(w):
    parts = [m for _,m in hall.fork(10,10,w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,2,2,0,0]
    assert parts[0].volume==pytest.approx(.76*(.84*10+.4*.18)-2*w*w*.84)
    assert sum(m.volume for m in parts[1:3])==pytest.approx(20*hall.T*.44*.4)
    assert parts[3].volume==pytest.approx(w*((.64+2*w)*(.84+2*w)-.64*.84))


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_slip(i,k):
    parts = [m for _,m in hall.fork(10,10)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_rings():
    assert builder('kasubi_muzibu') is hall.members
    counts = Counter()
    rings = {role:[] for role in ('upper','lower','palm')}
    for role,m in hall.members():
        counts[role] += 1
        if role in rings:
            rings[role].append(set(map(tuple,m.vertices.round(7))))
    assert counts['fork']==72 and counts['bark']==144 and counts['rib']==960
    assert counts['palm']==24*52
    for role,segments in rings.items():
        step = 52 if role=='palm' else 3
        other = segments if role=='palm' else rings['lower'] if role=='upper' else None
        if other:
            for j,points in enumerate(segments):
                assert len(points & other[(j+step)%len(other)])==(4 if role=='palm' else 6)
