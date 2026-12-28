from collections import Counter
import numpy as np
import pytest
from core.architecture.ripolles import chain, scarf, SCALES
from core.architecture.timber_monuments import builder


def fit(parts,a):
    heel,nose,key = [m for _,m in parts]
    for s in (-1,1):
        for z in (-.28,.28):
            for m in (heel,nose):
                assert np.linalg.norm(m.vertices-[s*1.5,chain(a,1.5)+.67,z],axis=1).min()<1e-8
            for m,y in ((heel,.21),(nose,.45)):
                assert np.linalg.norm(m.vertices-[s*.16,chain(a,.16)+y,z],axis=1).min()<1e-8
    h = chain(a,.16)
    assert np.allclose(key.bounds,[[-.16,h+.21,-.55],[.16,h+.45,.55]])


@pytest.mark.parametrize('a',sorted(set(SCALES)))
@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(a,index,axis):
    parts = list(scarf(a))
    fit(parts,a)
    parts[index][1].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts,a)


@pytest.mark.parametrize('a',sorted(set(SCALES)))
def test_union(a):
    parts = list(scarf(a))
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(4*.56+.54*.32*.24)
    assert chain(a,8)==8


def test_hall():
    c = Counter(r for r,_ in builder('ripolles')())
    assert c['heel']==c['nose']==c['elm']==c['tie']==126
    assert c['post']==147 and c['arch']==6048 and c['bench']==384
    assert c['slate']+c['pine']+c['blue']==39432
