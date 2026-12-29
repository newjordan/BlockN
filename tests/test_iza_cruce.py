from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.iza_cruce import cage
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for i,(x,z) in enumerate(product((-d,d),repeat=2)):
        for m,h in [(parts[2*i],(30,31.2)),(parts[8+i%2],(30,30.6)),
                    (parts[11-i//2],(30.6,31.2))]:
            for a,b,y in product((-.16,.16),(-.16,.16),h):
                assert np.linalg.norm(m.vertices-[x+a,y,z+b],axis=1).min()<1e-9
        for j,r in enumerate((.16,.73)):
            for a,b,y in product((-.08,.08),(-r,r),(31.2,31.44)):
                assert np.linalg.norm(parts[2*i+j].vertices-[x+a,y,z+b],axis=1).min()<1e-9


@pytest.mark.parametrize('i,k',list(product(range(12),range(3))))
def test_damage(i,k):
    parts = [m for _,m in cage()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,4)


@pytest.mark.parametrize('d',[3,4,5])
def test_cage(d):
    parts = [m for _,m in cage(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*(1.2**2*30+.32**2*.5+
        .16*.24*(1.46-.32)+1.2*.84*(2*d+2-.84)))


def test_pilgrimage():
    c = Counter(r for r,m in builder('iza_cruce')())
    assert c['oak']==c['tusk']==20 and c['bearer']==c['return']==10
    assert c['clapper']==5 and c['seat']==160 and c['rib']==100
    assert c['ash']+c['silver']+c['slate']==28480
