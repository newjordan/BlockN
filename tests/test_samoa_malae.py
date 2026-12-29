from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.samoa_malae import socket, sector, W
from core.architecture.timber_monuments import builder


def fit(parts):
    seat,hook,*bands = parts
    for x,y in product((-.053,.053),(12.4,12.75)):
        for m in (seat,hook):
            assert np.linalg.norm(m.vertices-[x*4.15,y,4.15],axis=1).min()<1e-9
    for band,pair in zip(bands,[(3.8,3.94),(4.55,4.69)],strict=True):
        for x,y,z in product((-.105,.105),(12,13.2),pair):
            for m in (seat,band):
                assert np.linalg.norm(m.vertices-[x*z,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('idx,axis',list(product(range(4),range(3))))
def test_damage(idx,axis):
    parts = [m for _,m in socket()]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_rebated_stock():
    parts = [m for _,m in socket()]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(W*(16*1.2+.2*(3.94**2-3.8**2+4.69**2-4.55**2)))


def test_continuous_ribs():
    parts = list(sector(0))
    ribs = [m for role,m in parts if role=='rib']
    def face(m,z):
        return sorted(map(tuple,m.vertices[m.vertices[:,2]==z]))
    for j,(a,b) in enumerate(zip(ribs,ribs[1:])):
        z = 5.5+j*.5
        assert len(face(a,z))==4
        np.testing.assert_allclose(face(a,z),face(b,z))
    assert np.allclose(np.array(face(ribs[0],5))[:,0],[-.265,-.265,.265,.265])
    lintel = next(m for role,m in parts if role=='lintel')
    for z in (14.5,15):
        assert max(y for _,y,_ in face(lintel,z))==pytest.approx(min(y for _,y,_ in face(ribs[19],z)))


def test_crescent():
    c = Counter(r for r,m in builder('samoa_malae')())
    assert c['socket']==c['hook']==120 and c['sennit']==240
    assert c['rib']==2640 and c['batten']==2640
    assert c['straw']+c['palm']+c['reed']==16560
