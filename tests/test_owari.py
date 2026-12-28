from collections import Counter
import numpy as np
import pytest
from core.architecture.owari import bow, wave, TIERS
from core.architecture.timber_monuments import builder


def socket(parts):
    for j,m in enumerate(parts):
        for x in (.66,.84):
            y = 10+(1-2*(x-.5))*wave(18,.5)+2*(x-.5)*wave(18,1)
            for z in (-.09,.09):
                for v in ((-.14,.72) if j==3 else (.24*j,.24*(j+1))):
                    if not np.any(np.all(np.isclose(m.vertices,[x,y+v,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in bow(18,10) if m.bounds[0,0]<.75<m.bounds[1,0]]
    assert len(parts)==4 and socket(parts)
    parts[index].apply_translation(axis*.025)
    assert not socket(parts)


@pytest.mark.parametrize('r,d,h',TIERS)
def test_stagger(r,d,h):
    parts = list(bow(r,h))
    seams = {}
    for role in ('heart','back','soffit'):
        ply = [m for name,m in parts if name==role]
        seams[role] = {m.bounds[1,0] for m in ply[:-1]}
        assert sum(m.volume for m in ply)==pytest.approx(.24*(2*r*.64-4*r/3*.18**2))
    assert seams['back']==seams['soffit'] and seams['heart'].isdisjoint(seams['back'])
    for name,m in parts:
        if name=='drift':
            assert m.volume==pytest.approx(.86*.18**2)
            assert min(abs(m.centroid[0]-s) for s in seams['heart']|seams['back'])==pytest.approx(.75)


def test_gate():
    c = Counter(role for role,m in builder('owari')())
    assert c['drift']==24*11+16*9+8*7
    assert c['kawara']==72*64+48*52+24*40
    assert c['post']==30+20+6 and c['paper']==72*9 and c['tread']==14
