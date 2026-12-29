from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kanazawa_matsu import castle_head, bridge
from core.architecture.timber_monuments import builder


def fit(parts):
    post, beam, cross, *pins = parts
    for i,pin in enumerate(pins):
        s = -.37 if i<2 else .37
        low = i%2
        for dx,dy in product((-.05,.05),(0,.12)):
            for m,d in ((pin,.7),(post,.54),(cross if low else beam,.2)):
                for end in (-d,d):
                    point = [s+dx,.48-.36*low+dy,end]
                    if low:
                        point.reverse()
                    assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    for x,z in product((-.2,.2),repeat=2):
        for m in (beam,cross):
            assert np.linalg.norm(m.vertices-[x,.36,z],axis=1).min()<1e-8


@pytest.mark.parametrize('index,axis',list(product(range(7),range(3))))
def test_damage(index,axis):
    parts = [m for _,m in castle_head()]
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_joint():
    parts = [m for _,m in castle_head()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.08**2*5.72+2*(4-1.08)*.4*.72+4*.1*.12*.32)


def test_walk():
    deck = [m for role,m in bridge() if role=='tread']
    assert len(deck)==144
    for a,b in zip(deck,deck[1:]):
        assert np.allclose(a.vertices[1::2],b.vertices[::2])
    assert deck[0].bounds[0,1]==pytest.approx(1.8)
    assert max(m.bounds[1,1] for m in deck)==pytest.approx(5)


def test_garden():
    c = Counter(r for r,_ in builder('kanazawa_matsu')())
    assert c['hashira']==55 and c['highpin']==c['lowpin']==110
    assert c['stay']==c['branch']==360 and c['tatami']==216 and c['coffer']==220
