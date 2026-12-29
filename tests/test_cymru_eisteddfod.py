from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.cymru_eisteddfod import saddle, bent, members
from core.architecture.timber_monuments import builder


def fit(parts):
    for s,head,key in [(-1,*parts[1:3]),(1,*parts[3:])]:
        for d,z in product((-1,1),(-.22,.22)):
            for m in (parts[0],head):
                for y in (0,.92):
                    assert np.linalg.norm(m.vertices-[s+d*.28,y,z],axis=1).min()<1e-8
        for d in (-1,1):
            for m,r in [(parts[0],.55),(head,.22),(key,.85)]:
                for z in (-r,r):
                    for y in (.32,.58+s*.14*z):
                        assert np.linalg.norm(m.vertices-[s+d*.14,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in saddle()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts)


def test_oak():
    parts = [m for _,m in saddle()]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(3.4*.92*1.1+2*(.5*.72+.56*.44*.22+.28*.26*.6))


@pytest.mark.parametrize('draw',np.linspace(0,1.5,31))
def test_extraction(draw):
    parts = list(saddle(draw))
    for s,(_,key) in zip((-1,1),parts[2::2]):
        x,y,z = key.vertices.T
        assert np.allclose(.58+s*.14*z[y>.32]-y[y>.32],.14*draw)
        assert (s*z).min()==pytest.approx(draw-.85)
        if draw>1.4:
            assert (s*z).min()>.55


@pytest.mark.parametrize('h',[22,27,32])
def test_shoulders(h):
    items = list(bent(h))
    for head,blade in zip([m for r,m in items if r=='head'],[m for r,m in items if r=='blade']):
        for p in blade.vertices[np.isclose(blade.vertices[:,1],h-.5)]:
            assert np.linalg.norm(head.vertices-p,axis=1).min()<1e-8
        assert blade.is_volume


def test_palace():
    assert builder('cymru_eisteddfod') is members
    c = Counter(r for r,_ in members())
    assert c['saddle']==73 and c['wedge']==c['blade']==146
    assert c['string']==460 and c['stage']==35 and c['bench']==200
    assert c['rafter']==8460 and c['slate']+c['stripe']==8540
