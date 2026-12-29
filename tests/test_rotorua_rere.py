from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.rotorua_rere import scarf, bent, waka
from core.architecture.timber_monuments import builder


def fit(parts,rake):
    for s,key in zip((-1,1),parts[2:]):
        for z,d in product((-.32,.32),(-.15,.15)):
            for beam,edge in zip(parts,(.2,.48)):
                for h in (.32,edge):
                    p = [s*(1+rake*z)+d,h,z]
                    for m in (beam,key):
                        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('rake',[.03,.08,.15])
def test_scarf(rake):
    parts = [m for _,m in scarf(rake)]
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(60*.64**2+2*.3*.28*.46)


@pytest.mark.parametrize('i,a',list(product(range(4),range(3))))
def test_damage(i,a):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_laminations():
    for x in (0,21,42):
        pieces = list(bent(x))
        for start in (0,82):
            post = pieces[start+1][1]
            ribs = [m.vertices for _,m in pieces[start+2:start+82]]
            for p in post.vertices[post.vertices[:,1]>0]:
                face = ribs[-4][ribs[-4][:,0]==p[0]]
                ends = [face[abs(face[:,2])==z,1].min() for z in (19,20)]
                assert p[1]==pytest.approx(np.interp(abs(p[2]),[19,20],ends))
            for a,b in zip(ribs,ribs[4:]):
                assert len(set(map(tuple,a)) & set(map(tuple,b)))==4


def test_strakes():
    panels = [m.vertices for r,m in waka() if r in ('red','ivory','hull')][:840]
    for a,b in zip(panels,panels[14:]):
        assert len(set(map(tuple,a)) & set(map(tuple,b)))==4


def test_fleet():
    c = Counter(r for r,_ in builder('rotorua_rere')())
    assert (c['drift'],c['thwart'],c['prow'],c['post'],c['rail'])==(14,189,182,58,1148)
