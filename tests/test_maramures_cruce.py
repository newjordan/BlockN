from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.maramures_cruce import scarf, ring
from core.architecture.timber_monuments import builder


def fit(parts,d):
    west,east,*dogs = parts
    for s,dog in zip((-1,1),dogs):
        for x,z in product((s*.8,s*1.),(-.1,.1)):
            for m,levels in [(west,[0,.5+s*d]),(east,[.5+s*d,1]),(dog,[0,1])]:
                for y in levels:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
        for m,x in product([west,east],[.6,1.2,2]):
            y = .5+s*d*(1 if x<2 else -1)
            assert np.linalg.norm(m.vertices-[s*x,y,.48],axis=1).min()<1e-8


@pytest.mark.parametrize('d',[.1,.2,.3])
def test_splays(d):
    parts = [m for _,m in scarf(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,-2,2,2]
    assert sum(m.volume for m in parts)==pytest.approx(9.6)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(.06*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.2)


def test_miters():
    course = list(ring(42,.5,3.4,3,16))
    for a,b in zip(course,course[1:]+course[:1]):
        assert a.is_volume
        assert (np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)<1e-8).sum()==4


def test_procession():
    c = Counter(role for role,m in builder('maramures_cruce')())
    assert c['west']==c['east']==24 and c['dog']==48
    assert c['slate']+c['shake']==12480 and c['rib']==338
    assert c['kawara']+c['patina']==3200 and c['bronze']==864


def test_bearing_contacts():
    parts = list(builder('maramures_cruce')())
    ribs = np.vstack([m.vertices for r,m in parts if r=='rib'])
    ties = np.vstack([m.vertices for r,m in parts if r=='tie'])
    for r,m in parts:
        if r in ('seat','king'):
            for x,y,z in m.vertices:
                # Support from tie plane; top follows the two adjoining rafter slopes.
                if y<11.41:
                    assert y==ties[:,1].max() and abs(z)<=9.4
                else:
                    a = int(abs(z))
                    def underside(j):
                        return ribs[(ribs[:,0]==x)&(abs(ribs[:,2])==j),1].min()
                    assert y==pytest.approx(underside(a)+(abs(z)-a)*(underside(a+1)-underside(a)))
