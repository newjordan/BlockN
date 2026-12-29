from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kerimaki_sade import hammer, ray, turn, STEP
from core.architecture.timber_monuments import builder


def fit(parts):
    beam,post,*dogs = parts
    def contact(mesh,point):
        assert np.linalg.norm(mesh.vertices-point,axis=1).min()<1e-8
    for z,dog in zip((8.7,9.3),dogs):
        for x,y,d in product((-.26,.26),(21,22),(-.14,.14)):
            for mesh in (beam,post):
                contact(mesh,[x,y,z+d])
        for x,y,d in product((-.26,.26),(20.66,21),(-.08,.08)):
            contact(post,[x,y,z+d])
        for x,y,d in product((-.55,.6),(20.66,21),(-.08,.08)):
            contact(dog,[x if z<9 else -x,y,z+d])


@pytest.mark.parametrize('idx,axis',list(product(range(4),range(3))))
def test_damage(idx,axis):
    parts = [m for _,m in hammer()]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in hammer()]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        5.6*.92+5*.92*1.2+2*(.52*.28*.6+.16*(.34*.88+.06*.25)))


def test_flashing():
    strips = [next(turn(ray(i*STEP),i*STEP))[1] for i in range(32)]
    for a,b in zip(strips,strips[1:]+strips[:1]):
        distance = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
        assert (distance<1e-8).sum()==4
    assert all(m.is_volume for _,m in ray(0))


def test_cross():
    c = Counter(r for r,_ in builder('kerimaki_sade')())
    assert c['hammer']==c['beam']==32 and c['dog']==64
    assert c['rib']==768 and c['pew']==272
    assert c['ash']+c['blue']+c['slate']==19712
