from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sapanta import hanger
from core.architecture.timber_monuments import builder


def fitted(parts):
    post,arm,key = parts
    def has(mesh,p):
        return np.linalg.norm(mesh.vertices-p,axis=1).min()<1e-8
    for x,y,z in product((-.16,.16),(-.22,.22),(5.65,6.35)):
        if not all(has(m,[x,y,z]) for m in (post,arm)):
            return False
    for x,s in product((-.09,.09),(-1,1)):
        for m,h in [(arm,.22*s),(key,.51*s)]:
            if not all(has(m,[x,h,z]) for z in (6.35,6.55+.14*h)):
                return False
    return True


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(i,axis):
    parts = [m for _,m in hanger()]
    assert fitted(parts)
    parts[i].apply_translation(axis*.025)
    assert not fitted(parts)


def test_draw():
    post,arm,key = [m for _,m in hanger()]
    assert key.volume==pytest.approx(.18*1.02*.2)
    assert arm.volume==pytest.approx(.56*.68*4.75+.32*.44*1.23-.18*.44*.2)
    assert post.volume==pytest.approx(.7*.7*5.7-.32*.44*.7)
    # Remaining gap as the taper descends to full bearing.
    for lift in np.linspace(0,.28,15):
        y,z = key.vertices[key.vertices[:,2]>6.4,1:].T
        edge = np.polyfit(y+lift,z,1)
        for h in (-.22,.22):
            assert 6.55+.14*h-np.polyval(edge,h)==pytest.approx(.14*lift)


def test_court():
    c = Counter(r for r,m in builder('sapanta')())
    assert c['key']==c['post']==c['bronze']==c['clapper']==96
    assert c['gold']==10 and c['spar']==560
    assert sum(c[r] for r in ('ash','smoke','slate'))==25216
