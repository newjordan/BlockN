from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chiloe_cartabon import knee, side, STATIONS


def engagement(parts,d):
    crook,post,beam,low,high = parts
    for member,pin,x,y in [(post,low,9.5,7.2),(beam,high,6.2,10.5)]:
        for a,b,s in product((-d,d),(-d,d),(-1,1)):
            for mesh,depth in [(crook,.2),(member,.2),(member,.45),(pin,.45),(pin,.2)]:
                assert np.linalg.norm(mesh.vertices-[x+a,y+b,s*depth],axis=1).min()<1e-8


@pytest.mark.parametrize('d',[.06,.1,.16])
def test_bores(d):
    parts = [m for _,m in knee(d)]
    engagement(parts,d)
    for m in parts:
        assert m.is_volume and m.body_count==1
        assert (m.face_normals[np.isclose(m.triangles_center[:,2],.45),2]>.999).all()
    # Both flush tongues restore the mortises, only pin ends add stock.
    full = sum(m.volume for _,m in knee(.1))-.6*.2**2
    assert sum(m.volume for m in parts)==pytest.approx(full+.6*(2*d)**2)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in knee()]
    parts[i].apply_translation(np.eye(3)[k]*.04)
    with pytest.raises(AssertionError):
        engagement(parts,.1)


def test_vault():
    parts = list(side())
    counts = Counter(r for r,_ in parts)
    assert len(STATIONS)*2*counts['crook']==50
    assert counts['drift']==2 and counts['rib']==40
    ribs = [m for r,m in parts if r=='rib']
    for a,b in zip(ribs,ribs[1:]):
        assert sum(np.linalg.norm(b.vertices-p,axis=1).min()<1e-8 for p in a.vertices)==4
    assert ribs[-1].bounds[0,1]==pytest.approx(dict(parts)['hammer'].bounds[1,1])
    assert ribs[0].bounds[1,1]==pytest.approx(17.68)
