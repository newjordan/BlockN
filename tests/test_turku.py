from collections import Counter
import numpy as np
import pytest
from core.architecture.turku import carriage, walk
from core.architecture.timber_monuments import builder


def fitted(parts):
    rail,fork,*eyes = parts
    r,f = rail.bounds,fork.bounds
    centers = np.array([m.bounds.mean(0) for m in eyes])
    return (np.isclose(r[:,0].mean(),f[:,0].mean()) and np.isclose(r[1,1],f[1,1]-.3)
            and abs(r[:,2].mean()-f[:,2].mean())<=44
            and np.allclose(centers[:,2],f[:,2].mean())
            and np.allclose(centers[:2,1],f[1,1]+.33)
            and np.isclose(centers[:,0].mean(),f[:,0].mean())
            and np.allclose(np.linalg.norm(centers-np.roll(centers,1,0),axis=1),.66))


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    p = [m for _,m in carriage(44*d[2]*(-1 if not i else 1))]
    assert fitted(p)
    p[i].apply_translation(.04*d)
    assert not fitted(p)


def test_stroke():
    for z in range(-44,45):
        parts = [m for _,m in carriage(z)]
        assert fitted(parts)
        r,f = parts[:2]
        assert r.bounds[0,2]<f.bounds[0,2]<f.bounds[1,2]<r.bounds[1,2]
        for y,w in [(.3,.18),(.6,.48)]:
            def inner(mesh):
                a,b = mesh.vertices[mesh.edges].transpose(1,0,2)
                return min(abs(a[(a[:,1]<y)&(b[:,1]>y)&(a[:,0]==b[:,0]),0]))
            assert inner(r)==pytest.approx(w)
            assert inner(f)==pytest.approx(w+.01)
    with pytest.raises(ValueError):
        list(carriage(45))


def test_feed():
    parts = list(walk(0))
    for eye,thread in zip(parts[2:5],[p for p in parts if p[0]=='yarn'][::2],strict=True):
        center = eye[1].bounds.mean(0)[:2]
        assert np.max(np.linalg.norm(thread[1].vertices[:,:2]-center,axis=1))<.16*np.cos(np.pi/24)


def test_monument():
    c = Counter(r for r,_ in builder('turku')())
    assert c['eye']==9 and c['fork']==3 and c['hemp']==3096
    assert c['shingle']+c['slate']==19200 and c['rafter']==966
    assert c['copper']==3072 and c['mast']==8 and c['post']==150
