from collections import Counter
import numpy as np
import pytest
from core.architecture.zaandam import drive
from core.architecture.timber_monuments import builder


def joint(a):
    it = drive(a)
    return [next(it)[1] for _ in range(6)]


def fits(parts):
    head,shoe,front,back,pin,web = parts
    x,y,z = pin.bounds.mean(0)
    for m,d in zip((shoe,front,back),(0,-.36,.36)):
        v = m.vertices-[x,y,z+d]
        if not np.allclose(v.mean(0),0) or np.isclose(np.linalg.norm(v[:,:2],axis=1),.16).sum()!=64:
            return False
    end = web.vertices.reshape(-1,3)
    # Recover eccentric centre from the two short ends of the rotating web.
    a,b = end[:4].mean(0),end[4:].mean(0)
    if not np.allclose(a+(b-a)*1.09/1.33,[x,y,z-.68]):
        return False
    return (np.allclose(head.bounds.mean(0),[0,y,0]) and abs(x)+.36<1.3 and
            np.allclose(shoe.bounds[:,1:],[[y-.36,-.3],[y+.36,.3]]))


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(i,d):
    parts = joint(.52)
    assert fits(parts)
    parts[i].apply_translation(d)
    assert not fits(parts)


def test_stroke():
    for a in np.linspace(0,2*np.pi,73):
        parts = joint(a)
        assert fits(parts) and all(m.is_volume for m in parts)
        assert np.isclose(parts[0].volume,(4.4*1.4-2.6*.72)*.6)
        assert np.isclose(parts[1].volume+.6*parts[4].volume,.72**2*.6)
        assert np.isclose(parts[0].centroid[1]+joint(a+np.pi)[0].centroid[1],18)


def test_yard():
    c = Counter(r for r,m in builder('zaandam')())
    assert c['slider']==2 and c['blade']==34 and c['rib']==984
    assert c['tile']+c['rust']==18496 and c['whip']==248


def test_roof_seats():
    from core.architecture.zaandam import loft
    parts = [(r,m) for r,m in loft(.52) if r in ('purlin','rafter')]
    beams = [m for r,m in parts if r=='rafter']
    for r,m in parts:
        if r!='purlin':
            continue
        x,y,_ = m.vertices.T
        for u,h in zip(x[y>y.min()],y[y>y.min()]):
            bases = [b.vertices for b in beams if b.bounds[0,0]<u<b.bounds[1,0]]
            assert len(bases)==33
            for v in bases:
                a,b = min(v[:,0]),max(v[:,0])
                assert np.isclose(h,np.interp(u,[a,b],[min(v[v[:,0]==k,1]) for k in (a,b)]))
