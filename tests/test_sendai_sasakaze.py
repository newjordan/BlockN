import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.sendai_sasakaze import rocker, seats, SITES, moving, members
from core.architecture.timber_monuments import builder
from scripts import sendai_sasakaze_plates as plates


def assembly(r):
    return [m for _,m in (*seats(r),*rocker(r))]


def fit(parts,r):
    shaft = parts[2]
    np.testing.assert_allclose(shaft.bounds,[[-4.69,-.26,-.26],[4.69,.26,.26]])
    for i,s in enumerate((-1,1)):
        for m,x,w,h,bore in [(parts[i],4.08,.27,.49,r+.006),
                             (parts[3+2*i],4.52,.11,.34,.11),
                             (parts[4+2*i],3.4,.16,.45,.26)]:
            np.testing.assert_allclose(m.bounds,[[s*x-w,-h,-h],[s*x+w,h,h]])
            norm = np.linalg.norm if x==4.08 else lambda v,axis: abs(v).max(axis)
            radii = norm(m.vertices[:,1:],axis=1)
            np.testing.assert_allclose(np.sort(radii)[:96],bore)
        for x,size in [(3.78,.26),(4.38,.11)]:
            v = shaft.vertices[np.isclose(shaft.vertices[:,0],x*s),1:]
            ring = np.isclose(np.linalg.norm(v,axis=1),r)
            assert ring.sum()==48
            np.testing.assert_allclose(abs(v[~ring]).max(1),size)


@pytest.mark.parametrize('i,axis',list(product(range(7),range(3))))
def test_damage(i,axis):
    parts = assembly(.21)
    fit(parts,.21)
    parts[i].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.21)


@pytest.mark.parametrize('r',[.18,.21,.24])
def test_stock(r):
    parts = assembly(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert parts[2].volume==pytest.approx(7.56*.52**2+1.2*area*r*r+.62*.22**2)
    assert parts[0].volume==pytest.approx(.54*(.98**2-area*(r+.006)**2))
    assert parts[3].volume==pytest.approx(.22*(.68**2-.22**2))
    assert parts[4].volume==pytest.approx(.32*(.9**2-.52**2))


def test_cascade(tmp_path,monkeypatch):
    assert builder('sendai_sasakaze') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==33
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    def motion(k):
        c = anim['channels'][k]
        sampler = anim['samplers'][c['sampler']]
        q = data(sampler['output'])
        assert q.shape==(481,4) and not q[:,1:3].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        np.testing.assert_allclose(q[0],q[-1],atol=1e-7)
        return c['target']['node'],2*np.unwrap(np.arctan2(q[:,0],q[:,3]))
    for j,p in enumerate(SITES):
        sweep = 0
        angle = 0
        for k,count in enumerate((62,56,98)):
            idx,relative = motion(3*j+k)
            assert (idx in roots)==(k==0)
            if k:
                assert idx==children[-1]
            np.testing.assert_allclose(nodes[idx]['translation'],p if not k else [0,-2.5,0])
            children = nodes[idx]['children']
            assert len(children)==count+(k<2)
            moved.update(children[:count])
            angle += relative
            expected = (.29+.14*k)*np.sin(np.arange(481)*np.pi/120+j*np.pi/5-k*np.pi/3)
            np.testing.assert_allclose(angle,expected,atol=1e-7)
            sweep -= (2.5 if k<2 else 3.94)*np.exp(1j*angle)
        assert p[1]+sweep.real.min()>1.8 and np.ptp(sweep.imag)>5
    assert len(moved)==2376 and moved.isdisjoint(roots)
    assert sum(nodes[n]['name'].split('.')[1]=='gold' for n in moved)==231
