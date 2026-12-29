import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.edo_matoi import keeper, members, parade, SITES
from core.architecture.timber_monuments import builder
from scripts import edo_matoi_plates as plates


def fit(parts,w):
    for m,r in zip(parts,(.24,.69)):
        np.testing.assert_allclose(m.bounds,[[-r,.46,-r],[r,1.1,r]])
        for z in (-.12,.12):
            for y,u in product((.78-w,.78+w),(z-w,z+w)):
                assert np.any(np.linalg.norm(m.vertices-[.24,y,u],axis=1)<1e-8)
    for m,z in zip(parts[2:],(-.12,.12)):
        np.testing.assert_allclose(m.bounds,[[-.84,.78-w,z-w],[.84,.78+w,z+w]])


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in keeper()]
    fit(parts,.08)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('w',[.05,.08,.1])
def test_stock(w):
    parts = [m for _,m in keeper(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.38**2*.64+.6*(2*w)**2)
    assert parts[0].volume==pytest.approx(.48**2*.64-.96*(2*w)**2)


def test_parade(tmp_path,monkeypatch):
    assert builder('edo_matoi') is members
    monkeypatch.setattr(plates,'members',parade)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==441
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        idx = c['target']['node']
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,385))
        q = data(s['output'])
        np.testing.assert_allclose(q[0],q[-1],atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        bay,i = divmod(j,49)
        p = nodes[idx]['translation']
        children = nodes[idx]['children']
        if not i:
            head = idx
            assert idx in roots and len(children)==34
            np.testing.assert_allclose(p,SITES[bay])
            assert np.ptp(q[:,1])>1.5
            stock = children[:18]
        else:
            ray,k = divmod(i-1,3)
            assert idx not in roots and idx in nodes[prev if k else head]['children']
            a = ray*np.pi/8
            np.testing.assert_allclose(p,[0,-1.65,0] if k else [2.1*np.cos(a),-.16,2.1*np.sin(a)],atol=1e-7)
            bend = 2*np.arcsin(q[:,:3]@[-np.sin(a),0,np.cos(a)])
            angle = angle+bend if k else bend
            assert angle.min()>0 and angle.max()<1 and np.ptp(angle)>.25
            stock = children[:2]
            if k==2:
                tip = nodes[stock[1]]
                vertices = data(doc['meshes'][tip['mesh']]['primitives'][0]['attributes']['POSITION'])+tip['matrix'][12:15]
                assert vertices[:,1].min()==pytest.approx(-1.65)
        prev = idx
        moved.update(stock)
    assert moved.isdisjoint(roots) and len(moved)==1026
