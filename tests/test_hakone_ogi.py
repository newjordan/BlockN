import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.hakone_ogi import CENTERS, bearing, vane, members, moving
from core.architecture.timber_monuments import builder
from scripts import hakone_ogi_plates as plates


def fit(parts,w):
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    post,shaft,pin,liner = parts
    for a,b,c in product((-1,1),repeat=3):
        at(post,[a*.1,b*.1,.9 if c>0 else .56])
        at(shaft,[a*.1,b*.1,1.83 if c>0 else .51])
        at(liner,[a*.1,b*.1,1.61 if c>0 else .9])
        z = 1.61+(1+c)*w
        at(shaft,[a*w,b*.1,z])
        at(pin,[a*w,b*.28,z])


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for r,m in bearing()]
    fit(parts,.045)
    parts[part].apply_translation(np.eye(3)[axis]*.035)
    with pytest.raises(AssertionError):
        fit(parts,.045)


@pytest.mark.parametrize('w',[.035,.045,.06])
def test_stock(w):
    parts = [m for r,m in bearing(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx(
        .52*1.22*.34+(1.32-.34)*.2**2+.36*(2*w)**2)


def test_nested_clearance():
    radius,depth = 0,.9
    for k in range(7):
        meshes = [m for r,m in vane(k)]
        for eye in meshes[::2][:2]:
            assert np.linalg.norm(eye.vertices[:,:2],axis=1).min()*np.cos(np.pi/48)>.16
        assert min(abs(m.vertices[:,2]).min() for m in meshes[:4])>depth
        assert min(m.bounds[0,1] for m in meshes[4:])>radius
        depth = max(abs(m.vertices[:,2]).max() for m in meshes)
        radius = max(np.linalg.norm(m.vertices[:,:2],axis=1).max() for m in meshes)
    assert depth<1.61

def test_export(tmp_path,monkeypatch):
    assert builder('hakone_ogi') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==56
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(241,-1)
    moved = set()
    for i in range(56):
        x = CENTERS[i//7]
        c = anim['channels'][i]
        assert c['target']['path']=='rotation'
        node = doc['nodes'][c['target']['node']]
        assert node['translation']==[x,2,0] and len(node['children'])==10
        moved.update(node['children'])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,10,241))
        q = data(s['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        assert not q[:,:2].any()
        np.testing.assert_allclose(q,q[::-1],atol=1e-6)
        angle = 2*np.arctan2(q[:,2],q[:,3])+(i%7-3)*np.pi/9
        if i%7==0:
            angles = []
        angles.append(angle)
        if i%7==6:
            gaps = np.diff(angles,axis=0)
            assert gaps.min()>np.deg2rad(3.99)
            np.testing.assert_allclose(gaps[:,0],np.deg2rad(20),atol=1e-6)
            np.testing.assert_allclose(gaps[:,120],np.deg2rad(4),atol=1e-6)
    assert len(moved)==560 and moved.isdisjoint(doc['scenes'][0]['nodes'])
