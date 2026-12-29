import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.uji_furui import fork, rocker, BAYS, moving, members
from core.architecture.timber_monuments import builder
from scripts import uji_furui_plates as plates


def fit(parts,r):
    for i,z in enumerate((-.38,.38)):
        for k,(y,h) in enumerate(((0,.46),(.93,.47))):
            np.testing.assert_allclose(parts[2*i+k].bounds, [[-.46,y-h,z-.18],[.46,y+h,z+.18]])
    np.testing.assert_allclose(parts[4].bounds,[[-.46,1.4,-.56],[.46,1.8,.56]])
    np.testing.assert_allclose(parts[5].bounds,[[-r,-r,-.74],[r,r,.74]])
    np.testing.assert_allclose(parts[6].bounds,[[-.46,-.46,-.18],[.46,.46,.18]])
    np.testing.assert_allclose(parts[7].bounds,[[-.16,-4.2,-.18],[.16,-.46,.18]])
    for i in (0,2,6):
        radii = np.linalg.norm(parts[i].vertices[:,:2],axis=1)
        np.testing.assert_allclose(radii[radii<.4],np.full(96,r+.004*(i==6)))
    assert (r+.004)*np.cos(np.pi/48)>r


@pytest.mark.parametrize('part,axis',list(product(range(8),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in [*fork(),*rocker()]]
    fit(parts,.18)
    parts[part].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.18)


@pytest.mark.parametrize('r',[.14,.18,.23])
def test_stock(r):
    parts = [m for _,m in [*fork(r),*rocker(r)]]
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(parts[i].volume for i in (0,2,5,6))==pytest.approx(
        .92**2*1.08+24*np.sin(np.pi/24)*(.76*r*r-.36*(r+.004)**2))


def test_export(tmp_path,monkeypatch):
    assert builder('uji_furui') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==12
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    def channel(i,key):
        c = anim['channels'][i]
        assert c['target']['path']==key
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,193))
        a = data(s['output'])
        np.testing.assert_allclose(a[0],node[key],atol=1e-6)
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        return node,a
    for j,pivot in enumerate(BAYS):
        n,q = channel(j,'rotation')
        assert n['translation']==list(pivot) and len(n['children'])==86
        a = 2*np.arctan2(q[:,2],q[:,3])
        np.testing.assert_allclose(a,np.radians(14)*np.sin(np.linspace(0,8,193)*np.pi+j*np.pi/4),atol=1e-7)
        assert (6-4.9*np.cos(a)-3.6*abs(np.sin(a))).min()>.37
    assert len(moved)==1032 and moved.isdisjoint(roots)
