import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.iwakuni_ukai import fork, basket, SITES, moving, members, TIP, base
from core.architecture.timber_monuments import builder
from scripts import iwakuni_ukai_plates as plates


def fit(parts,w):
    for i,(x,r) in enumerate([(0,w),(5,.09)]):
        for m,z0,h in zip(parts[:2]+parts[2+i*2:4+i*2],(-.51,.51,0,0),(.12,.12,.74,.39)):
            for a,b,c in product((-1,1),repeat=3):
                p = [x+a*r,b*r,z0+c*h]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


def stock(w):
    return [m for _,m in fork(w)]


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('member',range(6))
def test_damage(axis,member):
    parts = stock(.14)
    fit(parts,.14)
    parts[member].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.14)


@pytest.mark.parametrize('w',[.11,.14,.18])
def test_stock(w):
    parts = stock(w)
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert parts[0].volume==pytest.approx(.24*(7.8*.64-4*(w*w+.09**2)))
    for m,key,r,bore in [(parts[3],w,.27,.275),(parts[5],.09,.16,.165)]:
        assert m.volume==pytest.approx(.78*(area*r*r-4*key**2))
        assert r<bore*np.cos(np.pi/48)


def test_motion(tmp_path,monkeypatch):
    assert builder('iwakuni_ukai') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==18
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(x,z) in enumerate(SITES):
        for b,ch in enumerate(anim['channels'][2*i:2*i+2]):
            target = ch['target']
            assert target['path']=='rotation'
            n = target['node']
            node = doc['nodes'][n]
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,8,193))
            q = data(sampler['output'])
            np.testing.assert_allclose(q[0],node['rotation'])
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            assert not q[:,:2].any()
            a = 2*np.arctan2(q[:,2],q[:,3])
            if not b:
                parent = node
                np.testing.assert_allclose(node['translation'],base(i))
                tilt = a
                assert max(a)==pytest.approx(.94,abs=.001)
                assert min(4+5*np.sin(a)-2.28)>1.61
                assert min(1.65*np.cos(a)-.48*np.sin(a))>.5
            else:
                assert n in parent['children']
                np.testing.assert_allclose(node['translation'],TIP)
                np.testing.assert_allclose(a+tilt,0,atol=1e-7)
            moved.update(k for k in node['children'] if 'mesh' in doc['nodes'][k])
    assert len(moved)==9*(7+47) and moved.isdisjoint(doc['scenes'][0]['nodes'])
