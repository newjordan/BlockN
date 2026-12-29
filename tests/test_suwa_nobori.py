import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.suwa_nobori import split, drive, SITES, moving, members, TIP, base
from core.architecture.timber_monuments import builder
from scripts import suwa_nobori_plates as plates


def fit(parts,r):
    for m,s in zip(parts,(-1,1)):
        for z,a in product((-.4,.4),np.linspace(0,np.pi,25)):
            p = [r*np.cos(a),s*r*np.sin(a),z]
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m,h in zip(parts[2:],(.42,.84,2.15)):
        for x,y,z in product((-.26,.26),(-.26,.26),(-h,h)):
            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


def stock(r):
    return [m for _,m in split(r)]+[m for _,m in list(drive())[:2]]


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('member',range(5))
def test_damage(axis,member):
    parts = stock(.51)
    fit(parts,.51)
    parts[member].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.51)


@pytest.mark.parametrize('r',[.46,.51,.59])
def test_shell(r):
    parts = stock(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert sum(m.volume for m in parts[:2])==pytest.approx(.8*(4-area*r*r))
    assert parts[2].volume==pytest.approx(.84*(area*(r-.005)**2-.52**2))
    assert r-.005<r*np.cos(np.pi/48)


def test_motion(tmp_path,monkeypatch):
    assert builder('suwa_nobori') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==16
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
                assert max(-np.sign(x)*a)==pytest.approx(1.12,abs=.001)
                assert min(26*np.cos(a)-9.56)>0
            else:
                assert n in parent['children']
                np.testing.assert_allclose(node['translation'],TIP)
                np.testing.assert_allclose(a+tilt,0,atol=1e-7)
            moved.update(k for k in node['children'] if 'mesh' in doc['nodes'][k])
    assert len(moved)==8*(26+507) and moved.isdisjoint(doc['scenes'][0]['nodes'])
