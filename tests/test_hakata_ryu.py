import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import hakata_ryu as parade
from core.architecture.timber_monuments import builder
from scripts import hakata_ryu_plates as plates


def stack(r):
    single = list(parade.joint(0,r))
    pair = list(parade.joint(1,r))
    return [single[0][1].apply_translation([-1.5,0,0]),*(m for _,m in pair)]


def fit(parts,r):
    for i,(m,z,w) in enumerate(zip(parts,[0,-.21,.21,-.105,.105,0,-.335,.335],
                                   [.08,.08,.08,.02,.02,.31,.025,.025])):
        bore = r+.003 if i<5 else r if i==5 else .113
        for x,h in product([-bore,bore],[z-w,z+w]):
            assert np.linalg.norm(m.vertices-[x,0,h],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(8),range(3))))
def test_damage(n,d):
    parts = stack(.065)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_joint(r):
    parts = stack(r)
    fit(parts,r)
    assert all(m.is_volume for m in parts)
    assert [m.euler_number for m in parts]==[-2,-2,-2,0,0,2,2,2]
    assert r<(r+.003)*np.cos(np.pi/48)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    tracks = {}
    moved = set()
    roots = doc['scenes'][0]['nodes']
    assert len(anim['channels'])==135
    for c in anim['channels']:
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert c['target']['path']=='rotation'
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        q = data(sampler['output']).astype(float)
        np.testing.assert_allclose(q[[0,-1]],[node['rotation']]*2,atol=1e-6)
        assert not q[:,:2].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        tracks[idx] = 2*np.arctan2(q[:,2],q[:,3])
    heads = [i for i in roots if i in tracks]
    assert len(heads)==15
    for j,idx in enumerate(heads):
        pitch = 0
        height = 5.4
        expected = parade.pitches(np.arange(601)/60,j)
        for k in range(9):
            node = doc['nodes'][idx]
            assert node['translation']==([1.5,0,0] if k else list(parade.SITES[j]))
            pitch = pitch+tracks[idx]
            np.testing.assert_allclose(pitch,expected[k],atol=5e-7)
            height += 1.5*np.sin(pitch)
            children = node['children']
            moved.update(i for i in children if 'mesh' in doc['nodes'][i])
            links = [i for i in children if i in tracks]
            if k<8:
                idx, = links
            else:
                assert not links
        pearl = height+1.42*np.sin(pitch)-.24*np.cos(pitch)
        assert pearl.min() < -.9 and pearl.max()>11.5
    assert len(moved)==2400 and moved.isdisjoint(roots)


def test_export(tmp_path,monkeypatch):
    assert builder('hakata_ryu') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'ryu.glb'
    plates.build(path)
    check(path)
