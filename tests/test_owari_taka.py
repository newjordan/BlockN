from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture import owari_taka as vault
from core.architecture.timber_monuments import builder
from scripts import owari_taka_plates as plates


def fit(parts,w):
    np.testing.assert_allclose([m.bounds.mean(0) for _,m in parts],
                               [[0,.16,0],[0,-.16,0],[.35,0,0],[-.35,0,0]],atol=1e-10)
    for _,half in parts[:2]:
        radius = np.linalg.norm(half.vertices[:,:2],axis=1)
        assert np.isclose(radius,.175).sum()==50
        for _,key in parts[2:]:
            assert key.extents[0]==pytest.approx(2*(.045+w))
            for x,y,z in key.vertices:
                if y*half.centroid[1]>=0:
                    assert np.linalg.norm(half.vertices-[x,y,z*.36/.44],axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(vault.wrist())
    parts[i][1].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.036)


@pytest.mark.parametrize('w',[.02,.036,.05])
def test_stock(w):
    parts = list(vault.wrist(w))
    fit(parts,w)
    assert all(m.is_volume for _,m in parts)
    area = 24*.175**2*np.sin(np.pi/24)
    assert sum(m.volume/m.extents[2] for _,m in parts)==pytest.approx(1.04*.64-area)
    assert .17<.175*np.cos(np.pi/48)


def test_envelope():
    shaft = next(vault.poles())[1]
    np.testing.assert_allclose(shaft.extents,[.34,.34,3.66])
    for _,m in vault.vaulter(0):
        assert abs(m.vertices[:,2]).max()<1.34
        # A full wrist revolution clears the base spindle and neighbouring act.
        radius = np.linalg.norm(m.vertices[:,:2],axis=1).max()
        assert radius+.29<5.4 and radius+5.4<10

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
    nodes = doc['nodes']
    roots = set(doc['scenes'][0]['nodes'])
    t = np.arange(601)/60
    for c in anim['channels']:
        idx = c['target']['node']
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),t)
        q = data(sampler['output']).astype(float)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
        assert np.all(q[:,:2]==0) and c['target']['path']=='rotation'
        tracks[idx] = 2*np.unwrap(np.arctan2(q[:,2],q[:,3]))
    assert len(tracks)==14
    moved = set()
    for j,root in enumerate(sorted(roots.intersection(tracks))):
        node = nodes[root]
        np.testing.assert_allclose(node['translation'],vault.SITES[j])
        tip = node['children'][-1]
        np.testing.assert_allclose(nodes[tip]['translation'],[0,5.4,0])
        moved.update(node['children'][:-1])
        moved.update(nodes[tip]['children'])
        lean = tracks[root]
        roll = lean+tracks[tip]
        phase = np.pi*t/5+(j-3)*2*np.pi/7
        np.testing.assert_allclose(lean,1.18*np.sin(phase),atol=1e-6)
        np.testing.assert_allclose(roll,np.pi*(1+np.cos(phase))/2,atol=1e-6)
        toes = 5.4*np.cos(lean)-4.23*np.cos(roll)
        assert toes.max()>9.62 and toes.min()<-.25
    assert moved.isdisjoint(roots) and len(moved)==7*(65+31)


def test_export(tmp_path,monkeypatch):
    assert builder('owari_taka') is vault.members
    monkeypatch.setattr(plates,'members',vault.moving)
    path = tmp_path/'vault.glb'
    plates.build(path)
    check(path)
