from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture import inuyama_kuruma as wheel
from core.architecture.timber_monuments import builder
from scripts import inuyama_kuruma_plates as plates


def fit(parts,w):
    for (_,m),bounds in zip(parts,[
        [.16,.16,.67],[w,.075,.51],[.44,.155,.4],[.44,.155,.4],
        [.127,.127,.245],[.19,.19,.04],[.127,.127,.245],[.19,.19,.04]]):
        np.testing.assert_allclose(m.extents,2*np.array(bounds))
    centers = [[0,y,0] for y in (0,.165,.155,-.155)]
    centers.extend([0,0,s*z] for s in (-1,1) for z in (.915,1.2))
    np.testing.assert_allclose([m.bounds.mean(0) for _,m in parts],centers,atol=1e-9)
    for i,y,z in [(0,.09,.67),(2,.24,.4)]:
        for s in (-1,1):
            assert np.linalg.norm(parts[i][1].vertices-[s*w,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(8),range(3))))
def test_damage(i,d):
    parts = list(wheel.waist())
    parts[i][1].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.055)


@pytest.mark.parametrize('w',[.04,.055,.07])
def test_stock(w):
    parts = list(wheel.waist(w))
    fit(parts,w)
    assert all(m.is_volume for _,m in parts)
    expected = .88*.62*.8+.32**2*.54-2*w*(.07*.32-.08*.22)
    assert sum(m.volume for _,m in parts[:4])==pytest.approx(expected)


def test_sweep():
    assert .127 < .131*np.cos(np.pi/48)
    spokes = [m for r,m in wheel.carrier() if r=='spoke']
    assert len(spokes)==12
    for p,m in zip(np.repeat(wheel.OFFSETS,2,axis=0),spokes):
        r = np.linalg.norm((m.vertices-p)[:,:2],axis=1)
        assert m.is_volume and np.isclose(r,.131).sum()==96
    for role,m in wheel.doll(0):
        # Adjacent centres 4.5 m apart; only axle parts enter spoke planes.
        assert np.linalg.norm(m.vertices[:,:2],axis=1).max()<2.25
        if role not in ('pivot','button'):
            assert abs(m.vertices[:,2]).max()<.74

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
    assert len(tracks)==63
    moved = set()
    for j,root in enumerate(sorted(roots.intersection(tracks))):
        node = nodes[root]
        np.testing.assert_allclose(node['translation'],wheel.SITES[j])
        theta = (-1)**j*np.pi*t/5
        np.testing.assert_allclose(tracks[root],theta,atol=1e-6)
        moved.update(node['children'][:-6])
        for k,idx in enumerate(node['children'][-6:]):
            moved.update(nodes[idx]['children'])
            np.testing.assert_allclose(nodes[idx]['translation'],wheel.OFFSETS[k])
            phase = (k+j)*np.pi/3
            roll = (-1)**k*(2*theta-.8*(np.sin(2*theta+phase)-np.sin(phase)))
            np.testing.assert_allclose(tracks[root]+tracks[idx],roll,atol=1e-6)
    assert moved.isdisjoint(roots) and len(moved)==9*(157+6*24)


def test_export(tmp_path,monkeypatch):
    assert builder('inuyama_kuruma') is wheel.members
    monkeypatch.setattr(plates,'members',wheel.moving)
    path = tmp_path/'orbit.glb'
    plates.build(path)
    check(path)
