from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture import chichibu_seri as stage
from core.architecture.timber_monuments import builder
from scripts import chichibu_seri_plates as plates


def fit(parts,f):
    for j,(_,m) in enumerate(parts):
        np.testing.assert_allclose(m.bounds[:,2],[-5,5])
        assert m.is_volume
        for k in (j,j+1):
            if k in (1,2):
                for s in (-1,1):
                    for x,d in [(.12,0),(.12+f,.2)]:
                        pt = [s*x,4.16+.4*k-d,5]
                        assert np.linalg.norm(m.vertices-pt,axis=1).min()<1e-9
    assert sum(m.volume for _,m in parts)==pytest.approx(.68*1.2*10)


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = list(stage.slide())
    parts[i][1].apply_translation(.022*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('f',[.04,.08,.12])
def test_capture(f):
    fit(list(stage.slide(f)),f)
    for level in range(3):
        np.testing.assert_allclose([m.bounds.mean(0)[0] for _,m in stage.rails(level)],stage.WAYS)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        v = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',v['byteLength']//4,end+8+v['byteOffset']).reshape(acc['count'],-1)
    tracks = []
    moved = set()
    roots = set(doc['scenes'][0]['nodes'])
    for c in anim['channels']:
        target = c['target']
        assert target['path']=='translation' and target['node'] in roots
        parent = doc['nodes'][target['node']]
        moved.update(parent['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        a = data(sampler['output'])
        np.testing.assert_allclose(a[0],parent['translation'])
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        tracks.append(a)
    assert len(tracks)==36 and len(moved)==1755 and moved.isdisjoint(roots)
    for left,right,mid,deck in np.array(tracks).reshape(9,4,601,3):
        np.testing.assert_allclose(left,-right)
        np.testing.assert_allclose(deck,2*mid)
        assert not right[:,1:].any() and not deck[:,:2].any()
        run = -deck[:,2]
        assert run.min()==0 and run.max()==pytest.approx(6.8)
        assert np.min(10-run/2)>6.59
        assert (right[run>0,0]>2.79).all()


def test_export(tmp_path,monkeypatch):
    assert builder('chichibu_seri') is stage.members
    monkeypatch.setattr(plates,'members',stage.moving)
    path = tmp_path/'seri.glb'
    plates.build(path)
    check(path)
