import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import himeji_sagi as parade
from core.architecture.timber_monuments import builder
from scripts import himeji_sagi_plates as plates


def fit(parts,w):
    socket,tail,dog = parts
    for s,y in product((-1,1),(0,2.5)):
        for z,r in [(0,w),(-.16,w-.045)]:
            for m in (socket,tail):
                assert np.linalg.norm(m.vertices-[s*r,y,z],axis=1).min()<1e-8
    for x,z in product((-.05,.05),(0,.1)):
        for m,ys in [(socket,(.2,1.96)),(dog,(.2,.36))]:
            for y in ys:
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(3),range(3))))
def test_damage(n,d):
    parts = [m for _,m in parade.slide()]
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.14)


@pytest.mark.parametrize('w',[.11,.14,.18])
def test_stock(w):
    parts = [m for _,m in parade.slide(w)]
    fit(parts,w)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.64*.48*2.5-.1*.1*1.6)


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
    assert len(anim['channels'])==45
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        key = c['target']['path']
        a = data(sampler['output']).astype(float)
        np.testing.assert_allclose(a[[0,-1]],[node[key]]*2,atol=2e-6)
        tracks.setdefault(idx,dict(origin=np.array(node['translation'])))[key] = a
    assert moved.isdisjoint(roots) and len(moved)==26*15
    groups = iter(tracks.values())
    for site in parade.SITES:
        prev = 0
        for k in range(3):
            x,y,z = (next(groups)['translation']-site).T
            assert max(abs(x))<1e-6 and max(abs(z+.48*k))<3e-6
            stroke = y-prev
            assert -2e-6<=stroke.min()<.001
            assert 1.599<stroke.max()<=1.600002
            prev = y
        assert np.ptp(y)>4.43


def test_export(tmp_path,monkeypatch):
    assert builder('himeji_sagi') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'sagi.glb'
    plates.build(path)
    check(path)
