import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.toyama_tansu import slide, members, moving, tray
from core.architecture.timber_monuments import builder
from scripts import toyama_tansu_plates as plates


def fit(parts,w):
    for k in range(2):
        for m in parts[k:k+2]:
            for s,z in product((-1,1),repeat=2):
                for x,y in ((.11,.06),(.11,.14),(w,.14),(w,.2)):
                    p = [s*x,y+.2*k,z]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(3),repeat=2)))
def test_damage(part,axis):
    parts = [m for r,m in slide()]
    fit(parts,.06)
    parts[part].apply_translation(.035*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('w',[.045,.06,.085])
def test_stock(w):
    parts = [m for r,m in slide(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.32*.46*2)


def test_tray():
    parts = [m for r,m in tray()]
    assert all(m.is_volume for m in parts)
    for i,m in enumerate(parts):
        for n in parts[:i]:
            assert np.min(np.minimum(m.bounds[1],n.bounds[1])-np.maximum(m.bounds[0],n.bounds[0]))<1e-8


def test_export(tmp_path,monkeypatch):
    assert builder('toyama_tansu') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==144
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1)
    moved = set()
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    for i in range(72):
        a,b = anim['channels'][2*i:2*i+2]
        assert a['sampler']==b['sampler']==i
        assert a['target']['path']==b['target']['path']=='translation'
        parent,child = a['target']['node'],b['target']['node']
        assert parent in roots and child not in roots
        l,r,c = nodes[parent]['children']
        assert c==child
        parts = nodes[child]['children']
        assert len(parts)==37
        moved.update([l,r,*parts])
        s = anim['samplers'][i]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,12,289))
        motion = data(s['output'])
        assert not motion[:,:2].any()
        np.testing.assert_allclose(motion,motion[::-1])
        d = 1.42-.23*(i%6)-motion[:,2]
        assert abs(d[144])<1e-6 and (2-d).min()>.57999 and d.min()>-1e-6
        assert d[0]==pytest.approx(1.42-.23*(i%6))
        if i%6:
            assert np.min(previous-d)>-1e-6
        previous = d
    assert len(moved)==2808 and moved.isdisjoint(roots)
