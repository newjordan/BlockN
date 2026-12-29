from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.kaifeng_deng import guide, members, crown, STAGES
from core.architecture.timber_monuments import builder
from scripts import kaifeng_deng_plates as plates


def fit(parts):
    for j,m in enumerate(parts):
        assert np.allclose(m.bounds[:,1],[4*j,6+4*j])
    for j in range(2):
        for s in (-1,1):
            flank = [[s*w,5+4*j,4.1+.6*j-d] for w,d in ((.11,0),(.16,.12),(.21,.24))]
            for m in parts[j:j+2]:
                assert max(trimesh.proximity.closest_point_naive(m,flank)[1])<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    pieces = [guide(i).apply_translation([0,4*i,0]) for i in range(3)]
    fit(pieces)
    pieces[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(pieces)


def test_stock():
    stock = [guide(i) for i in range(3)]
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock)==pytest.approx(.8*1.8*6)


def test_palace():
    assert builder('kaifeng_deng') is members
    c = Counter(r for r,m in members())
    assert all(c[k]==40 for k in STAGES)
    assert c['mast']==160 and c['gong']==480 and c['spire']==5
    assert c['kawara']==20480


def test_nesting(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',crown)
    path = tmp_path/'lamp.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    previous = np.zeros(193)
    for stage,ch in enumerate(anim['channels'],1):
        parent = doc['nodes'][ch['target']['node']]
        nodes = [doc['nodes'][i] for i in parent['children']]
        slides = [n for n in nodes if '.'+STAGES[stage]+'.' in n['name']]
        assert len(slides)==8
        sampler = anim['samplers'][ch['sampler']]
        delta = read(sampler['output']).reshape(193,3)
        assert not delta[:,[0,2]].any()
        for node in slides:
            pos = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
            y = read(pos).reshape(-1,3)[:,1]+node['matrix'][13]
            assert np.ptp(y)==pytest.approx(6)
            bottom = delta[:,1]+y.min()
            assert np.min(previous+6-bottom)==pytest.approx(2)
            assert np.min(bottom-previous)==pytest.approx(0,abs=1e-6)
        previous = bottom
    assert previous[[0,96,192]].tolist()==[8,0,8]
