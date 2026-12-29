import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.suwa_akari import scissors, members, action, LANES
from core.architecture.timber_monuments import builder
from scripts import suwa_akari_plates as plates


def fit(parts):
    a,b,p = parts
    for point in product((0,),(-.09,.09),(-.09,.09)):
        for m in a,b:
            assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    assert np.allclose(p.bounds,[[-.49,-.09,-.09],[.49,.09,.09]])


def stock(w):
    return [m.apply_transform(rotation_matrix(-np.pi/4,[1,0,0])) for r,m in scissors(w)]


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = stock(.34)
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('w',[.24,.34,.4])
def test_stock(w):
    parts = stock(w)
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    expected = .56*(8*w*np.sqrt(32)-4*w*w)+.42*.18**2
    assert sum(m.volume for m in parts)==pytest.approx(expected)


def test_swept_clearance():
    assert builder('suwa_akari') is members
    counts = Counter()
    bounds = []
    for r,m in members():
        counts[r]+=1
        if r!='ice' and not counts['keel']:
            bounds.append(m.bounds)
    assert counts['seat']==144 and counts['drift']==21 and counts['runner']==12
    lo,hi = np.array(bounds).transpose(1,0,2)
    for x in LANES:
        assert not ((lo[:,0]<x+2.11)&(hi[:,0]>x-2.11)&(lo[:,1]<=7)).any()
    for r,m in action():
        a,b = m.bounds
        assert 0<=a[1]<b[1]<=7 and max(abs(a[2]),abs(b[2]))<=42
        assert any(x-2.11<a[0]<b[0]<x+2.11 for x in LANES)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',action)
    path = tmp_path/'fleet.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==6
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==64+18*6
        assert ch['target']['path']=='translation'
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,3)
        assert not q[:,:2].any()
        z = q[:,2]+(-1)**i*36
        assert np.allclose(z,(-1)**i*36*np.cos(np.linspace(0,2*np.pi,1153)),atol=5e-6)
