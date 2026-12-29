import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.atami_hana import fork, members, fans, leaf, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import atami_hana_plates as plates


def fit(parts):
    sill,back,front,shaft,*keys = parts
    for s,cheek,key in zip((-1,1),(back,front),keys):
        assert cheek.bounds[0,1]==pytest.approx(sill.bounds[1,1])
        for m in (shaft,cheek):
            for p in product((-.14,.14),(-.14,.14),(.87*s,1.17*s)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for m,h in ((shaft,.14),(key,.39)):
            for p in product((-.05,.05),(-h,h),(1.17*s,1.31*s)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    assert np.allclose(sill.centroid,[0,-1.46,0])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(6))
def test_damage(axis,part):
    parts = [m for r,m in fork()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in fork()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.36*.28*2.4+.96*1.8*.6+.28**2*2.4+.1*.14)


def test_theatre():
    assert builder('atami_hana') is members
    c = Counter(r for r,m in members())
    assert c['fork']==c['tusk']==30 and c['axle']==15
    assert c['eye']==c['rib']==195 and c['mat']==900
    assert c['kawara']==9*44*56


def test_fold(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',fans)
    path = tmp_path/'hana.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==195
    for k,ch in enumerate(anim['channels']):
        i,j = divmod(k,13)
        pivot = PIVOTS[i]
        node = doc['nodes'][ch['target']['node']]
        offset = doc['nodes'][node['children'][0]]
        assert np.allclose(node['translation'],pivot) and np.allclose(offset['translation'],-np.array(pivot))
        assert len(offset['children'])==18
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,:2].any()
        angle = np.rad2deg(2*np.arctan2(q[:,2],q[:,3]))+12*(j-6)
        assert angle[60+i*12]==pytest.approx(j-6,abs=1e-5)
        assert np.allclose(angle[[0,-1]],12*(j-6))
    eye,*rest = [m for r,m in leaf('rose')]
    assert .2*np.cos(np.pi/48)>.14*np.sqrt(2)
    assert .13*6+.055<.87
    assert max(m.bounds[1,2] for m in [eye,*rest])-min(m.bounds[0,2] for m in [eye,*rest])<.13
