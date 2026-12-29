import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.matsushima_akari import members, shoe, screens, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import matsushima_akari_plates as plates


def fit(parts):
    sill,foot,key,pin = parts
    for m,width in ((sill,.36),(sill,.15),(foot,.15),(key,.49)):
        for p in product((-.05,.05),(.16,.26),(-width,width)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    assert np.allclose(pin.bounds,[[-.085,.56,-.085],[.085,4.7,.085]])


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in shoe()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in shoe()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx(1.28*.72*.42+.3**2*.14+.26*.1**2)


def test_walk():
    assert builder('matsushima_akari') is members
    c = Counter(r for r,m in members())
    assert c['shoe']==c['elbow']==c['pintle']==28
    assert c['amber']+c['moon']==56*48+16
    assert c['kawara']==2*(2*28*70+44*44+36*36)


def test_bifold(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',screens)
    path = tmp_path/'spin.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==56
    nodes = doc['nodes']
    for i,ch in enumerate(anim['channels']):
        node = nodes[ch['target']['node']]
        group = nodes[node['children'][0]]
        pivot = np.array(PIVOTS[i//2])
        if i%2:
            assert ch['target']['node']==parent['children'][1]
            assert node['translation']==[2,0,.22]
            pivot = pivot+node['translation']
        else:
            parent = node
            assert np.allclose(node['translation'],pivot)
        assert np.allclose(group['translation'],-pivot)
        assert len(group['children'])==(112 if i%2 else 117)
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert ch['target']['path']=='rotation' and np.allclose(np.linalg.norm(q,axis=1),1)
        assert not q[:,[0,2]].any()
        a = 2*np.arctan2(q[:,1],q[:,3])
        if not i%2:
            swing = a
            assert np.rad2deg(a.max())==pytest.approx(78,abs=.002)
            assert abs(a[0])+abs(a[-1])<1e-6
        else:
            assert np.allclose(a,-2*swing)
            # Composed return stile stays on the same track in depth.
            depth = -2*np.sin(swing)+.22*np.cos(swing)-2*np.sin(swing+a)-.22*np.cos(swing+a)
            assert abs(depth).max()<1e-6
