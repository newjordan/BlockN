import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.hakone_kago import members, scarf, moving, RAMP, START
from core.architecture.timber_monuments import builder
from scripts import hakone_kago_plates as plates


def fit(parts):
    for i,s in enumerate((-1,1)):
        y,z = -.3+.03*s,.5*s
        assert np.allclose(parts[i+2].bounds,[[-.36,y-.05,z-.1],[.36,y+.05,z+.1]])
        for j in (0,1):
            for x in (-.24,.24):
                for end in (z-.1,z+.1):
                    p = [x,y+.05*(2*j-1),end]
                    assert np.linalg.norm(parts[j].vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for r,m in scarf()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in scarf()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(13*.48*.6+2*.24*.1*.2)


def test_ascent():
    assert builder('hakone_kago') is members
    c = Counter(r for r,m in members())
    assert c['key']==80 and c['tread']==300 and c['seat']==400
    assert c['skid']==4 and c['rope']==2 and c['sleeper']==260


def test_haul(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'haul.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==4
    lengths = []
    for j,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        v = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,3)
        i = j//2
        if j%2==0:
            assert ch['target']['path']=='translation' and len(node['children'])>400
            delta = (-1)**i*49*(1-np.cos(np.linspace(0,2*np.pi,1153)))
            assert np.allclose(v,delta[:,None]*RAMP[:3,2])
        else:
            assert ch['target']['path']=='scale' and np.allclose(node['translation'],124*RAMP[:3,2])
            assert np.all(v[:,:2]==1)
            lengths.append(v[:,2]*(123.8-START[i]))
            assert np.allclose(lengths[-1]+delta+START[i],123.8,rtol=0,atol=2e-5)
    assert np.allclose(sum(lengths),125.6,rtol=0,atol=2e-5)
