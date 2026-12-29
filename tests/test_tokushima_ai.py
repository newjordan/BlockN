import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tokushima_ai import members, machines, frame
from core.architecture.timber_monuments import builder
from scripts import tokushima_ai_plates as plates


def fit(parts):
    for m,zs in zip(parts,[(-.65,-.3,.3,.65),(-.3,0,.3),(-.9,-.3,0,.3,.9)]):
        for x,y,z in product((-.1,.1),(11.4,11.6),zs):
            p = [x,y-.012*(z==0),z]
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m in parts[:2]:
        for p in product((-.4,.4),(11,12),(-.3,.3)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in frame()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in frame()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((13*1.6-.8**2)*1.3+.5*.2**2)
    for m in parts[1:]:
        m.vertices[m.vertices[:,2]==0,1] += .012
        with pytest.raises(AssertionError):
            fit(parts)
        m.vertices[m.vertices[:,2]==0,1] -= .012


def test_exchange():
    assert builder('tokushima_ai') is members
    c = Counter(r for r,m in members())
    assert c['bearing']==c['pin']==c['tenon']==4 and c['tread']==96
    assert c['kawara']==16640 and c['vat']==630 and c['shaft']==2


def test_winding(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',machines)
    path = tmp_path/'lift.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==6
    nodes = doc['nodes']
    for i,ch in enumerate(anim['channels']):
        node = nodes[ch['target']['node']]
        group = nodes[node['children'][0]]
        assert np.allclose(node['translation'],-np.array(group['translation']))
        assert len(group['children'])==[76,1,7][i%3]
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        data = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        assert ch['target']['path']==['rotation','scale','translation'][i%3]
        if i%3==0:
            assert node['translation']==[-16+32*(i//3),13,0]
            lift = 1.5*np.unwrap(np.arctan2(data[:,2],data[:,3]))
            assert lift.max()==pytest.approx(6) and abs(lift[-1])<1e-5
        elif i%3==1:
            assert node['translation']==[0,13,0]
            assert np.allclose(13-9*data[:,1],4+lift,atol=2e-6)
        else:
            assert np.allclose(data[:,1],lift,atol=2e-6)
