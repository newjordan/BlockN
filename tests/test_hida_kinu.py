import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hida_kinu import members, spiders, machines, CENTRES
from core.architecture.timber_monuments import builder
from scripts import hida_kinu_plates as plates


def fit(parts):
    for z,boss,key in zip((-1.3,1.3),parts[1::2],parts[2::2]):
        for m,x in [(parts[0],.18),(boss,.18),(boss,.46),(key,.6)]:
            for p in product((-x,x),(-.06,.06),(z-.06,z+.06)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for m in (parts[0],boss):
            for p in product((-.18,.18),(-.18,.18),(z-.22,z+.22)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in spiders()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in spiders()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.36**2*3.72+2*((.92**2-.36**2)*.44+.28*.12**2))


def test_exchange():
    assert builder('hida_kinu') is members
    c = Counter(r for r,m in members())
    assert c['boss']==c['key']==c['bearing']==72 and c['shaft']==36
    assert c['straw']+c['reed']==16128 and c['silk']+c['madder']==396


def test_spin(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',machines)
    path = tmp_path/'spin.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==36
    nodes = doc['nodes']
    for i,ch in enumerate(anim['channels']):
        node = nodes[ch['target']['node']]
        group = nodes[node['children'][0]]
        assert tuple(node['translation'])==CENTRES[i]
        assert np.allclose(node['translation'],-np.array(group['translation']))
        assert len(group['children'])==42
        assert not any(nodes[j]['name'].split('.')[1] in ('stand','bearing') for j in group['children'])
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert ch['target']['path']=='rotation' and np.allclose(np.linalg.norm(q,axis=1),1)
        assert not q[:,:2].any()
        turns = (-1)**(i//6)*np.unwrap(np.arctan2(q[:,2],q[:,3]))/np.pi
        assert turns[-1]==pytest.approx(2+i%3) and np.all(np.diff(turns)>0)
