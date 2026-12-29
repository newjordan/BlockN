from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.hirosaki_byobu import stock, members, moving, pivots, L
from core.architecture.timber_monuments import builder
from scripts import hirosaki_byobu_plates as plates


def fit(parts,d):
    shoe,shaft,key,bush = parts
    for m,w in ((shoe,.34),(shaft,.075),(key,.46)):
        for x,y,z in product((-d,d),(-d,d),(-w,w)):
            assert np.linalg.norm(m.vertices-[x,.25+y,z],axis=1).min()<1e-8
    for x,z in product((-.075,.075),repeat=2):
        for m in (shoe,shaft,bush):
            assert np.linalg.norm(m.vertices-[x,.5,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.032)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.032)


@pytest.mark.parametrize('d',[.025,.032,.048])
def test_stock(d):
    parts = [m for r,m in stock(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*.115**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.72*.68*.5+4.3*area+.24*(2*d)**2)
    assert .118*np.cos(np.pi/48)>.115


def test_court():
    assert builder('hirosaki_byobu') is members
    c = Counter(r for r,m in members())
    assert c['pintle']==c['root']==c['fold']==c['knuckle']==36
    assert c['eye']==216 and c['flame']==288 and c['shinbashira']==2


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'byobu.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==72
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(_,p,offset) in enumerate(pivots()):
        angles = []
        for j in range(2):
            ch = anim['channels'][2*i+j]
            idx = ch['target']['node']
            node = doc['nodes'][idx]
            assert ch['target']['path']=='rotation'
            np.testing.assert_allclose(node['translation'],offset if j else p)
            if j:
                assert idx==child
                children = node['children']
            else:
                assert idx in doc['scenes'][0]['nodes']
                *children,child = node['children']
                assert child not in doc['scenes'][0]['nodes']
            assert len(children)==(57 if j else 64)
            moved.update(children)
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,8,193))
            q = data(sampler['output'])
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
            assert not q[:,[0,2]].any()
            angles.append(2*np.arctan2(q[:,1],q[:,3]))
        a,b = angles
        assert a.max()==pytest.approx(1.12) and a.argmax()==72+6*(i%9)
        tip = L*(np.exp(1j*a)+np.exp(1j*(a+b)))
        assert abs(tip.imag).max()<5e-7 and 1.86<tip.real.min()<1.88
        assert tip.real.max()==pytest.approx(4.3)
    assert len(moved)==4356
