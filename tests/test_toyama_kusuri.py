import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.toyama_kusuri import bridge, members, cabinet, rotors, AXES
from core.architecture.timber_monuments import builder
from scripts import toyama_kusuri_plates as plates


def fit(parts,p):
    def has(m,point):
        assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    for m in parts[:2]:
        for point in product((-.32,.32),(6,6.64),(-.32,.32)):
            has(m,point)
    for x,i in [(-3,2),(3,4)]:
        post,pin = parts[i:i+2]
        for m in (parts[0],post):
            for point in product((x-.16,x+.16),(6,6.64),(-.18,.18)):
                has(m,point)
        for m,w in [(parts[0],.48),(post,.18),(pin,.62)]:
            for point in product((x-p,x+p),(6.32-p,6.32+p),(-w,w)):
                has(m,point)


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in bridge()]
    fit(parts,.055)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.055)


@pytest.mark.parametrize('p',[.04,.055,.08])
def test_stock(p):
    parts = [m for r,m in bridge(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 6.8*.64*.96-.64**3+2*(.68**2*6+(2*p)**2*.28)
    assert sum(parts[i].volume for i in (0,2,3,4,5))==pytest.approx(stock)


def test_exchange():
    assert builder('toyama_kusuri') is members
    c = Counter(r for r,m in members())
    assert (c['journal'],c['pin'],c['case'],c['kawara'])==(15,30,1440,25272)
    for i,(r,m) in enumerate(cabinet()):
        x,y,z = m.vertices.T
        if r!='spindle':
            assert y.max()<6
            assert np.hypot(x,z).max()<2.66
        if i>=394:
            assert abs(z).max()<2.66


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',rotors)
    path = tmp_path/'sample.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==30
    def data(i):
        ch = anim['channels'][i]
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1)
    moved = set()
    for i,axis in enumerate(AXES):
        drawer,rotor = [ch['target']['node'] for ch in anim['channels'][2*i:2*i+2]]
        node = doc['nodes'][rotor]
        assert node['children'][-1]==drawer and tuple(node['translation'])==axis
        assert len(doc['nodes'][drawer]['children'])==4
        moved.update(node['children'][:-1]+doc['nodes'][drawer]['children'])
        d,q = data(2*i),data(2*i+1)
        assert d[:,0].max()==pytest.approx(.42,abs=.0003)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not d[:,1:].any() and not q[:,[0,2]].any()
        np.testing.assert_allclose(q[d[:,0]>1e-6,1:],np.tile([2**-.5,0,2**-.5],((d[:,0]>1e-6).sum(),1)))
        np.testing.assert_allclose(q[[0,-1],3],1)
    assert len(moved)==5970
