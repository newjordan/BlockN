from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.shizuoka_kassen import foot, members, moving, pivots, rack, sail
from core.architecture.timber_monuments import builder
from scripts import shizuoka_kassen_plates as plates


def fit(parts,w):
    sole,post,key = parts
    def has(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y,z in product((-.2,.2),(0,.68),(-.32,.32)):
        for m in (sole,post):
            has(m,x,y,z)
    for m,d in ((sole,.48),(post,.2),(key,.72)):
        for x,y,s in product((-d,d),(.24,.44),(-1,1)):
            has(m,x,y,s*(.12-w*x))


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in foot()]
    fit(parts,.04)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.04)


@pytest.mark.parametrize('w',[.02,.04,.06])
def test_stock(w):
    parts = [m for r,m in foot(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*.68*.96+.72*1.72*1.2+.48*.2*.24)


def test_parade():
    assert builder('shizuoka_kassen') is members
    c = Counter(r for r,m in members())
    assert (c['standard'],c['drift'],c['bearing'],c['coil'])==(24,24,24,480)
    assert c['bow']==3456 and c['spine']==204
    assert sum(c[r] for r in ('sea','foam','paper','sun','indigo','gold'))==12288


def test_running_fit():
    case = dict(rack())['bearing']
    rotor = dict(sail(14,0))['journal']
    assert np.linalg.norm(case.vertices[:,1:]-[3,0],axis=1).min()*np.cos(np.pi/48)>np.linalg.norm(rotor.vertices[:,1:],axis=1).max()
    assert rotor.bounds[0,0]<case.bounds[0,0]<case.bounds[1,0]<rotor.bounds[1,0]


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==12
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==1379
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,1:3].any()
        theta = 2*np.arctan2(q[:,0],q[:,3])
        np.testing.assert_allclose(theta,.18*np.sin(time*np.pi/2)*np.cos(time*np.pi/4-i*np.pi/3),atol=1e-6)
        assert theta.min()<-.1 and theta.max()>.1
    assert len(moved)==16548 and moved.isdisjoint(doc['scenes'][0]['nodes'])
