import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.tottori_kaze import bearing, members, vane, rotors, AXES, HUB
from core.architecture.timber_monuments import builder
from scripts import tottori_kaze_plates as plates


def fit(parts,p):
    def has(m,point):
        assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    for s,i in [(-1,1),(1,3)]:
        cheek,pin = parts[i:i+2]
        for m,ys in [(parts[0],(-.4,0)),(cheek,(0,.85)),(pin,(-.4,.98))]:
            for point in product((s*.57-p,s*.57+p),ys,(-p,p)):
                has(m,point)
        for a in np.linspace(-np.pi/2,np.pi/2,17):
            for y in (0,.85):
                has(cheek,[s*.26*np.cos(a),y,.26*np.sin(a)])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in bearing()]
    fit(parts,.075)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('p',[.04,.075,.11])
def test_stock(p):
    parts = [m for r,m in bearing(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    bore = 16*.26**2*np.sin(np.pi/16)
    stock = 1.72*1.2*1.45-.85*bore+2*(2*p)**2*.13
    assert sum(m.volume for m in parts)==pytest.approx(stock)
    shaft = next(vane())[1]
    assert np.linalg.norm(shaft.vertices[:,[0,2]],axis=1).max()<.26*np.cos(np.pi/32)


def test_ridge():
    assert builder('tottori_kaze') is members
    c = Counter(r for r,m in members())
    assert (c['cheek'],c['drift'],c['boss'],c['tread'],c['kawara'])==(10,10,5,250,24480)
    for r,m in list(vane())[-55:]:
        x,y,z = (m.vertices-HUB).T
        assert abs(x).max()<.5 and np.hypot(y,z).max()<2.7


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
    assert len(anim['channels'])==10
    def data(i):
        ch = anim['channels'][i]
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1)
    moved = set()
    for i,axis in enumerate(AXES):
        wheel,rotor = [ch['target']['node'] for ch in anim['channels'][2*i:2*i+2]]
        node = doc['nodes'][rotor]
        assert node['children'][-1]==wheel and tuple(node['translation'])==axis
        prop = doc['nodes'][wheel]
        assert len(prop['children'])==55 and prop['translation']==HUB
        moved.update(node['children'][:-1]+prop['children'])
        d,q = data(2*i),data(2*i+1)
        for a in (d,q):
            np.testing.assert_allclose(np.linalg.norm(a,axis=1),1,atol=1e-7)
            np.testing.assert_allclose(abs(a[[0,-1],3]),1)
        assert not d[:,1:3].any() and not q[:,[0,2]].any()
        assert np.unwrap(np.arctan2(d[:,0],d[:,3]))[-1]/np.pi==pytest.approx(6+i)
        assert np.ptp(2*np.arcsin(q[:,1]))==pytest.approx(2.2,abs=.001)
    assert len(moved)==455
