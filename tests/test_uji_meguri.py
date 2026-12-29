import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.uji_meguri import yoke, tray, pivot, members, BAYS
from core.architecture.timber_monuments import builder
from scripts import uji_meguri_plates as plates


def fit(parts,p):
    for a,(drop,peg) in zip((-2,2),(parts[1:3],parts[3:])):
        for m,w in zip((parts[0],drop,peg),(.26,.12,.38)):
            for v in product((-w,w),(-1.3-p,-1.3+p),(a-p,a+p)):
                assert np.linalg.norm(m.vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for role,m in yoke()]
    fit(parts,.05)
    parts[part].apply_translation(.025*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('p',[.04,.05,.075])
def test_stock(p):
    parts = [m for role,m in yoke(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    volume = .52*.44*4.72+2*(.32*(.52*1.26+.24*.12)+.24*(2*p)**2)
    assert sum(m.volume for m in parts)==pytest.approx(volume)


def test_sweep():
    assert builder('uji_meguri') is members
    pitch = np.linalg.norm(np.subtract(pivot(0),pivot(1)))
    for role,m in tray(0):
        x,y,z = m.vertices.T
        assert 2*np.hypot(x,y).max()<pitch
        assert min(y)+3>0 and max(abs(z))<2.45
        if role=='journal':
            assert np.hypot(x,y).max()<.14
        elif role!='bearer':
            assert max(abs(z))<2.23
        else:
            assert max(y)<-.32


def test_animation(tmp_path,monkeypatch):
    def fixture():
        for z in BAYS:
            yield 'axle',next(yoke())[1]
            for i in range(12):
                yield from yoke()
    monkeypatch.setattr(plates,'members',fixture)
    path = tmp_path/'test.glb'
    plates.build(path)
    check(path,5)


def check(path,count):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==65
    def values(index):
        acc = doc['accessors'][index]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,-1)
    t = np.linspace(0,48,1153)
    for i,ch in enumerate(anim['channels']):
        b,j = divmod(i,13)
        n = ch['target']['node']
        node = doc['nodes'][n]
        assert ch['target']['path']=='rotation'
        if not j:
            assert n in doc['scenes'][0]['nodes']
            assert node['translation']==[0,11,BAYS[b]]
            parent = node
        else:
            assert n in parent['children'] and len(node['children'])==count
            assert np.allclose(node['translation'],pivot(j-1))
        sampler = anim['samplers'][ch['sampler']]
        assert np.allclose(values(sampler['input'])[:,0],t)
        a = t*np.pi/48*(-1)**(b+bool(j))
        assert np.allclose(values(sampler['output']),np.column_stack([0*t,0*t,np.sin(a),np.cos(a)]))
