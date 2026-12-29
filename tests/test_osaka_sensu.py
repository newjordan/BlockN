import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.osaka_sensu import root, motion, members, STAGES, HEIGHT
from core.architecture.timber_monuments import builder
from scripts import osaka_sensu_plates as plates


def fit(parts):
    eye,socket,rib,key = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,t in product((-1,1),repeat=2):
        seat(eye,(.6*s,.6,.1*t))
        for m in socket,rib:
            seat(m,(.1*s,.74,.1*t))
            seat(m,(.1*s,1.2,.1*t))
        for y in .92,1.02:
            for m in socket,rib,key:
                seat(m,(.1*s,y,.04*t))
            for m in socket,key:
                seat(m,(.32*s,y,.04*t))
    assert eye.bounds[1,1]==pytest.approx(socket.bounds[0,1])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for r,m in root()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in root()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    disk = 24*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.2*(1.44-disk*.304**2+.64*.6+.32*13.8))
    assert .304*np.cos(np.pi/48)>.3


def test_theatre():
    assert builder('osaka_sensu') is members
    c = Counter(r for r,m in members())
    assert c['eye']==c['key']==c['rib']==45 and c['washer']==42
    assert c['pile']==275 and c['cushion']==660 and c['axle']==3


def test_sunrise(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'sun.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==45
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        x = STAGES[i//15]
        assert acc['count']==577 and ch['target']['path']=='rotation'
        data = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert node['translation']==[x,HEIGHT,0]
        child = doc['nodes'][node['children'][0]]
        assert child['translation']==[-x,-HEIGHT,0] and len(child['children'])==48
        assert np.allclose(np.linalg.norm(data,axis=1),1) and not data[:,:2].any()
        phase = np.degrees(2*np.arctan2(data[:,2].astype(float),data[:,3]))
        spread = 5.5+4.5*np.cos(np.linspace(0,4*np.pi if x else 2*np.pi,577))
        assert np.allclose(10*(i%15-7)+phase,(i%15-7)*spread,atol=1e-5)
