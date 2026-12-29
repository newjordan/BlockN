import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.fukui_kami import drum, motion, members, SITES, HEIGHT
from core.architecture.timber_monuments import builder
from scripts import fukui_kami_plates as plates


def fit(parts):
    shaft,*sides = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,(hub,pin,cam,neck) in zip((-1,1),(sides[:4],sides[4:])):
        for a,b,c in product((-1,1),repeat=3):
            for m in (shaft,pin,hub):
                seat(m,(2*s+a*.08,b*.06,c*.16))
            for m in (pin,hub):
                seat(m,(2*s+a*.08,b*.06,c*.32))
            for m in (hub,cam):
                seat(m,(2*s+a*.42,b*.32,c*.32))
            seat(neck,(4*s+a*.42,b*.16,c*.16))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(9))
def test_damage(axis,part):
    parts = [m for r,m in drum()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in drum()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    disk = 24*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(9.2*.32**2+1.68*(1.09*disk-2*.32**2))


def test_valley():
    assert builder('fukui_kami') is members
    c = Counter(r for r,m in members())
    assert c['cam']==c['pin']==c['mallet']==c['guide']==18
    assert c['kawara']==12960 and c['washi']==576 and c['spire']==3


def test_beating(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'mill.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==27
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        x,z = SITES[i//3]
        assert acc['count']==577
        data = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        if i%3==0:
            assert node['translation']==[0,HEIGHT,z]
            child = doc['nodes'][node['children'][0]]
            assert child['translation']==[0,-HEIGHT,-z] and len(child['children'])==9
            assert np.allclose(np.linalg.norm(data,axis=1),1) and not data[:,1:3].any()
            phase = np.unwrap(2*np.arctan2(data[:,0],data[:,3]).astype(float))
            assert np.allclose(phase,np.linspace(0,2*np.pi*(4+abs(z)//4),577),atol=1e-6)
        else:
            assert len(node['children'])==3 and not data[:,::2].any()
            s = 2*(i%3)-3
            cam = [m for r,m in drum() if r=='cam'][int(s>0)]
            y,w = cam.vertices[:,1:].T
            top = (np.cos(phase[:,None])*y-np.sin(phase[:,None])*w).max(1)
            assert max(abs(top-(1+.4*s+data[:,1])))<1e-6
            # Facets can lower the tangent by up to one sagitta.
            sag = 1-np.cos(np.pi/48)
            assert .30 < min(HEIGHT+top-2.64) < .32
            assert .8-1e-7 <= np.ptp(top) <= .8+sag
