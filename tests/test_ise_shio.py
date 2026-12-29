import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.ise_shio import rocker, members, motion
from core.architecture.timber_monuments import builder
from scripts import ise_shio_plates as plates


def fit(parts):
    lever,shaft,left,a,right,b = parts
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,key,journal in [(-1,left,a),(1,right,b)]:
        for y,z in product((-.25,.25),repeat=2):
            for m in (lever,shaft):
                corner(m,(.5*s,y,z))
            for m in (shaft,journal):
                corner(m,(1.8*s,y,z))
            for x in (.5*s,.7*s*(1+.1*z)):
                for m in (shaft,key):
                    corner(m,(x,y*.4,z))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(6))
def test_damage(axis,part):
    parts = [m for r,m in rocker() if r!='stud']
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in rocker() if r in ('lever','arbor','key')]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(12.7*1.06+2.6*.25+2*.2*.2*1.1)
    assert .44*np.cos(np.pi/48)>.43


def test_terrace():
    assert builder('ise_shio') is members
    c = Counter(r for r,m in members())
    assert c['lever']==c['float']==19 and c['key']==c['bearing']==c['salt']==38
    assert c['pile']==351 and c['mune']==5 and c['offering']==15


def test_tide(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'tide.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==4
    tracks = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        if node['name']=='lever':
            assert node['translation']==[0,10,0]
            node2 = doc['nodes'][node['children'][0]]
            assert node2['translation']==[0,-10,0] and len(node2['children'])==190
        else:
            assert len(node['children'])==(1 if node['name']=='sea' else 133)
        assert acc['count']==577
        tracks[node['name']] = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
    q = tracks['lever']
    theta = 2*np.arctan2(q[:,0],q[:,3])
    assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,1:3].any()
    f = tracks['float']
    assert np.allclose(f,-tracks['tray']) and np.array_equal(f[:,1],tracks['sea'][:,1])
    assert np.allclose(f[:,1],6*np.sin(theta),atol=1e-6)
    assert np.allclose(f[:,2],6*(1-np.cos(theta)),atol=1e-6)
    assert np.ptp(f[:,1])==3 and (6.8-f[:,1]).min()>4
