import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.aomori_koi import rocker, members, carp
from core.architecture.timber_monuments import builder
from scripts import aomori_koi_plates as plates


def fit(parts,t):
    spine,shaft,*keys = parts
    for x,y,z in product([-.48,.48],[-.48,.48],[-.6,.6]):
        for m in spine,shaft:
            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for s,key in zip((-1,1),keys):
        for m,w in [(shaft,.48),(key,1)]:
            for x,y in product([-w,w],[-.16,.16]):
                for z in (.6,.88+t*x):
                    assert np.linalg.norm(m.vertices-[x,y,s*z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in rocker()]
    fit(parts,.08)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('t',[.04,.08,.16])
def test_stock(t):
    parts = [m for r,m in rocker(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.5*4.86*1.2+5.8*.96**2+2*1.04*.32*.28)


def test_sweep():
    assert builder('aomori_koi') is members
    for r,m in carp(0):
        assert m.is_volume
        x,y,z = m.vertices.T
        if r=='journal':
            assert np.hypot(x,y).max()<.41*np.cos(np.pi/32)
        else:
            assert abs(z).max()<=3.5
            assert np.hypot(x,y).max()<11
            assert (5+np.minimum(y,y*np.cos(.4))-abs(x)*np.sin(.4)).min()>0


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'BAYS',[-22,0])
    monkeypatch.setattr(plates,'members',lambda: ((r,m.apply_translation([x,5,0]))
                        for x in plates.BAYS for r,m in rocker()))
    path = tmp_path/'koi.glb'
    plates.build(path)
    check(path,4)


def check(path,count=2634):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==len(plates.BAYS)
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==count
        assert node['translation']==[plates.BAYS[i],5,0]
        assert ch['target']['path']=='rotation' and ch['sampler']==i
        acc = doc['accessors'][anim['samplers'][i]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert not q[:,:2].any() and np.allclose(np.linalg.norm(q,axis=1),1)
        assert np.allclose(q[[0,-1]],[0,0,0,1])
        assert q[288,2]==pytest.approx(-np.sin(.2*np.sin(i*np.pi/3)),abs=1e-7)
        assert .18<abs(q[:,2]).max()<.2
