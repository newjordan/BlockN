import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.naruto_ningyo import BAYS, rocker, members, place, doll
from core.architecture.timber_monuments import builder
from scripts import naruto_ningyo_plates as plates


def fit(parts,p):
    for s,pin in zip((-1,1),parts[2:]):
        for dx,y,z in product((-.09,.09),(9.65,10.35),(-.09,.09)):
            for m in parts[:2]:
                assert np.linalg.norm(m.vertices-[p*s+dx,y,z],axis=1).min()<1e-8
        assert np.allclose(pin.bounds,[[s*p-.09,9,-.09],[s*p+.09,11,.09]])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_shift(part,axis):
    parts = [m for r,m in rocker()][:4]
    fit(parts,.32)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.32)


@pytest.mark.parametrize('pitch',[.22,.32,.52])
def test_stock(pitch):
    parts = [m for r,m in rocker(pitch)][:4]
    fit(parts,pitch)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.6**2*1.56+10.4*.7*.62+2*.18**2*.4)


def test_bowl():
    assert builder('naruto_ningyo') is members
    c = Counter(r for r,m in members())
    assert c['peg']==10 and c['mask']==10 and c['seat']==760
    assert c['kawara']==21240 and c['tread']==342


def test_wave(tmp_path,monkeypatch):
    def rig():
        for x in BAYS:
            yield from place(rocker(),x,0)
            for s in (-1,1):
                yield from place(doll('red'),x+s*5,0)
    monkeypatch.setattr(plates,'members',rig)
    path = tmp_path/'wave.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==15
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        if i%3==0:
            beam = node
            assert node['translation']==[BAYS[i//3],10,0]
        else:
            assert ch['target']['node'] in beam['children']
            assert node['translation']==[-5 if i%3==1 else 5,0,0]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,:2].any()
        theta = 2*np.arctan2(q[:,2],q[:,3])
        if i%3==0:
            angle = theta
            assert .2<abs(angle).max()<.361 and np.all(2.9-5*abs(np.sin(angle))>1)
        else:
            assert np.allclose(theta,-angle)
