import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.naruto_uzu import members, cheeks, spindle, motion, SITES
from core.architecture.timber_monuments import builder
from scripts import naruto_uzu_plates as plates


def fit(parts):
    west,east,shaft,bush,ring,key = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for a,b in product((-1,1),repeat=2):
        for m in (west,east):
            seat(m,(0,a*.4,b*.35))
        for m in (shaft,bush,ring):
            seat(m,(a*.2,.4,b*.2))
        for m in (shaft,key):
            for y in (.66,.84):
                seat(m,(a*.2,y,b*.09))
        seat(ring,(a*.2,.66,b*.2))


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in (*cheeks(),*spindle())]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in (*cheeks(),*spindle())]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(
        .8*(1.7*1.6-area*.35**2)+9.2*.16+.82*.18**2+
        .8*(area*.344**2-.16)+.26*(area*.62**2-.16))
    assert .344 < .35*np.cos(np.pi/48)
    assert builder('naruto_uzu') is members
    c = Counter(r for r,m in members())
    assert c['east']==c['west']==c['thrust']==11 and c['paddle']==352
    assert c['pile']==161 and c['gold']==86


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
    assert len(anim['channels'])==11
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        assert node['translation']==[SITES[i],0,-8]
        child = doc['nodes'][node['children'][0]]
        assert child['translation']==[-SITES[i],0,8] and len(child['children'])==56
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,::2].any()
        phase = np.unwrap(2*np.arctan2(q[:,1],q[:,3]).astype(float))
        expected = (4+i%4)*np.pi*(1-np.cos(np.linspace(0,2*np.pi,577)))*(-1)**i
        assert np.allclose(phase,expected,atol=1e-6)
