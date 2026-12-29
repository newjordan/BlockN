import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.otaru_mugi import members, moving, pinned, QUAYS, LOOP
from core.architecture.timber_monuments import builder
from scripts import otaru_mugi_plates as plates


def fit(parts):
    for base,x in [(0,-3),(3,3)]:
        for i,t in enumerate((-1,1)):
            for index,width in [(base,.24),(6,.48),(base+i+1,.7)]:
                for z in (-width,width):
                    for dx in (-.07,.07):
                        for dy in (-.09,.09):
                            p = [x+.19*t+dx,19+dy-.08*z*t*np.sign(x),z]
                            assert np.linalg.norm(parts[index].vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(7))
def test_damage(axis,part):
    parts = [m for r,m in pinned()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('slope',[0,.08,.14])
def test_stock(slope):
    parts = [m for r,m in pinned(slope)]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    expected = 2*(18.4+.82*.48*.4)+8*1.2*.96+4*.44*.14*.18
    assert sum(m.volume for m in parts)==pytest.approx(expected)


def test_exchange():
    assert builder('otaru_mugi') is members
    c = Counter(r for r,m in members())
    assert c['pin']==40 and c['crate']==1296 and c['belt']==330
    assert c['lip']==120 and c['lintel']==10


def test_cycle(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'cycle.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==240
    for j,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        v = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        if j%2==0:
            assert ch['target']['path']=='translation'
            radial = v.astype(float)
            radial[:,0] -= QUAYS[j//48]
            radial[:,1] -= radial[:,1].clip(3,19)
            assert np.allclose(v[0],v[-1])
            assert np.max(abs(np.linalg.norm(np.diff(v,axis=0),axis=1)-LOOP/576))<1.5e-5
        else:
            assert ch['target']['path']=='rotation'
            assert np.allclose(v[0],-v[-1],atol=1e-6)
            assert np.allclose(radial[:,0],1.6*(1-2*v[:,2]**2),atol=3e-6)
            assert np.allclose(radial[:,1],3.2*v[:,2]*v[:,3],atol=3e-6)
