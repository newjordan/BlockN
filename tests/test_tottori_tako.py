import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tottori_tako import pedestal, fork, spar, motion, members, STATIONS, HEIGHT
from core.architecture.timber_monuments import builder
from scripts import tottori_tako_plates as plates


def joint():
    return [m for parts in (pedestal(),fork(),spar()) for r,m in parts]


def fit(parts):
    base,pivot,swivel,bridge,left,a,right,b,pin,hub,shoe,mast,p,q = parts
    def seat(m,*pos):
        assert np.linalg.norm(m.vertices-pos,axis=1).min()<1e-8
    for s,t in product((-1,1),repeat=2):
        seat(base,s,-3,t)
        seat(pivot,.38,-2.2+.8*s,0)
        seat(swivel,.74*s,-3,.74*t)
        seat(bridge,1.26*s,-1.4,.65*t)
        seat(pin,1.4*s,.25*t,0)
        seat(hub,.74*s,.254*t,0)
        for side,arm,ear in [(-1,left,a),(1,right,b)]:
            seat(arm,side+.26*s,-.5,.5*t)
            seat(ear,side+.26*s,.25*t,0)
        for m in shoe,mast:
            seat(m,.2*s,.62,.17*t)
            seat(m,.2*s,1.5,.17*t)
        for peg,y in [(p,.8),(q,1.16)]:
            for h in y,y+.14:
                seat(peg,.07*s,h,.56*t)
                for m in shoe,mast:
                    seat(m,.07*s,h,.17*t)


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(14))
def test_damage(axis,part):
    parts = joint()
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = joint()
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[-4:])==pytest.approx(.96*.8+.56*.44*22.5+2*.14**2*.32)
    assert .254*np.cos(np.pi/48)>.25 and .385*np.cos(np.pi/48)>.38


def test_festival():
    assert builder('tottori_tako') is members
    c = Counter(r for r,m in members())
    assert c['swivel']==c['hub']==7 and c['peg']==14 and c['batten']==21
    assert c['seat']==732 and c['mat']==1305


def test_wind(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'wind.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==14
    nodes = doc['nodes']
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        idx = ch['target']['node']
        node = nodes[idx]
        x = STATIONS[i//2]
        assert acc['count']==577 and ch['target']['path']=='rotation'
        data = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        child = nodes[node['children'][0]]
        assert child['translation']==[-x,-HEIGHT,0]
        assert len(child['children'])==(968 if i%2 else 7)
        if i%2:
            assert yaw['children'][1]==idx and 'translation' not in node
        else:
            yaw = node
            assert node['translation']==[x,HEIGHT,0] and idx in doc['scenes'][0]['nodes']
        assert np.allclose(np.linalg.norm(data,axis=1),1) and not data[:,[i%2,2]].any()
        phase = np.degrees(2*np.arctan2(data[:,1-i%2].astype(float),data[:,3]))
        wave = np.linspace(0,2*np.pi,577)-i//2*np.pi/3
        if i%2:
            assert np.allclose(phase,19*np.sin(2*wave),atol=1e-5)
            # Project the swept paper envelope into the station's half-bay.
            depth = 24*np.abs(np.sin(np.radians(phase)))+.37
            assert np.max(6*np.cos(turn)+depth*np.abs(np.sin(turn)))<9
        else:
            assert np.allclose(phase,24*np.sin(wave),atol=1e-5)
            turn = np.radians(phase)
