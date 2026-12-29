import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nagasaki_ja import members, fork, dance, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import nagasaki_ja_plates as plates


def fit(parts):
    pin,key,left,right,heel,bush = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,y,z in product((-.09,.09),(-.22,.22),(1.02,1.19)):
        seat(pin,(x,y,z))
        seat(key,(x,np.sign(y)*.64,z))
    for s,jaw in [(-1,left),(1,right)]:
        for x,y in product((-.22,.22),repeat=2):
            seat(pin,(x,y,.92*s))
            seat(jaw,(x,y,.92*s))
            seat(jaw,(x,y,.5*s))
            seat(bush,(x,y,.5*s))
            seat(heel,(-1.35,np.sign(y)*.46,.92*s))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(6))
def test_damage(axis,part):
    parts = [m for _,m in fork()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in fork()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    gross = .84**2*.22+.44**2*2.3+.18*.17*(1.28-.44)
    gross += .84*(1.83*.92-.44**2)+.3*.92*1.84
    assert sum(m.volume for m in parts[:-1])==pytest.approx(gross)
    assert .37*np.cos(np.pi/48)>.36


def test_wharf():
    assert builder('nagasaki_ja') is members
    c = Counter(r for r,m in members())
    assert c['eye']==c['pin']==c['key']==16 and c['jaw']==32
    assert c['mat']==240 and c['pile']==261 and c['kawara']==8*(19*100+17*36+15*32)


def test_serial_wave(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',dance)
    path = tmp_path/'dance.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==16
    parent = doc['scenes'][0]
    theta = np.zeros(577)
    y = np.full(577,10.)
    for i,ch in enumerate(anim['channels']):
        idx = ch['target']['node']
        assert idx in parent['children' if i else 'nodes']
        parent = doc['nodes'][idx]
        assert parent['translation']==(list(PIVOTS[0]) if not i else [6,0,0])
        offset = doc['nodes'][parent['children'][0]]
        assert np.allclose(offset['translation'],-np.array(PIVOTS[i]))
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',577*4,end+8+view['byteOffset']).reshape(577,4)
        assert not q[:,:2].any() and np.allclose(np.linalg.norm(q,axis=1),1)
        theta += 2*np.arctan2(q[:,2],q[:,3])
        assert abs(theta).max()<=.421 and abs(theta[-1])<1e-6
        y += 6*np.sin(theta)
        assert y.min()>3
        if i==3:
            assert np.ptp(y)>11
        if i%8==7:
            assert np.allclose(y,10,atol=1e-5,rtol=0)
