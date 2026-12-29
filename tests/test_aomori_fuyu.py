import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.aomori_fuyu import clevis, members, wave, pendulum, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import aomori_fuyu_plates as plates


def fit(parts):
    shaft,left,a,right,b,bush = parts
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,key,cheek in [(-1,left,a),(1,right,b)]:
        for y,z in product((-.24,.24),repeat=2):
            corner(bush,(.6*s,y,z))
            for x in (.6*s,1.1*s):
                for m in (shaft,cheek):
                    corner(m,(x,y,z))
            for x in (1.1*s,1.32*s*(1+.08*y)):
                for m in (key,shaft):
                    corner(m,(x,y,z/2.4))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(6))
def test_damage(axis,part):
    parts = [m for r,m in clevis()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in clevis()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:-1])==pytest.approx(2.2*.48**2+2.56*1.04+2*.22*.2*.8)
    assert .43*np.cos(np.pi/48)>.42


def test_hall():
    assert builder('aomori_fuyu') is members
    c = Counter(r for r,m in members())
    assert c['eye']==c['shaft']==c['hide']==26 and c['tusk']==52
    assert c['lacquer']==13 and c['kawara']==86*220


def test_antiphony(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',wave)
    path = tmp_path/'wave.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==26
    stock = list(pendulum())
    for i,(pivot,ch) in enumerate(zip(PIVOTS,anim['channels'])):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',577*4,end+8+view['byteOffset']).reshape(577,4)
        node = doc['nodes'][ch['target']['node']]
        offset = doc['nodes'][node['children'][0]]
        assert np.allclose(node['translation'],pivot) and np.allclose(offset['translation'],-np.array(pivot))
        assert len(offset['children'])==len(stock)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,1:3].any()
        theta = np.sign(pivot[2])*2*np.arctan2(q[:,0],q[:,3])
        gap = 2.9+7*np.sin(theta)-.8-2.1
        assert gap.min()>=-1e-7 and np.rad2deg(theta.max())==pytest.approx(38)
        strikes = np.flatnonzero(gap[:-1]<1e-6)
        assert np.array_equal(strikes,np.arange(0,576,48)+(4*(i//2)+24*(i%2))%48)
