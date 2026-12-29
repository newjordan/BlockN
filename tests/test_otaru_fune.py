import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.otaru_fune import pedestal, members, fleet, crane, AXES
from core.architecture.timber_monuments import builder
from scripts import otaru_fune_plates as plates


def fit(parts,t):
    pile,table,key,pivot = parts
    for m,radii in [(pile,[.65]),(table,[.65,1.45]),(key,[1.75])]:
        for radius in radii:
            for x in (-radius,radius):
                for y in (-.65,-.35+x*t):
                    for z in (-.14,.14):
                        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    np.testing.assert_allclose(pivot.bounds,[[-.54,0,-.54],[.54,1.2,.54]],atol=1e-9)


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in pedestal()]
    fit(parts,.04)
    parts[part].apply_translation(np.eye(3)[axis]*.045)
    with pytest.raises(AssertionError):
        fit(parts,.04)


@pytest.mark.parametrize('t',[.02,.04,.07])
def test_stock(t):
    parts = [m for r,m in pedestal(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx(6*1.3**2+2.9**2+.6*.28*.3)
    race = next(crane())[1]
    assert np.linalg.norm(race.vertices[:,[0,2]],axis=1).min()*np.cos(np.pi/48)>.54


def test_port():
    assert builder('otaru_fune') is members
    c = Counter(r for r,m in members())
    assert (c['race'],c['web'],c['deck'],c['tread'],c['spar'],c['cargo'])==(4,160,320,200,8,40)
    assert c['snow']>15000


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',fleet)
    path = tmp_path/'sample.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==12
    def data(i):
        ch = anim['channels'][i]
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1)
    moved = set()
    for i,axis in enumerate(AXES):
        rope,hook,slew = [ch['target']['node'] for ch in anim['channels'][3*i:3*i+3]]
        node = doc['nodes'][slew]
        assert node['children'][-2:]==[rope,hook] and tuple(node['translation'])==axis
        assert doc['nodes'][rope]['translation']==[0,8,0]
        for n in (rope,hook):
            moved.update(doc['nodes'][n]['children'])
        moved.update(node['children'][:-2])
        scale,lift,q = map(data,range(3*i,3*i+3))
        np.testing.assert_allclose(8-10*scale[:,1],lift[:,1]-2,atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        angle = -2*np.arcsin(q[:,1])
        assert angle.max()==pytest.approx(np.pi/2)
        assert np.all(lift[(angle>.001)&(angle<1.57),1]==8)
        assert np.any((angle>1.57)&(lift[:,1]<.01))
        np.testing.assert_allclose(angle[[0,-1]],0,atol=1e-7)
    assert len(moved)==316
