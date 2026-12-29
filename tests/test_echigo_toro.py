import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.echigo_toro import STATIONS, bent, members, drum, place
from core.architecture.timber_monuments import builder
from scripts import echigo_toro_plates as plates


def fit(parts):
    for i,x in enumerate((-4,4)):
        for j,h in enumerate((5.4,13.6)):
            jamb,pin,blade = parts[3*i],parts[3*i+j+1],parts[6+j]
            for dx,dy,dz in product((-.08,.08),(-.08,.08),(-.18,.18)):
                for m in (jamb,blade):
                    assert np.linalg.norm(m.vertices-[x+dx,h+dy,dz],axis=1).min()<1e-8
            assert np.allclose(pin.bounds,[[x-.08,h-.08,-.5],[x+.08,h+.08,.5]])


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('axis',range(3))
def test_shift(part,axis):
    parts = [m for r,m in bent()][:8]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in bent()][:8]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*.72**2*14.6+2*.36*.8*(9.6-1.44)+4*.16**2*.28)


def test_street():
    assert builder('echigo_toro') is members
    c = Counter(r for r,m in members())
    assert c['pin']==36 and c['snow']==10800 and c['seat']==360
    assert c['lath']==2376 and c['tread']==108


def test_spin(tmp_path,monkeypatch):
    def rotors():
        for h,z in STATIONS:
            for r,m in place(drum(),0,z):
                yield r,m.apply_translation([0,h,0])
    monkeypatch.setattr(plates,'members',rotors)
    path = tmp_path/'wave.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==9
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        h,z = STATIONS[i]
        assert node['translation']==[0,h,z]
        sub = doc['nodes'][node['children'][0]]
        assert sub['translation']==[0,-h,-z] and len(sub['children'])==555
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,::2].any()
        theta = 2*np.unwrap(np.arctan2(q[:,1],q[:,3]))
        assert np.allclose(theta,(-1)**i*np.linspace(0,2*np.pi*(2+i%3),577),atol=2e-6)
    v = np.vstack([m.vertices for r,m in drum()])
    assert np.hypot(v[:,0],v[:,2]).max()<3.64 and .28*np.cos(np.pi/48)>.27
    assert v[:,1].min()==pytest.approx(6) and v[:,1].max()<13.2
