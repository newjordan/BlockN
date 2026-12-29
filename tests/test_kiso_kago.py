import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.kiso_kago import frame, LEVELS, members, car, action
from core.architecture.timber_monuments import builder
from scripts import kiso_kago_plates as plates


def fit(parts,t):
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,h in enumerate(LEVELS):
        tie = parts[4+i*3]
        for j,s in enumerate((-1,1)):
            for x,y,z in product((4.55,5.45),(0,.8),(-.23,.23)):
                has(parts[j],[s*x,h+y,z])
            for m,a in [(tie,.4),(parts[2+i*3+j],.68)]:
                for y,z in product((-a,a),(-.1,.1)):
                    for x in (5.45,5.65+y*t):
                        has(m,[s*x,h+.4+y,z])


@pytest.mark.parametrize('part',range(23))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in frame()]
    fit(parts,.09)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.09)


@pytest.mark.parametrize('t',[.05,.09,.14])
def test_stock(t):
    parts = [m for r,m in frame(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(77*.9**2+7*(10.2*.46*.8+2*.2*.2*.56))


def test_ascent():
    assert builder('kiso_kago') is members
    counts = Counter()
    for role,m in members():
        counts[role] += 1
        if role == "taruki":
            assert 38 < m.bounds[0,1] < m.bounds[1,1] < 47
    assert (counts['kusabi'],counts['rim'],counts['kawara'])==(84,288,14784)
    for r,m in car():
        a,b = m.bounds
        assert max(abs(a[0]),b[0])<2.05 and max(abs(a[2]),b[2])<2.15
        assert a[1]+2>0 and b[1]+26<31.45


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',action)
    path = tmp_path/'lift.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==15
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(865,-1)
    for i,ch in enumerate(anim['channels']):
        j,k = divmod(i,5)
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==(90,1,90,1,109)[k]
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0].astype(float)
        np.testing.assert_allclose(time,np.linspace(0,36,865))
        d = 12*np.cos(time*np.pi/18+j*2*np.pi/3)
        q = data(sampler['output'])
        s = -1 if k<2 else 1
        if k==4:
            travel = 5*np.unwrap(np.arctan2(q[:,2],q[:,3]))
            np.testing.assert_allclose(travel,d-d[0],atol=4e-6)
        elif k%2:
            np.testing.assert_allclose(q[:,1]*(16-s*d[0]),16-s*d,atol=2e-6)
        else:
            np.testing.assert_allclose(q[:,1],s*(d-d[0]),atol=1e-6)
