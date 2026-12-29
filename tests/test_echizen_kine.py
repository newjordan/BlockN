from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.echizen_kine import stock, members, drive, motion, phase
from core.architecture.timber_monuments import builder
from scripts import echizen_kine_plates as plates


def fit(parts,t):
    left,right,leg,saddle,key,bearing = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,z,h in product((-.16,.16),(-.18,.18),(3.12,3.56)):
        for m in (leg,saddle):
            has(m,[x,h,z])
    for m,w in [(leg,.18),(key,.62)]:
        for x,z in product((-.07,.07),(-w,w)):
            for h in (3.56,3.72+t*z):
                has(m,[x,h,z])
    for x,z in product((-.4,.4),(-.38,.38)):
        for m in (left if x<0 else right,bearing):
            has(m,[x,4.12,z])


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.1)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.1)


@pytest.mark.parametrize('t',[.05,.1,.18])
def test_stock(t):
    parts = [m for r,m in stock(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    volume = .64*.76*3.12+.8*.76*.44+.32*.36*.36+.14*.16*.88
    assert sum(m.volume for m in parts[2:5])==pytest.approx(volume)


def test_valley():
    assert builder('echizen_kine') is members
    c = Counter(r for r,m in members())
    assert (c['cam'],c['journal'],c['vat'],c['washi'],c['bucket'])==(45,48,45,540,120)
    assert c['kawara']>15000


def test_motion(tmp_path,monkeypatch):
    def moving():
        for origin,parts in motion():
            for r,m in parts:
                yield r,m.apply_translation(origin)
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'mill.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==48
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    cams = [m for r,m in drive() if r=='cam']
    moved = set()
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        j = i%16-1
        if j<0:
            sin,cos = q[:,0],q[:,3]
            np.testing.assert_allclose(sin,np.sin(time*np.pi/8),atol=2e-7)
            continue
        _,y,z = cams[j].vertices.T
        # Compare actual polygon support against the flat shoe at every key.
        top = np.outer(cos*cos-sin*sin,y-4.5)-np.outer(2*sin*cos,z)
        gap = .68+.32*np.cos(phase(j))+q[:,1]-top.max(axis=1)
        assert gap.min()>-1e-6 and gap.max()<.00146
        assert len(node['children'])==3
    assert len(moved)==3*(len(list(drive()))+45)
