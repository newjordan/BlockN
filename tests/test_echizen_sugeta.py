from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.echizen_sugeta import stock, members, moving, stations, DROP
from core.architecture.timber_monuments import builder
from scripts import echizen_sugeta_plates as plates


def fit(parts,draft):
    fork,tenon,left,right,pillow = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,key in [(-1,left),(1,right)]:
        for m,w in [(fork,.32),(tenon,.14),(key,.5)]:
            for x,z in product((-w,w),(.1,.22)):
                has(m,[x,2.72,s*z])
                has(m,[x,2.86+s*draft*x,s*z])
    for x,z in product((-.32,.32),(-.36,.36)):
        for m in (tenon,pillow):
            has(m,[x,3.24,z])
        for m in (fork,tenon):
            has(m,[x,3.06,z])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.038)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.038)


@pytest.mark.parametrize('draft',[.02,.038,.06])
def test_stock(draft):
    parts = [m for r,m in stock(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(.64*.72*3.24+2*.12*.14*.36)


def test_guild():
    assert builder('echizen_sugeta') is members
    c = Counter(r for r,m in members())
    assert (c['fork'],c['drift'],c['pulp'],c['bamboo'],c['paper'])==(160,320,40,4160,2400)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'guild.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==120
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1).astype(float)
    moved = set()
    for i,p in enumerate(stations()):
        for j in (2,0,1):
            ch = anim['channels'][3*i+j]
            node = doc['nodes'][ch['target']['node']]
            moved.update(node['children'])
            sampler = anim['samplers'][ch['sampler']]
            t = data(sampler['input'])[:,0]
            np.testing.assert_allclose(t,np.linspace(0,8,385))
            values = data(sampler['output'])
            if j==2:
                assert ch['target']['path']=='translation'
                d = values
                assert d[:,1].max()>.069 and abs(d[:,2]).max()+.77<1.4
                continue
            assert ch['target']['path']=='rotation'
            np.testing.assert_allclose(node['translation'],p+[0,0,1.24*j-.62])
            a = 2*np.arctan2(values[:,0],values[:,3])
            np.testing.assert_allclose(a,.24*np.sin(np.linspace(0,8,385)*np.pi+i*np.pi/5),atol=1e-7)
            # Check closure both on keys and midway through SLERP vs linear tray travel.
            for angle,delta in [(a,d),((a[:-1]+a[1:])/2,(d[:-1]+d[1:])/2)]:
                eye = DROP*np.column_stack([0*angle,1-np.cos(angle),-np.sin(angle)])
                assert np.linalg.norm(eye-delta,axis=1).max()<.0001
    assert len(moved)==40*(18+10+117)
