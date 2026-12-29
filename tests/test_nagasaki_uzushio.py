import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.nagasaki_uzushio import socket, members, STATIONS, carousel
from core.architecture.timber_monuments import builder
from scripts import nagasaki_uzushio_plates as plates


def fit(parts,w):
    staff,beam,key = parts
    for m in (staff,beam):
        for p in product((-.13,.13),(0,.52),(-.13,.13)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m,d in ((staff,.13),(key,.49)):
        for p in product((-w,w),(.52,.68),(-d,d)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('member',range(3))
def test_damage(axis,member):
    parts = [m for _,m in socket()]
    fit(parts,.08)
    parts[member].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('w',[.055,.08,.1])
def test_stock(w):
    parts = [m for _,m in socket(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    full = .4**2*6.5+.26**2*.29+1.96*.64*.52+2*w*.16*(.98-.26)
    assert sum(m.volume for m in parts)==pytest.approx(full)


def test_motion(tmp_path):
    assert builder('nagasaki_uzushio') is members
    path = tmp_path/'light.glb'
    plates.build(path,carousel)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==43
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1).astype(float)
    moved = set()
    t = np.linspace(0,24,577)
    for j,ch in enumerate(anim['channels']):
        n = ch['target']['node']
        node = doc['nodes'][n]
        sampler = anim['samplers'][ch['sampler']]
        np.testing.assert_allclose(data(sampler['input'])[:,0],t)
        v = data(sampler['output'])
        np.testing.assert_allclose(v[0],node[ch['target']['path']])
        if not j:
            parent = node
            assert n in doc['scenes'][0]['nodes']
            assert not v[:,[0,2]].any()
            np.testing.assert_allclose(2*np.arctan2(v[:,1],v[:,3]),t*np.pi/12,atol=1e-6)
        else:
            assert n in parent['children'] and ch['target']['path']=='translation'
            assert not v[:,[0,2]].any()
            h = v[:,1]
            np.testing.assert_allclose(h,5+np.sin(STATIONS[j-1]*2*np.pi/9-t*np.pi/2),atol=3e-7)
            assert min(h-6.5)>-2.65 and max(h-6.5)<1 and min(h)>2
        moved.update(k for k in node['children'] if 'mesh' in doc['nodes'][k])
    assert len(moved)==216+42*3+39*131+3*26
    assert moved.isdisjoint(doc['scenes'][0]['nodes'])
