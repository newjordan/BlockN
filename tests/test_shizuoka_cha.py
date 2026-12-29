import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.shizuoka_cha import saddle, START, members, action, height
from core.architecture.timber_monuments import builder
from scripts import shizuoka_cha_plates as plates


def fit(parts,t):
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for j,s in enumerate((-1,1)):
        for x,y,z in product((-.36,.36),(18.2,19.2),(1.54,2.46)):
            has(parts[2*j],[x,y,s*z])
        for m,a in [(parts[-1],.36),(parts[2*j+1],.85)]:
            for x,y in product((-a,a),(18.5,18.74)):
                for z in (2.46,2.68+t*x):
                    has(m,[x,y,s*z])
    for x,z in product((-.36,.36),(-.1,.1)):
        has(parts[-1],[x,19,z])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in saddle()]
    fit(parts,.08)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('t',[.04,.08,.14])
def test_stock(t):
    parts = [m for r,m in saddle(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(40*1.1*.92+.72*(6-2*.92-.04)+2*.98*.24*.22)


def test_terraces():
    assert builder('shizuoka_cha') is members
    counts = Counter(r for r,m in members())
    assert (counts['kusabi'],counts['cable'],counts['kawara'],counts['shoe'])==(16,384,13520,4)
    for x in range(-36,37,18):
        assert min(height(i) for i in range(x-8,x+9))-2.7 > 11+.22*x+11.6


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',action)
    path = tmp_path/'tea.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(177,-1)
    moved = set()
    for start,ch in zip(START,anim['channels'],strict=True):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==103
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        np.testing.assert_array_equal(data(sampler['input'])[:,0],np.arange(177)/4)
        dx,dy,dz = data(sampler['output']).astype(float).T
        x = start+dx
        assert x.min()==-44 and x.max()==44 and x[0]==x[-1]==start
        assert (abs(np.diff(x))==1).all() and not dz.any()
        np.testing.assert_allclose(dy+height(start),[height(v) for v in x],atol=1e-6)
    assert len(moved)==412
