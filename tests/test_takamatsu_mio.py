import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.takamatsu_mio import guide, members, action, indicator, tower
from core.architecture.timber_monuments import builder
from scripts import takamatsu_mio_plates as plates


def fit(parts,t):
    rail = parts[-1]
    for s,pile,key in [(-1,*parts[:2]),(1,*parts[2:4])]:
        for x,y,z in product((2,3),(7,7.8),(-.32,.32)):
            assert np.linalg.norm(pile.vertices-[s*x,y,z],axis=1).min()<1e-8
        for m,d in [(rail,.32),(key,.86)]:
            for y,z in product((7.3,7.5),(-d,d)):
                for x in (3,3.16+t*z):
                    assert np.linalg.norm(m.vertices-[s*x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in guide()]
    fit(parts,.06)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('t',[.03,.06,.1])
def test_stock(t):
    parts = [m for r,m in guide(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        42+5.2*.8*.64-.48**2*.8+2*.16*.2*(1.72-.64))


def test_sweep():
    assert builder('takamatsu_mio') is members
    counts = Counter(r for r,m in tower())
    assert counts['kawara']==2048 and counts['kusabi']==2
    rail = list(guide())[-1][1]
    for point in product((-.24,.24),(7,7.8),(-.24,.24)):
        assert np.linalg.norm(rail.vertices-point,axis=1).min()<1e-8
    for r,m in indicator():
        a,b = m.bounds
        radius = max(*-a[[0,2]],*b[[0,2]])
        assert radius<2 and b[1]+2<16
        if b[1]+2>=7 and a[1]-2<=7.8:
            assert radius<.24
        if b[1]+2>=9:
            assert radius<1.5


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',action)
    path = tmp_path/'tide.glb'
    plates.build(path)
    check(path)

def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==8
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==(85 if i else 1)
        assert ch['target']['path']=='translation'
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,3)
        assert not q[:,[0,2]].any()
        y = q[:,1]
        np.testing.assert_allclose(y,2*np.sin(np.linspace(0,4*np.pi,1153)),atol=1e-6)
