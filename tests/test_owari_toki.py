import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.owari_toki import members, carriage, bells, facade
from core.architecture.timber_monuments import builder
from scripts import owari_toki_plates as plates


def fit(parts):
    for i,m in enumerate(parts):
        levels = ((.22,.58),(0,.22,.58,.8),(-.1,1.02))[0 if not i else 2-i%2]
        for s in ((-1,1) if not i else (-1,) if i<=2 else (1,)):
            for y in levels:
                for x in (1.28,1.42):
                    for z in (-.11,.11):
                        assert np.linalg.norm(m.vertices-[x*s,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for r,m in carriage()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in carriage()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4.28*.8*.92-2*.52*.36*.8+2*.14*.22*.32)


def test_exchange():
    assert builder('owari_toki') is members
    c = Counter(r for r,m in members())
    assert c['key']==c['fork']==c['guide']==24 and c['bronze']==12
    assert c['counter']==32 and c['kawara']==4*48*76+72*96


def test_cycle(tmp_path,monkeypatch):
    def mechanism():
        yield from facade()
        yield from bells()
    monkeypatch.setattr(plates,'members',mechanism)
    path = tmp_path/'toki.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==13
    for j,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        d = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
        if not j:
            assert np.allclose(np.linalg.norm(d,axis=1),1)
            assert np.allclose(d[::32,3],np.cos(np.arange(13)*np.pi/12))
            continue
        assert len(node['children'])==122 and node['name']==f'hour-{j}'
        assert not d[:,::2].any()
        y = 26+d[:,1]
        assert y.argmin()==32*j-16 and y.min()==22 and y[0]==y[-1]==26
        assert np.all(y-8.55*.62>16) and np.all(y+.8<28) and np.all(y+6.9>28)
