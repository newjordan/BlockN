import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.toyama_sori import bent, members, motion
from core.architecture.timber_monuments import builder
from scripts import toyama_sori_plates as plates

from core.architecture.toyama_sori import AXES


def fit(parts):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for a,post,key in zip(AXES,parts[1::2],parts[2::2]):
        for s,t in product((-1,1),repeat=2):
            z = .3*t
            for y in (-1,0):
                for m in (post,parts[0]):
                    corner(m,(a+.32*s,y,z))
            corner(post,(a+.12*s,.26-.08*z,z))
            corner(key,(a+.12*s,.26-.08*t,t))
            corner(key,(a+.12*s,0,t))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(9))
def test_damage(axis,part):
    parts = [m for r,m in bent(37)]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in bent(37)]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(16*1.24+4*(36*1.21+.64*.6*.6+.24*.26*1.4))
    for a,s,t in product((-5.5,-2.5,2.5,5.5),(-1,1),(-1,1)):
        p = (a+.4*s,.375*.62*t,.62*t)
        assert np.linalg.norm(parts[0].vertices-p,axis=1).min()<1e-8


def test_incline():
    assert builder('toyama_sori') is members
    c = Counter(r for r,m in members())
    assert c['capbeam']==33 and c['pier']==c['wedge']==132
    assert c['log']==36 and c['sled']==c['spire']==2 and c['skidrail']==4


def test_counterhaul(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'haul.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==5
    tracks = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        assert acc['count']==577
        tracks[node['name']] = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
    d = tracks['sledR'][:,2]
    assert np.array_equal(d,-tracks['sledL'][:,2])
    assert np.allclose(42*tracks['lineR'][:,2],42-d)
    assert np.allclose(110*tracks['lineL'][:,2],110+d)
    q = tracks['wheel']
    assert np.allclose(np.linalg.norm(q,axis=1),1)
    assert np.allclose(-8*np.unwrap(np.arctan2(q[:,1],q[:,3])),d,atol=2e-5)
    assert np.max(abs(34+d))==68 and np.ptp(d)==136
