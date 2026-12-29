import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.chichibu_hoshi import guide, members, float_unit
from core.architecture.timber_monuments import builder
from scripts import chichibu_hoshi_plates as plates


def fit(parts):
    for m,ends,heights in zip(parts,[(-.4,.4),(-.8,-.4,.4,.8),(-.9,1.2)],[(9,12),(9,),(9,)]):
        for x in ends:
            for h in heights:
                for dy,w in [(-.16,.15),(.16,.21)]:
                    for z in (-w,w):
                        assert np.linalg.norm(m.vertices-[x,h+dy,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in guide()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in guide()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = .36*.32
    assert [m.volume for m in parts]==pytest.approx([.8**2*9.7-1.6*area,
        (1.6**2-.8**2)*1.4-.8*area,2.1*area])


def test_parade():
    assert builder('chichibu_hoshi') is members
    c = Counter(r for r,m in members())
    assert c['bolt']==c['mast']==c['collar']==28
    assert c['wheel']==42 and c['coffer']==1729 and c['kawara']==12600


def test_interlock(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',float_unit)
    path = tmp_path/'star.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def channel(ch):
        node = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][i]['name'].split('.')[1] for i in node['children'])
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return roles,np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(129,3)
    (roof,d),(keys,b) = map(channel,anim['channels'])
    assert keys=={'bolt':4} and roof['collar']==4 and roof['kawara']==1800
    assert not (roof['mast'] or roof['wheel'] or d[:,[0,2]].any())
    assert np.array_equal(b[:,1:],d[:,1:])
    assert np.array_equal(b[[0,64,128]],[[0,0,0],[0,3,0],[0,0,0]])
    # Both endpoints of every moving interval clear stem and retain outer cheek.
    for j in np.flatnonzero(np.diff(d[:,1])):
        assert np.all((b[j:j+2,0]-.9>.4)&(b[j:j+2,0]-.9<.8))
