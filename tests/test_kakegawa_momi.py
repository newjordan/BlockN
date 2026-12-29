from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.kakegawa_momi import members, moving, stock, stations
from core.architecture.timber_monuments import builder
from scripts import kakegawa_momi_plates as plates


def fit(parts,draft):
    for m,length,points in zip(parts,[1.6,1.6,1.8,1.1],[
        [(-.2,.4),(.2,.4),(-.16,.6),(.16,.6)],
        [(-.2,.4),(-.16,.6),(None,.4),(None,.6),(-.1,.76),(.1,.76)],
        [(None,.4),(None,.6),(.2,.4),(.16,.6)],
        [(-.102,.76),(.102,.76),(-.102,.62),(.102,.62)]],strict=True):
        for z in (-length,length):
            for x,y in points:
                p = [.116+draft*z if x is None else x,y,z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.008)
    parts[part].apply_translation(.035*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.008)


@pytest.mark.parametrize('draft',[.003,.006,.008])
def test_stock(draft):
    parts = [m for r,m in stock(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        (.64*.6+.2*.16)*3.2+.4*.2*(.18-.116)+(.46*.32-.204*.14)*2.2)


def test_terraces():
    assert builder('kakegawa_momi') is members
    c = Counter(r for r,m in members())
    assert c['gib']==c['way']==c['shoe']==192
    assert c['platen']==c['bed']==48 and c['tea']+c['bud']==10800
    assert c['tread']==60 and c['hedge']+c['flush']==1008


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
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
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1)
    moved = set()
    roots = set(doc['scenes'][0]['nodes'])
    assert len(anim['channels'])==96
    for i,p in enumerate(stations()):
        travel = np.zeros((193,3))
        for j in range(2):
            ch = anim['channels'][2*i+j]
            idx = ch['target']['node']
            children = doc['nodes'][idx]['children']
            assert ch['target']['path']=='translation'
            if j:
                assert idx in roots and children[-1]==upper and len(children)==9
                children = children[:-1]
            else:
                upper = idx
                assert idx not in roots and len(children)==232
            moved.update(children)
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,8,193))
            d = data(sampler['output'])
            assert not np.delete(d,2*j,axis=1).any()
            assert abs(d).max()+1.1<1.6 and abs(d).max()+.84<1.26
            travel += d
        orbit = travel[:,0]+1j*travel[:,2]
        np.testing.assert_allclose(orbit,.32*np.exp(1j*(np.linspace(0,8*np.pi,193)+i*np.pi/8)),atol=1e-7)
    assert len(moved)==11520 and not roots.intersection(moved)
