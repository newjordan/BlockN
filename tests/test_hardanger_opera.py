from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.hardanger_opera import bearing, members, rotor
from core.architecture.timber_monuments import builder
from scripts import hardanger_opera_plates as plates


def check(parts):
    assert np.linalg.norm(sum(m.volume*m.center_mass for m in parts))<1e-8
    for s,pin,spar in [(-1,parts[1],parts[5]),(1,parts[3],parts[6])]:
        for x in (4*s-.07,4*s+.07):
            for m,y in [(parts[0],.5),(spar,.18),(pin,.66)]:
                assert np.linalg.norm(m.vertices-[x,y,.07],axis=1).min()<1e-8


@pytest.mark.parametrize('index',range(21))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in rotor()]
    check(parts)
    parts[index].apply_translation(.15*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts)


def test_balance_and_clearance(tmp_path,monkeypatch):
    rig = list(rotor())
    assert all(m.is_volume for _,m in rig)
    assert sum(m.volume for _,m in rig[:7])==pytest.approx(12+2*(.42*.36*5+.14**2*.32+rig[2][1].volume))
    monkeypatch.setattr(plates,'members',lambda:iter(list(rotor())+[('socket',bearing())]))
    path = tmp_path/'balance.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    sampler, = anim['samplers']
    parent = doc['nodes'][anim['channels'][0]['target']['node']]
    assert len(parent['children'])==21
    ac = doc['accessors'][sampler['output']]
    view = doc['bufferViews'][ac['bufferView']]
    q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(97,4)
    assert np.allclose(2*np.arcsin(q[:,0]),.53*np.sin(np.arange(97)*np.pi/48))
    walls = bearing()
    inner = -walls.face_normals[np.linalg.norm(walls.triangles_center[:,1:],axis=1)<.4,1:]
    assert len(inner)==64
    for x,y,z,w in q:
        assert y==z==0 and x*x+w*w==pytest.approx(1)
        rotation = np.array([[1-2*x*x,-2*x*w],[2*x*w,1-2*x*x]])
        journal = rig[2][1].vertices[:,1:]@rotation.T
        assert (journal@inner.T/np.linalg.norm(inner,axis=1)).max()<.395*np.cos(np.pi/32)
        assert np.linalg.norm(sum(m.volume*(rotation@m.center_mass[1:]) for _,m in rig))<1e-8


def test_naves():
    assert builder('hardanger_opera') is members
    counts = Counter(r for r,m in members())
    assert counts['axle']==28
    assert counts['socket']==counts['trenail']==56
    assert counts['mast']==224
    assert counts['tar']+counts['slate']>12000
