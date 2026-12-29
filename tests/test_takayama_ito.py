import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.takayama_ito import crank, follower, motion, members, SITES
from core.architecture.timber_monuments import builder
from scripts import takayama_ito_plates as plates


def fit(parts):
    pin,roller,*sides = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,(web,stub,key,journal) in zip((-1,1),(sides[:4],sides[4:])):
        for a,b in product((-1,1),repeat=2):
            for m in (pin,web):
                seat(m,(s*.86,1+a*.1,b*.1))
            seat(roller,(s*.38,1+a*.1,b*.1))
            for m in (stub,web):
                seat(m,(s*.46,a*.2,b*.2))
            for m in (stub,journal):
                seat(m,(s*2,a*.2,b*.2))
            for m in (stub,key):
                for x in (.86,1.04+.08*b*.2):
                    seat(m,(s*x,a*.08,b*.2))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(10))
def test_damage(axis,part):
    parts = [m for r,m in crank()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in crank() if r not in ('roller','journal')]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        .92*.04+2*(.4*1.67*.64+1.19*.16+.86*.18*.16))
    assert .35*np.cos(np.pi/48)>.34
    slot = next(follower())[1]
    assert slot.is_volume and slot.volume==pytest.approx(.58*(.72*2.8-.364*2.42))


def test_festival():
    assert builder('takayama_ito') is members
    c = Counter(r for r,m in members())
    assert c['slide']==c['mask']==9 and c['cotter']==c['bearing']==18
    assert c['kawara']==37296 and c['drop']==486 and c['kusabi']==540


def test_clocks(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'clocks.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==18
    tracks = []
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        x,z = SITES[i//2]
        if not i%2:
            assert node['translation']==[0,10,z]
            child = doc['nodes'][node['children'][0]]
            assert child['translation']==[0,-10,-z] and len(child['children'])==10
        else:
            assert len(node['children'])==11
        assert acc['count']==577
        tracks.append(np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1))
    for (x,z),q,d in zip(SITES,tracks[::2],tracks[1::2]):
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,1:3].any()
        phase = np.unwrap(2*np.arctan2(q[:,0],q[:,3]).astype(float))
        assert np.allclose(phase,np.linspace(0,2*np.pi*(2+abs(x)//16),577),atol=1e-6)
        assert not d[:,::2].any() and np.ptp(d[:,1])==2
        assert max(abs(np.cos(phase)-1-d[:,1]))+.18<.182
        assert max(abs(np.sin(phase)))+.18<1.21
        # Maximum linear interpolation error between keys is bounded by step²/8.
        assert max(np.diff(phase))**2/8<.002
