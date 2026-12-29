import json
import struct
import numpy as np
import pytest
from core.architecture import matsue_kai as kai
from core.architecture.timber_monuments import builder
from scripts import matsue_kai_plates as plates


def fit(parts,p):
    shoe,thole,left,right,post,button = parts
    for s,pin in [(-1,left),(1,right)]:
        for m,w in [(shoe,.28),(thole,.14),(pin,.36)]:
            for x in (-w,w):
                for y in (2.31-p,2.31+p):
                    for z in (s*.24-p,s*.24+p):
                        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for m,h in [(post,2.655),(button,2.78)]:
        assert np.allclose(m.bounds.mean(0),[0,h,0])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(6))
def test_displaced(axis,part):
    parts = [m for _,m in kai.shoe()]
    fit(parts,.04)
    parts[part].apply_translation(.035*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.04)


@pytest.mark.parametrize('p',[.025,.04,.06])
def test_stock(p):
    parts = [m for _,m in kai.shoe(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(.56*.41*.92+2*.16*(2*p)**2)


def test_swept_bores():
    assert builder('matsue_kai') is kai.members
    post = dict(kai.shoe())['kingpin']
    swivel = dict(kai.swivel())
    for shaft,bore,axes in [(post,swivel['race'],[0,2]),
                            (swivel['axle'],swivel['ear'],[0,1]),
                            (swivel['axle'],dict(kai.paddle(1))['eye'],[0,1])]:
        def radius(m):
            return np.linalg.norm((m.vertices-m.bounds.mean(0))[:,axes],axis=1)
        assert radius(shaft).max()<radius(bore).min()*np.cos(np.pi/48)
    assert np.diff(kai.STATIONS).min()*np.cos(np.radians(23))>.42


def test_glb(tmp_path,monkeypatch):
    def sample():
        for x,z in kai.festival.FLEET:
            yield from kai.festival.place(((r,m) for r,m in kai.boat() if r in
                'keel fork shaft shoe race axle eye blade'.split()),x,z)
    monkeypatch.setattr(plates,'members',sample)
    path = tmp_path/'sample.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    nodes = doc['nodes']
    anim, = doc['animations']
    def samples(ch):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(481,-1)
    tracks = {ch['target']['node']:samples(ch) for ch in anim['channels']}
    assert len(tracks)==275
    for root,(x,z) in zip([j for j in doc['scenes'][0]['nodes'] if j in tracks],kai.festival.FLEET,strict=True):
        assert np.allclose(tracks[root][::120,2],[0,12,0,-12,0])
        banks = [j for j in nodes[root]['children'] if nodes[j]['name'].startswith('Sweep')]
        assert len(banks)==26
        for k,j in enumerate(banks):
            s = -1 if k<13 else 1
            assert np.allclose(nodes[j]['translation'],[x+s*4,3.1,z+kai.STATIONS[k%13]])
            dip, = [n for n in nodes[j]['children'] if n in tracks]
            assert any('.blade.' in nodes[n]['name'] for n in nodes[dip]['children'])
            for n,axis in [(j,1),(dip,2)]:
                q = tracks[n]
                assert np.allclose(np.linalg.norm(q,axis=1),1)
                assert np.allclose(q[:,axis],tracks[banks[0] if axis==1 else nodes[banks[0]]['children'][-1]][:,axis]*-s)
            depth = 3.1-5.48*np.sin(np.radians(32)-s*2*np.arcsin(tracks[dip][:,2]))
            assert depth.min()<-.5 and depth.max()>1
