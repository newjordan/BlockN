import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.matsue_horan import FLEET, members, saddle, rocker, block
from core.architecture.timber_monuments import builder
from scripts import matsue_horan_plates as plates


def fit(parts):
    fork,cap,left,right,bush = parts
    def corners(m,xs,ys,zs):
        for x in xs:
            for y in ys:
                for z in zs:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for s,pin in [(-1,left),(1,right)]:
        for m in (fork,cap):
            corners(m,(s*.8,s*1.1),(.62,1.08),(-.14,.14))
        for m,w in [(fork,.14),(cap,.3),(pin,.46)]:
            corners(m,(s*.9,s),(.8,.91),(-w,w))
    for m in (fork,bush):
        corners(m,(-.62,.62),(-.62,.62),(-.3,.3))


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in saddle()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock_and_sweep():
    parts = [m for _,m in saddle()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    hole = 24*.364**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx((2.44*3.08-hole)*.6+2*.1*.11*.32)
    shaft = next(rocker())[1]
    assert np.linalg.norm(shaft.vertices[:,:2],axis=1).max()<.364*np.cos(np.pi/48)
    # Lowest bearer edge at either extreme remains above the deck.
    a = np.radians(10)
    assert 4+.36*np.cos(a)-8*np.sin(a)>2.14


def test_fleet():
    assert builder('matsue_horan') is members
    c = Counter(r for r,m in members())
    assert c['shaft']==10 and c['bush']==20 and c['drift']==40
    assert c['kusabi']==520 and c['kawara']==12380 and c['oar']==190


def test_nested_motion(tmp_path,monkeypatch):
    def sample():
        for x,z in FLEET:
            yield 'keel',block(x-1,x+1,0,1,z-1,z+1)
            for s in (-1,1):
                for role,m in [*saddle(),*rocker()]:
                    yield role,m.apply_translation([x,4,z+s*11])
    monkeypatch.setattr(plates,'members',sample)
    path = tmp_path/'fleet.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    nodes = doc['nodes']
    def samples(ch):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(257,-1)
    tracks = {ch['target']['node']:samples(ch) for ch in anim['channels']}
    roots = doc['scenes'][0]['nodes']
    assert len(roots)==5 and len(tracks)==15
    for b,(x,z) in zip(roots,FLEET):
        assert np.allclose(tracks[b][::64,2],[0,24,0,-24,0])
        children = nodes[b]['children']
        a,c = [j for j in children if j in tracks]
        assert np.allclose(tracks[a][:,2],-tracks[c][:,2])
        for j,s in [(a,-1),(c,1)]:
            assert np.allclose(nodes[j]['translation'],[x,4,z+s*11])
            q = tracks[j]
            assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,:2].any()
            assert q[:,2].max()==pytest.approx(np.sin(np.radians(5)))
            roles = Counter(nodes[k]['name'].split('.')[1] for k in nodes[j]['children'])
            assert roles['shaft']==1 and roles['stop']==2 and not roles['fork']
