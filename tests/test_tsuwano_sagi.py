import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.tsuwano_sagi import yoke, members, flock, wing, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import tsuwano_sagi_plates as plates


def fit(parts):
    rear,front,shaft,*pegs = parts
    for s,cheek,peg in zip((-1,1),(rear,front),pegs):
        for m in (shaft,cheek):
            for p in product((-.16,.16),(-.16,.16),(.34*s,.76*s)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for m,w in ((shaft,.16),(cheek,.52),(peg,.72)):
            for p in product((-w,w),(-.06,.06),(.48*s,.62*s)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for r,m in yoke()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in yoke()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.04*2.03*.84+.32**2*1.08+.4*.12*.14*2)


def test_precinct():
    assert builder('tsuwano_sagi') is members
    c = Counter(r for r,m in members())
    assert c['cheek']==c['peg']==36 and c['shaft']==18
    assert c['eye']==c['spar']==18 and c['mat']==672
    assert c['mist']==576 and c['kawara']==6*44*60+84*108+60*76


def test_fold(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',flock)
    path = tmp_path/'sagi.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==18
    for k,ch in enumerate(anim['channels']):
        i,j = divmod(k,2)
        pivot = PIVOTS[k]
        node = doc['nodes'][ch['target']['node']]
        offset = doc['nodes'][node['children'][0]]
        assert np.allclose(node['translation'],pivot) and np.allclose(offset['translation'],-np.array(pivot))
        assert len(offset['children'])==98
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,:2].any()
        angle = np.rad2deg(2*np.arctan2(q[:,2],q[:,3]))
        assert angle[96+i*12]==pytest.approx(64*(2*j-1),abs=1e-5)
        assert np.allclose(angle[[0,-1]],0)
        assert np.max(abs(angle))<64.001
    # Inscribed eye radius clears spindle corners; cheeks clear the whole swept thickness.
    assert .234*np.cos(np.pi/48)>.16*np.sqrt(2)
    assert all(abs(m.vertices[:,2]).max()<.34 for r,m in wing())
