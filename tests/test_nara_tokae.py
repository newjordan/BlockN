from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.nara_tokae import cross, wheel, members
from core.architecture.timber_monuments import builder
from scripts import nara_tokae_plates as plates


def fit(lower,upper,drive,pin):
    def on(mesh,p):
        assert trimesh.proximity.closest_point_naive(mesh,[p])[1][0]<1e-8
    for x in (-.18,.18):
        on(lower,[x,.15,0])
        on(upper,[0,.45,x])
        for z in (-.18,.18):
            for mesh,y in ((lower,0),(lower,.31),(upper,.31),(upper,.62)):
                on(mesh,[x,y,z])
                on(drive,[x,y,z])
        for z in (-.065,.065):
            for y in (.62,.76):
                on(drive,[x,y,z])
                on(pin,[x,y,z])
    for x in (-.46,.46):
        for z in (-.46,.46):
            for mesh in (lower,upper):
                on(mesh,[x,.31,z])
    assert pin.bounds[:,0]==pytest.approx([-.72,.72])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    pieces = [m for _,m in cross()]
    fit(*pieces)
    pieces[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*pieces)


def test_stock():
    stock = [m for _,m in cross()]
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock)==pytest.approx((20-.92)*.92*.62+.36**2*.33+1.08*.13*.14)


def test_palace():
    assert builder('nara_tokae') is members
    c = Counter(r for r,m in members())
    assert c['spire']==5 and c['drive']==23 and c['mast']==184
    assert c['paper']+c['amber']==920 and c['kawara']==13248
    # All hanging stock clears the innermost mast even on the seventh floor.
    for role,m in wheel():
        assert np.linalg.norm(m.vertices[:,::2],axis=1).max()<9-6*.36-.29
    assert .27*np.cos(np.pi/48)>.26


def test_counterrotation(tmp_path,monkeypatch):
    def pair():
        for y in (6,16):
            for role,m in wheel():
                yield role,m.apply_translation([32,y,0])
    monkeypatch.setattr(plates,'members',pair)
    path = tmp_path/'pair.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    assert len(anim['channels'])==2
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        assert parent['translation']==pytest.approx([32,6.31+10*i,0])
        roles = Counter(doc['nodes'][j]['name'].split('.')[1] for j in parent['children'])
        assert roles['journal']==1 and not roles['bearing'] and roles['rib']==200
        s = anim['samplers'][ch['sampler']]
        q = read(s['output']).reshape(129,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
        angle = 2*np.unwrap(np.arctan2(q[:,1],q[:,3]))
        assert angle==pytest.approx((-1)**i*np.linspace(0,2*np.pi,129),abs=1e-6)
