from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.takamatsu_tsuki import gallery, screen, sill, members
from core.architecture.timber_monuments import builder
from scripts import takamatsu_tsuki_plates as plates


def fit(parts):
    def seats(m,points):
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    for s,m in zip((-1,1),parts[:2]):
        seats(m,[[0,.27,.36*s],[.36,.33,.14*s],[.98,.48,.62*s]])
        for x in (-.79,.79):
            seats(m,[[x,.42,.5*s],[x-.12,.31,.5*s],[x,.18,.5*s]])
    for i,x in enumerate((-.79,.79)):
        for j in range(2):
            m = parts[2+i*2+j]
            seats(m,[[x,.18+.24*j,0],[x,.345,.5],[x-.12,.24+.12*j,0]])
    seats(parts[-1],[[.36,.3,0],[0,.3,-.36],[.25,.6,0]])


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in sill()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock_and_sweep():
    stock = [m for _,m in sill()]
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock[:-1])==pytest.approx((2.6*1.24-.72**2)*.6+2*.24**2*.44)
    assert .205*np.cos(np.pi/48)>.2 and .166*np.cos(np.pi/48)>.16
    for role,m in screen():
        assert np.linalg.norm(m.vertices[:,::2],axis=1).max()<2.45
        if role not in ('tip','pivot'):
            assert .6-1e-9<=m.bounds[0,1]<m.bounds[1,1]<6.12
    # Closest mast face: 7 - 3.6 - .3. Neighbouring axes are 7.2 apart.
    assert 2.45<min(3.1,7.2/2)


def test_court():
    assert builder('takamatsu_tsuki') is members
    c = Counter(r for r,m in members())
    assert c['pivot']==c['paper']==c['socket']==28
    assert c['wedge']==112 and c['jaw']==56 and c['mast']==98
    assert c['shinbashira']==2 and c['sangi']==48 and c['lattice']==1064


def test_moons(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',gallery)
    path = tmp_path/'gallery.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    assert len(anim['channels'])==4
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        assert parent['translation']==pytest.approx([3.6*(-1)**(i+1),.3,8*(i//2)-4])
        roles = Counter(doc['nodes'][j]['name'].split('.')[1] for j in parent['children'])
        assert roles['pivot']==1 and not roles['jaw'] and roles['lattice']==38
        s = anim['samplers'][ch['sampler']]
        q = read(s['output']).reshape(129,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
        angle = 2*np.unwrap(np.arctan2(q[:,1],q[:,3]))
        assert angle==pytest.approx((-1)**i*np.linspace(0,2*np.pi,129),abs=1e-6)
