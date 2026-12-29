import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kanazawa_suzu import crown, pendulum, pivot, SITES, COUNT, members
from core.architecture.timber_monuments import builder
from scripts import kanazawa_suzu_plates as plates


def fit(parts,p):
    for key,z in zip(parts[3:],(-.15,.15)):
        for m,xs in zip([*parts[:3],key],[(-.28,.28),(-1,-.28),(.28,1),(-1.22,1.22)]):
            for v in product(xs,(18-p,18+p),(z-p,z+p)):
                assert np.linalg.norm(m.vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for _,m in crown()]
    fit(parts,.08)
    parts[part].apply_translation(.025*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('p',[.055,.08,.11])
def test_stock(p):
    parts = [m for _,m in crown(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.8**2*17.4+4+2*.44*(2*p)**2)


def test_radial_envelope():
    assert builder('kanazawa_suzu') is members
    # Conservative radial bounds over the full .39 to .53 rad swing.
    for role,m in pendulum():
        x,y,z = m.vertices.T
        rmin = 1.52-abs(x)-y*np.sin(.39)
        rmax = 1.52+abs(x)-y*np.sin(.53)
        assert np.all(abs(z)<rmin*np.tan(np.pi/COUNT))
        assert np.hypot(rmax,z).max()<9.15
        if role not in ('cord','knot'):
            assert min(rmin)>5.5


def test_animation(tmp_path,monkeypatch):
    def fixture():
        for _ in range(len(SITES)*COUNT):
            yield from pendulum()
    monkeypatch.setattr(plates,'members',fixture)
    path = tmp_path/'test.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==288
    def values(index):
        acc = doc['accessors'][index]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1)
    t = np.linspace(0,12,289)
    seen = set()
    for j,ch in enumerate(anim['channels']):
        b,i = divmod(j,COUNT)
        node = doc['nodes'][ch['target']['node']]
        assert ch['target']['path']=='rotation'
        assert np.allclose(node['translation'],pivot(*SITES[b],i))
        assert len(node['children'])==19
        seen.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        assert np.allclose(values(sampler['input'])[:,0],t)
        a = 2*np.pi*i/COUNT
        half = .035*np.sin(t*np.pi/6)*np.cos(t*np.pi/6-a-b*np.pi/3)
        q = np.column_stack([-np.sin(a)*np.sin(half),0*t,np.cos(a)*np.sin(half),np.cos(half)])
        assert np.allclose(values(sampler['output']),q)
    assert len(seen)==5472
