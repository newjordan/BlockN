from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.nara_fude import members, moving, joint, SITES
from core.architecture.timber_monuments import builder
from scripts import nara_fude_plates as plates


def fit(parts,r):
    for i,(m,h) in enumerate(zip(parts,[1.30,1.46,1.38,1.225,1.535],strict=True)):
        np.testing.assert_allclose(m.bounds.mean(0),[0,h,0],atol=1e-8)
        radii = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
        if i<2:
            assert radii.min()==pytest.approx(r+.001)
            assert radii.min()*np.cos(np.pi/48)>r
        else:
            assert radii.max()==pytest.approx(r if i==2 else .095)
    assert parts[0].bounds[0,1]==pytest.approx(parts[3].bounds[1,1])
    assert parts[1].bounds[1,1]==pytest.approx(parts[4].bounds[0,1])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for _,m in joint()]
    fit(parts,.055)
    parts[part].apply_translation(.025*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.055)


@pytest.mark.parametrize('r',[.04,.055,.07])
def test_stock(r):
    parts = [m for _,m in joint(r)]
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    def area(n,r):
        return n*r*r*np.sin(2*np.pi/n)/2
    assert sum(m.volume for m in parts)==pytest.approx(
        .24*(.28**2-area(48,r+.001))+.28*area(16,r)+.06*area(16,.095))


def test_court():
    assert builder('nara_fude') is members
    c = Counter(r for r,m in members())
    assert (c['seal'],c['ink'],c['guide'],c['dowel'],c['ridge'])==(288,24,24,72,3)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'test.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==96
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    nodes = doc['nodes']
    moved = set()
    for i,(x,z) in enumerate(SITES):
        frames = []
        ids = []
        tips = []
        for k,parent in enumerate([None,0,1,0]):
            ch = anim['channels'][4*i+k]
            n = ch['target']['node']
            ids.append(n)
            assert n in (doc['scenes'][0]['nodes'] if k==0 else nodes[ids[parent]]['children'])
            track = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(track['input'])[:,0],np.linspace(0,8,193))
            q = data(track['output'])
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            assert not q[:,[0,2]].any()
            rot = np.exp(2j*np.arctan2(q[:,1],q[:,3]))
            u,_,v = nodes[n]['translation']
            p = u-1j*v
            if k:
                origin,turn = frames[parent]
                p = origin+turn*p
                rot *= turn
            frames.append((p,rot))
            for child in nodes[n]['children']:
                m = nodes[child]
                if 'mesh' not in m:
                    continue
                moved.add(child)
                if m['name'].split('.')[1] in ('guide','ink'):
                    pos = doc['meshes'][m['mesh']]['primitives'][0]['attributes']['POSITION']
                    bounds = doc['accessors'][pos]
                    center = np.mean([bounds['min'],bounds['max']],axis=0)
                    a,h,b = (np.reshape(m['matrix'],(4,4)).T @ [*center,1])[:3]
                    assert h==pytest.approx(.96)
                    tips.append(p+rot*(a-1j*b)-complex(x,-z))
        guide,ink = tips
        np.testing.assert_allclose(ink,2*guide,atol=1e-6)
        np.testing.assert_allclose(frames[2][0]+1.25*frames[2][1],frames[3][0]+1.25*frames[3][1],atol=1e-6)
        assert np.ptp(ink.real)>.8 and np.ptp(ink.imag)>1
        assert 2.52<min(ink.real)<max(ink.real)<4.62 and max(abs(ink.imag))<1.26
    assert len(moved)==744 and moved.isdisjoint(doc['scenes'][0]['nodes'])
