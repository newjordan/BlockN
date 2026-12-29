import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.kiso_hasami import members, motion, link
from core.architecture.timber_monuments import builder
from scripts import kiso_hasami_plates as plates


def joint():
    return [m for s in (-1,1) for r,m in link(0,s) if r in ('fore','aft','pivot','cap')]


def fit(parts):
    fore,aft,pin,base,cap,upper,back = parts
    for m in (fore,aft,upper,back):
        for x in (-.19,.19):
            for y in (-.21,.21):
                assert np.linalg.norm(m.vertices-[x,y,0],axis=1).min()<1e-8
    for m,r,a,b in [(pin,.18,-.21,.63),(base,.31,-.33,-.21),(cap,.31,.63,.75)]:
        assert np.allclose(m.bounds,[[-r,a,-r],[r,b,r]])


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = joint()
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = joint()
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert .18 < .19*np.cos(np.pi/48)
    area = 24*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(
        .84*(1.08*.74-area*.19**2)+16*np.sin(np.pi/16)*(.84*.18**2+.24*.31**2))
    assert builder('kiso_hasami') is members
    c = Counter(r for r,m in members())
    assert c['fore']==c['aft']==c['rivet']-2==18
    assert c['pivot']==9 and c['tooth']==108 and c['pile']==58 and c['log']==28


def test_animation(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'scissors.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==36
    def data(index):
        ch = anim['channels'][index]
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        assert ch['target']['path']==('translation' if index%2 else 'rotation')
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
    right = {}
    for i in range(18):
        q,p = data(2*i),data(2*i+1)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,::2].any()
        s = 2*(i%2)-1
        theta = s*np.deg2rad(26)+2*np.arctan2(q[:,1],q[:,3]).astype(float)
        assert np.allclose(theta,s*np.deg2rad(45-19*np.cos(np.linspace(0,2*np.pi,577))))
        assert np.allclose(p[:,1:],[0,-9])
        half = 4*np.column_stack([np.cos(theta),-np.sin(theta)])
        if i>=2:
            assert np.allclose(p[:,::2]-half,right[-s],atol=3e-6,rtol=0)
        if i in (8,9):
            assert not p[:,0].any()
        right[s,i//2] = p[:,::2]+half
        if i%2:
            right.update({d:right[d,i//2] for d in (-1,1)})
