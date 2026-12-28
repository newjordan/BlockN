import numpy as np
from core.architecture.sakudo import sheave, terminal
from core.architecture.timber_monuments import builder


def test_axle_capture():
    stock = list(sheave())
    keys = [m for r,m in stock if r=='key']
    for r,m in stock:
        if r in ('standard','tenon'):
            assert m.is_volume and m.euler_number==0
    def locked():
        for post,end in zip([m for r,m in stock if r=='standard'],
                            [m for r,m in stock if r=='tenon']):
            hole = end.vertices[np.isclose(abs(end.vertices[:,1]),.08)]
            socket = post.vertices[np.isclose(abs(post.vertices[:,0]),.2)]
            if not np.allclose(end.bounds[:,:2],[socket.min(0)[:2],socket.max(0)[:2]]):
                return False
            if not any(np.allclose(k.bounds[:,1:],[hole.min(0)[1:],hole.max(0)[1:]]) and
                       np.all(abs(k.bounds[:,0])>.4) and
                       np.isclose(abs(k.centroid[2])-.08,abs(post.centroid[2])+.3) for k in keys):
                return False
        return True
    assert locked()
    keys[0].apply_translation([.35,0,0])
    assert not locked()
    keys.pop(0)
    assert not locked()


def test_suspension():
    stock = [(r,m) for r,m in builder('sakudo')() if r in ('line','grip','hanger','journal')]
    lines = [m for r,m in stock if r=='line' and m.extents[0]>45]
    grips = [m for r,m in stock if r=='grip']
    hangers = [m for r,m in stock if r=='hanger']
    assert len(lines)==2 and len(grips)==len(hangers)==4
    assert sum(r=='journal' for r,m in stock)==4
    def seated():
        return all(any(np.allclose(g.centroid[1:],l.centroid[1:]) and
                       np.isclose(np.linalg.norm(g.vertices[:,1:]-l.centroid[1:],axis=1).min(),l.extents[1]/2)
                       for l in lines) and np.allclose(g.centroid-[0,.2,0],h.centroid+[0,h.extents[1]/2,0])
                   for g,h in zip(grips,hangers))
    assert seated()
    grips[2].apply_translation([0,0,.1])
    assert not seated()


def test_terminal_bedding():
    parts = [(r,m.bounds) for r,m in terminal() if r in ('standard','deck','cantilever')]
    decks = [b for r,b in parts if r=='deck']
    posts = [b for r,b in parts if r=='standard']
    beams = [b for r,b in parts if r=='cantilever']
    assert (len(posts),len(decks),len(beams))==(4,24,8)
    def supported():
        return all(np.isclose(p[0,1],decks[0][1,1]) and any(
            np.isclose(b[1,1],decks[0][0,1]) and b[0,2]<p[1,2] and b[1,2]>p[0,2]
            for b in beams) for p in posts)
    assert supported()
    beams[1] = beams[1]-[0,.1,0]
    assert not supported()
