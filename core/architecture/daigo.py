"""Daigo-inspired scripture court. Experimental chain suspension, not a reconstruction."""
from math import pi
import trimesh
from . import gojunoto
from .kigumi import block, sori, wedged_bent, mitesaki
from .timberwright import through_bent


def collar():
    # Square centre of the journal; opposed drives take up the head clearance.
    _, post, _ = through_bent(1.8,0,1.38,39.1,38.24,post_width=1.2,
                              depth=1.2,rise=.44,tongue=.32)
    yield 'shinbashira', post.apply_translation([-1.2,0,0])
    yield 'journal', block(-.75,.75,38.24,38.56,-.16,.16)
    for upper in (False,True):
        key = block(-.7,.7,38.56,38.68,-.16,.16)
        face = key.vertices[:,1] == (38.56 if upper else 38.68)
        key.vertices[face,1] = 38.62+.05*key.vertices[face,0]
        yield 'drive', key
    for s in (-1,1):
        for y in (38.4,41.16):
            ends = [[s*x,y,0] for x in (.75,1.5)]
            yield 'axle', trimesh.creation.cylinder(.16,segment=ends,sections=32)
        # Alternating YZ / XY eyes. Inner radius .22; pitch twice that.
        for j in range(7):
            eye = trimesh.creation.torus(.26,.04,major_sections=32,minor_sections=12)
            if j%2==0:
                eye.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
            yield 'chain', eye.apply_translation([s*1.12,38.46+.44*j,0])
    yield 'boss', block(-.75,.75,41,41.32,-.25,.25)
    yield 'finialseat', block(-.5,.5,41.32,44,-.5,.5)
    for s in (-1,1):
        l,r = sorted((1.5*s,2.45*s))
        yield 'bearing', block(l,r,41,41.32,-.25,.25)


def transept():
    # Nine bays along the reading aisle; open ends face the pagoda and garden.
    yield 'ishi', block(-15,15,0,1,-6,6)
    for j in range(-60,60):
        yield 'board', block(j/4,(j+1)/4,1,1.2,-6,6)
    turn = trimesh.transformations.rotation_matrix(pi/2,[0,1,0])
    for j in range(10):
        x = 3*j-13.5
        for role,m in wedged_bent(4.5,x,1.2,6.2):
            yield role,m.apply_transform(turn)
        for s in (-1,1):
            yield from mitesaki(x,6.2,s*4.5,s)
        yield 'tie', block(x-.14,x+.14,8.32,8.64,-5,5)
        if abs(x)<9:
            yield "king", block(x-.14,x+.14,8.64,11.9,-.14,.14)
    for s in (-1,1):
        z = 4.5*s
        yield 'keta', block(-14,14,8,8.32,z-.2,z+.2)
        for j in range(9):
            if j==4:
                continue
            x = 3*j-12
            yield 'plaster', block(x-1.3,x+1.3,1.2,5.55,z-.08,z+.08)
            for dx in (-1.22,1.22):
                yield 'case', block(x+dx-.06,x+dx+.06,1.2,4.8,z-.55*s-.45,
                                    z-.55*s+.45)
            for k in range(6):
                h = 1.25+k*.59
                yield 'shelf', block(x-1.16,x+1.16,h,h+.08,z-.55*s-.45,z-.55*s+.45)
                for i in range(12):
                    scroll = trimesh.creation.cylinder(.086,height=.84,sections=12)
                    yield 'sutra', scroll.apply_translation([x+(i-5.5)*.19,h+.166,z-.55*s])
    yield from sori(16,7.5,7,3.65,8.25,23)
    yield 'ridge', block(-9,9,11.9,12.35,-.52,.52)


def members():
    for role,m in gojunoto.members():
        if role in ("door","strap","rail","railpost") and m.bounds[1,1]<5 and abs(m.centroid[0])>6 and abs(m.centroid[2])<2.4:
            continue
        if role not in ('shinbashira','pin'):
            yield role,m
    yield from collar()
    for role,m in transept():
        yield role,m.copy().apply_translation([-27,0,0])
        yield role,m.apply_translation([27,0,0])
    for s in (-1,1):
        for j in range(8):
            x = s*(8.32+j*.46+.23)
            yield 'bridge', block(x-.23,x+.23,.8,1+.025*(j+1),-2,2)
        for z in (-1.6,1.6):
            l,r = sorted((8.35*s,12*s))
            yield 'stringer', block(l,r,.42,.8,z-.14,z+.14)
