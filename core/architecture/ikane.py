"""Ikane: mountain casting sanctuary. Four indexed lift rods, metres Y up."""
import trimesh
from . import bonsho, imoji
from .garan import place
from .kigumi import block, sori, tokyo
from .uto import bored


def yoke(lift):
    """Local to a suspension point. Twin packing stacks bear the oak tusk."""
    if lift not in range(7):
        raise ValueError('0–6 courses')
    h = lift*.2
    m = bored(-.9,.9,-.1,.1,24,25.6,0).apply_scale([10,10,1])
    m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]
    yield 'yoke',m
    rod = bored(-.1,.1,-1.09,.22,-.4,.4,0).apply_scale([4,4,1])
    yield 'pendant',rod.apply_translation([0,25.76+h,0])
    yield 'tusk',block(-.16,.16,25.6+h,25.92+h,-1.6,1.6)
    for a in (-.98,.4):
        for j in range(lift):
            y = 25.6+.2*j
            yield 'packer',block(-.34,.34,y,y+.2,a,a+.58)


def suspension(lift):
    h = lift*.2
    for z in (-2,2):
        halves = []
        for s in (-1,1):
            for role,m in yoke(lift):
                if role=='yoke':
                    # Weld paired half beams at the centre plane.
                    m.vertices[m.vertices[:,0]==9*s,0] = 2*s
                    m.vertices[m.vertices[:,0]==-9*s,0] = -11*s
                m.apply_translation([-2*s,0,z])
                if role=='yoke':
                    m.update_faces(~(m.triangles[:,:,0]==0).all(axis=1))
                    halves.append(m)
                else:
                    yield role,m
        beam = trimesh.util.concatenate(halves)
        beam.merge_vertices()
        yield 'yoke',beam
    yield 'capstone',block(-2.6,2.6,20.6+h,21.4+h,-2.6,2.6)
    for role,m in bonsho.casting():
        if role not in ('neck','saddle'):
            yield role,m.apply_scale(3).apply_translation([0,h-5.2,0])


def way():
    # Sixteen braced frames, continuous 1:4 climb to the casting floor.
    for x in (-2,2):
        for j in range(16):
            z = -80+j*4
            pile = block(x-.32,x+.32,-20,j-17,z-.32,z+.32)
            top = pile.vertices[:,1]>-20
            pile.vertices[top,1] += (pile.vertices[top,2]-z)/4
            yield 'pile',pile
            if j<15:
                web = block(x-.2,x+.2,j-20,j-17,z+.32,z+.68)
                web.vertices[:,2] += web.vertices[:,1]-j+20
                yield 'brace',web
        rail = block(x-.3,x+.3,-1,-.4,-80,-16)
        rail.vertices[:,1] += (rail.vertices[:,2]+16)/4
        yield 'skid',rail
    for j in range(256):
        z = -80+j/4
        m = block(-3,3,-.4,0,z,z+.25)
        m.vertices[:,1] += (m.vertices[:,2]+16)/4
        yield 'lag',m
    for j in range(64):
        z = -79.5+j
        yield 'roller',bonsho.rod([-2.7,(z+16)/4+.20616,z],[2.7,(z+16)/4+.20616,z],.2)


def members(lift=3):
    yield from suspension(lift)
    yield 'terrace',block(-47,47,-20,0,-16,20)
    yield 'apronstone',block(-48,48,-21,-20,-84,21)
    for s in (-1,1):
        yield from place(imoji.tower(),35*s,0)
        yield from place(way(),18*s,0)
        for z in (-2,2):
            x = 12*s
            yield 'pier',block(x-.85,x+.85,0,24,z-.9,z+.9)
            yield 'crown',block(x-.7,x+.7,25.6,29,z-.7,z+.7)
        for x in range(-16,17,4):
            yield 'pillar',block(x-.52,x+.52,0,27.76,s*12-.52,s*12+.52)
            yield from tokyo(x,27.76,12*s,s)
        yield 'plate',block(-17,17,28.4,29,s*12-.6,s*12+.6)
    for x in range(-16,17,4):
        yield 'tie',block(x-.45,x+.45,29,29.8,-13,13)
        yield 'king',block(x/4-.22,x/4+.22,30.4,39,-.24,.24)
    yield 'bed',block(-5,5,29.8,30.4,-.5,.5)
    yield from sori(22,17,16.8,9.2,29.8,22)
    yield 'ridge',block(-5.5,5.5,39,39.7,-.5,.5)
