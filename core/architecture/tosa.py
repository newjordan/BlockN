"""Tosa-inspired river exchange. Twelve sorting pens below a swept tally hall. Y up."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .bonsho import rod
from .kigumi import block
from .woolhall import cut_stock

STEP = pi/18


def turn(m,a):
    c,s = cos(a),sin(a)
    m.vertices[:,[0,2]] = m.vertices[:,[0,2]] @ [[c,-s],[s,c]]
    return m


def swivel(angle):
    """Replaceable square-headed journal; transverse key traps the thrust cap."""
    yield 'pile',rod([0,-4,0],[0,-.4,0],.51)
    yield 'journal',rod([0,-.4,0],[0,.44,0],.26)
    eye = trimesh.creation.annulus(.27,.5,height=.8,sections=32)
    eye.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    x,_,z = eye.vertices.T
    outer = np.hypot(x,z)>.4
    eye.vertices[outer] *= np.column_stack([.5/np.maximum(abs(x[outer]),abs(z[outer])),
                                            np.ones(sum(outer)),.5/np.maximum(abs(x[outer]),abs(z[outer]))])
    yield 'eye',turn(eye,angle)
    yield 'boom',turn(block(.5,5.71,-.32,.32,-.23,.23),angle)
    for i in range(8):
        x = .92+i*.65
        yield 'tooth',turn(block(x-.09,x+.09,-1,.82,.23,.39),angle)
    yield 'spar',turn(block(.83,5.71,.59,.79,.03,.23),angle)
    yield 'tenon',cut_stock([-.16,.16],[.44,.72,.86,1.12],[-.16,-.07,.07,.16],
                            lambda i,j,k: j!=1 or k!=1)
    yield 'cap',cut_stock([-.48,-.16,.16,.48],[.44,.72],[-.48,-.16,.16,.48],
                          lambda i,j,k: i!=1 or k!=1)
    yield 'key',block(-.69,.69,.72,.86,-.07,.07)


def arc(a,b,y,h,r,t):
    m = block(a,b,y,y+h,r,r+t)
    x,_,z = m.vertices.T.copy()
    m.vertices[:,0] = z*np.sin(x)
    m.vertices[:,2] = z*np.cos(x)
    return m


def pitch(r):
    d = np.abs(r-62)
    return 17-.91*d+.036*d**2


def bent(pier):
    for r in range(38 if pier else 54,79,4):
        yield 'pile',rod([0,-4,r],[0,2,r],.36)
        if r<53 or r>71:
            yield 'bollard',rod([0,2,r],[0,4,r],.23)
    if pier:
        yield "jetty",block(-.73,.73,2,2.3,37,53)
    yield 'jetty',block(-.73,.73,2,2.3,71,79)
    for r in (54,62,70):
        y = float(pitch(r))
        yield 'pillar',block(-.32,.32,2.3,y-1,r-.32,r+.32)
        for j in range(3):
            w = .48+.25*j
            yield 'bracket',block(-w,w,y-1+.2*j,y-.8+.2*j,r-.37,r+.37)
        for h in (3,7,y-1.3):
            yield 'gold',block(-.34,.34,h,h+.13,r-.34,r+.34)
    yield 'tie',block(-.24,.24,8,8.53,52,72)
    for s in (-1,1):
        yield 'strut',rod([0,8.53,62+s*6],[0,15.0,62+s*2],.21)


def slice_hall(a,b):
    for j in range(36):
        yield 'board',arc(a,b,2,.3,53+.5*j,.5)
    for r in (54,62,70):
        yield 'plate',arc(a,b,pitch(r)-.4,.4,r-.36,.72)
    for r in (60,64):
        yield 'purlin',arc(a,b,15,.324,r-.27,.54)
    for r in (54,70):
        for h in (3.4,7.7):
            yield 'nuki',arc(a,b,h,.23,r-.12,.24)
        yield 'screen',arc(a,b,7.93,2.4,r-.06,.12)
        for k in range(5):
            u = a+(b-a)*k/5
            yield 'renji',arc(u,u+.0014,7.93,2.4,r-.105,.21)
    for r in range(50,74):
        for j in range(7):
            u = a+(b-a)*j/7
            tile = arc(u,u+(b-a)/7,.36,.16+(j%2)*.06,r,1)
            tile.vertices[:,1] += pitch(np.linalg.norm(tile.vertices[:,[0,2]],axis=1))
            yield 'kawara',tile
        beam = block(-.11,.11,0,.36,r,r+1)
        beam.vertices[:,1] += pitch(beam.vertices[:,2])
        yield 'rafter',turn(beam,a)
    yield 'ridge',arc(a,b,17.42,.76,61.68,.64)


def members():
    yield 'river',block(-80,80,-4,-.16,5,84)
    for i in range(-12,13):
        a = STEP*i/2
        for role,m in bent(i%2==0):
            yield role,turn(m,a)
        if i==12:
            yield "pile",turn(rod([0,-4,36],[0,1,36],.51),a)
            break
        for j in range(4):
            yield from slice_hall(a+j*STEP/8,a+(j+1)*STEP/8)
        if i%2==0:
            for role,m in swivel(STEP/2+(i//2%3)*.45):
                yield role,turn(m.apply_translation([0,0,36]),a)
            for k in range(-3,4):
                x = k*.63
                yield 'cedar',turn(rod([x,0,40+abs(k)],[x,0,51],.29),a+STEP/2)
