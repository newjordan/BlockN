"""Patan procession study. Speculative chariot carpentry, metres Y up."""
from math import pi, tan, cos, sin
import trimesh
from .bhaktapur import wing
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


T = tan(pi/12)


def sector():
    """One radial spoke, mortised felloe and axial tusk under a bridged tread."""
    yield 'spoke',cut_stock([-.16,-.1,-.05,.05,.1,.16],[.68,1.82,2.16,2.24,2.30],
                            [-.19,-.12,.12,.19],lambda i,j,k: j==0 or
                            (1<=i<=3 and k==1 and (i,j)!=(2,2)))
    m = cut_stock([-1,-.1,.1,1],[1.82,2.16],[-.28,-.12,.12,.28],
                  lambda i,j,k: (i,k)!=(1,1))
    x,y,_ = m.vertices.T
    x[abs(x)==1] *= T*y[abs(x)==1]
    yield 'felloe',m
    yield 'tusk',block(-.05,.05,2.16,2.24,-.36,.36)
    for s in (-1,1):
        m = block(-1,-.1,2.16,2.30,-.28,.28)
        x,y,_ = m.vertices.T
        x[x==-1] *= T*y[x==-1]
        if s==1:
            m.apply_scale([-1,1,1])
        yield 'packer',m
    # Fold a two-cell shoe across the mitre; ends land at facet centres.
    m = cut_stock([0,1,2],[2.30,2.46],[-.3,.3],lambda *_: True)
    x,y,_ = m.vertices.T
    end = x==2
    x[x==1] = T*y[x==1]
    x[end],y[end] = y[end]*.5,y[end]*cos(pi/6)
    yield 'shoe',m


def wheel():
    yield 'hub',trimesh.creation.annulus(.22,.68/cos(pi/12),height=.85,sections=12).apply_transform(
        trimesh.transformations.rotation_matrix(pi/12,[0,0,1]))
    for i in range(12):
        turn = trimesh.transformations.rotation_matrix(i*pi/6,[0,0,1])
        for role,m in sector():
            yield role,m.apply_transform(turn)


def weave():
    """Counterwound bamboo courses, alternating outboard at every crossing."""
    def point(i,j,hand):
        a = (2*i+hand*j)*pi/40
        r = 3.55-.019*j+hand*(-1)**j*.062
        return r*cos(a),10+.15*j,r*sin(a)
    for hand in (-1,1):
        for i in range(40):
            a = point(i,0,hand)
            for j in range(1,161):
                b = point(i,j,hand)
                w = .045-.00021*j
                m = block(-w,w,-w,w,0,1)
                v = m.vertices
                d = [q-p for p,q in zip(a,b)]
                v[:,2] *= sum(t*t for t in d)**.5
                m.apply_transform(trimesh.geometry.align_vectors([0,0,1],d))
                yield 'reed' if hand==1 else 'cane',m.apply_translation(a)
                a = b
    for j in range(0,161,8):
        r = 3.55-.019*j-.10
        hoop = trimesh.creation.annulus(r-.09,r,height=.15,sections=40)
        hoop.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'binding',hoop.apply_translation([0,10+.15*j,0])


def chariot():
    for x in (-3,3):
        yield 'axle',trimesh.creation.cylinder(.21,height=10,sections=32).apply_translation([x,2.46,0])
        for z in (-4.25,4.25):
            for role,m in wheel():
                yield role,m.apply_translation([x,2.46,z])
        yield 'bolster',block(x-.36,x+.36,2.67,3.25,-3.7,3.7)
    for s in (-1,1):
        yield 'draw',block(-6,16,3.25,3.78,s*3-.28,s*3+.28)
        for x in (-3,0,3):
            yield 'post',block(x-.22,x+.22,4,9,s*3-.22,s*3+.22)
        yield 'lintel',block(-4,4,9,9.5,s*3-.25,s*3+.25)
    for i in range(6):
        r = 1.65-i*.16
        yield 'gilt' if i%2 else 'red',block(-r,r,4+i*.2,4.2+i*.2,-r,r)
    for i in range(-20,21):
        x = .13*i
        yield 'red',block(x-.04,x+.04,4,9,-3.08,-2.92)
        for j in range(5):
            y = 6.5+.82*sin(x*2)+j*.22
            yield 'gilt',block(x-.055,x+.055,y,y+.17,-2.92,-2.84)
    for j in range(40):
        x = -5+j*.25
        yield 'deck',block(x,x+.25,3.78,4,-3.7,3.7)
    for k in range(4):
        for j in range(50):
            x = j/25-1
            m = block(x,x+.04,9.5,9.66,3.5,5)
            v = m.vertices
            v[:,0] *= v[:,2]
            v[:,1] += (3.5-v[:,2])*.65
            yield from place([('gilt' if j%5==0 else 'red',m)],0,0,k)
        for j in range(17):
            x = j*.5-4
            yield from place([('fringe',block(x-.12,x+.12,7.9+.35*(j%2),8.54,4.85,5))],0,0,k)
    yield 'cap',block(-3.5,3.5,9.5,10,-3.5,3.5)
    yield from weave()
    yield 'mast',block(-.15,.15,10,37,-.15,.15)
    for i in range(8):
        r = .68-i*.07
        yield 'gilt',block(-r,r,34+i*.25,34.25+i*.25,-r,r)
    yield 'red',block(.15,3,36.1,37,-.04,.04)


def members():
    yield 'court',block(-33,33,-.6,0,-33,33)
    for k in range(3):
        for role,m in place(wing(),0,0,k):
            yield role,m.apply_translation([0,.25,0])
    yield from chariot()
