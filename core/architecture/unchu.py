"""Unchū — an imagined perimeter orchestra inside a monumental Amida hall."""
from math import sin, cos, pi
import trimesh
from . import daibutsuden, phoenix
from .garan import place
from .kigumi import block
from .timberwright import through_bent


def bracket():
    # Inner face at z=0; the vertical cotter bears on the far face at .6.
    _, post, _ = through_bent(1.6,0,.32,11,10,post_width=.6,depth=.56,rise=.48,tongue=.3)
    yield 'standard',post.apply_translation([-1,0,0]).apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[0,1,0]))
    _, arm, _ = through_bent(1.48,0,-1.86,1,.6,post_width=.48,depth=.3,rise=.18,tongue=.12)
    arm.vertices[:] = arm.vertices[:,[2,0,1]]+[0,9,0]
    yield 'cloudArm',arm
    yield 'cotter',block(-.06,.06,9.82,10.72,.6,.78)
    yield 'shoe',block(-.44,.44,0,.32,-.14,.74)
    yield 'yoke',block(-1.03,1.03,10.48,10.68,-1.5,-1.1)
    for s in (-1,1):
        yield 'sling',block(s*.93-.05,s*.93+.05,7,10.48,-1.36,-1.24)
    yield 'seat',block(-1.08,1.08,6.8,7,-1.74,-.86)


def carving(drum):
    def oval(x,y,z,a,b,c):
        return trimesh.creation.icosphere(subdivisions=1).apply_scale([a,b,c]).apply_translation([x,y,z])
    for i in range(-4,5):
        yield 'cloud',oval(.225*i,7.1+.1*cos(i*1.6),-1.56,.32,.24,.29)
    for j in range(21):
        t = j*pi/20
        yield 'halo',oval(.88*cos(t),8.44+.88*sin(t),-1.18,.09,.09,.09)
    for x in (-.88,.88):
        yield 'halo',block(x-.05,x+.05,7,8.44,-1.23,-1.13)
    yield 'silk',oval(0,7.5,-1.32,.67,.36,.38)
    yield 'silk',oval(0,7.99,-1.32,.4,.64,.32)
    yield 'gold',oval(0,8.7,-1.38,.29,.35,.27)
    yield 'hair',oval(0,8.99,-1.31,.26,.17,.23)
    for s in (-1,1):
        yield 'sleeve',oval(.4*s,8.15,-1.44,.22,.36,.26)
        yield 'gold',oval(.34*s,8.03 if drum else 8.43,-1.7,.12,.14,.12)
    if drum:
        yield 'taiko',trimesh.creation.cylinder(.33,.26,sections=24).apply_translation([0,8,-1.76])
        yield 'hide',trimesh.creation.cylinder(.28,.02,sections=24).apply_translation([0,8,-1.9])
    else:
        yield 'flute',block(-.54,.8,8.47,8.56,-1.79,-1.7)


def orchestra():
    for turn in range(4):
        count,depth = (10,22) if turn%2 else (16,14.4)
        for i in range(count):
            x = (i-(count-1)/2)*2.5
            for stock in (bracket(), carving(i%2)):
                yield from place(place(stock,x,depth),0,0,turn)
        half = count*1.25
        yield from place([('binder',block(-half,half,11,11.3,depth,depth+.6))],0,0,turn)


def members():
    yield from daibutsuden.members()
    yield from orchestra()
    yield 'pond',block(-42,42,-1.9,-1.54,-60,24)
    yield 'island',block(-26,26,-2,-.38,-18,18)
    for r,m in place(phoenix.passage(40,upper=False),3,-18,3):
        yield r,m.apply_translation([0,-.9,0])
    for i in range(11):
        z = -18-min(39.6,max(.4,i*4))
        for x in (1.5,4.5):
            yield 'pier',block(x-.36,x+.36,-2,-.9,z-.36,z+.36)
