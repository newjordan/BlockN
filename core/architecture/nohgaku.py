"""Outdoor Noh theatre. Metres, Y up; the audience faces north (+Z)."""
import numpy as np

from .kigumi import block, tokyo, wedged_bent


def canopy(half, back, front, eave, pitch):
    # Split at the ridge so each course lies in exactly one roof plane.
    for side in (-1, 1):
        def pitched(a, b, y, h, z, end):
            m = block(*sorted((side*a, side*b)), y, y+h, z, end)
            m.vertices[:, 1] += eave + pitch*(half-abs(m.vertices[:, 0]))
            return m
        for z in np.arange(front+.15, back, .45):
            yield 'taruki', pitched(0, half, 0, .18, z, z+.1)
        rows = round(half/.45)
        for j in range(rows):
            for z in np.arange(front, back-.01, .6):
                yield 'kawara', pitched(j*half/rows, (j+1)*half/rows, .18, .14, z, min(back,z+.6))
        x = side*(half+.06)
        yield 'fascia', block(x-.06,x+.06,eave,eave+.32,front,back)
    yield 'ridge', block(-.14,.14,eave+half*pitch+.27,eave+half*pitch+.56,front,back)


def stage():
    for z in (-3,0,3,5.6):
        for x in (-3,0,3):
            yield 'shoe', block(x-.35,x+.35,0,.3,z-.35,z+.35)
            yield 'pier', block(x-.2,x+.2,.3,.84,z-.2,z+.2)
        yield 'bearer', block(-3.6,3.6,.84,1.13,z-.16,z+.16)
    for i in range(24):
        yield 'board', block(-3.6+.3*i,-3.3+.3*i,1.13,1.25,-3.6,6)
    for z in (-3,3):
        yield from wedged_bent(3,z,1.25,5.2)
        for side in (-1,1):
            yield from tokyo(3*side,5.2,z,side)
        yield 'beam', block(-3.4,3.4,5.84,6.14,z-.18,z+.18)
        yield 'king', block(-.14,.14,6.14,7.94,z-.14,z+.14)
    for x in (-3,0,3):
        yield 'keta', block(x-.14,x+.14,7.94-.6*abs(x),8.24-.6*abs(x),-4.8,7.2)
    for x in (-3,3):
        yield 'backpost', block(x-.15,x+.15,1.25,6.14,5.42,5.72)
    yield from canopy(4.8,7.2,-4.8,5.36,.6)
    # Kagami-ita: a crooked pine in layered relief against vertical cedar.
    for i in range(24):
        yield 'cedar', block(-3.6+.3*i,-3.3+.3*i,1.25,5.45,5.84,6)
    for j in range(13):
        x = .56*np.sin(j*.48)
        trunk = block(x-.22,x+.22,1.25+j*.28,1.53+j*.28,5.7,5.84)
        trunk.vertices[trunk.vertices[:,1]>1.4+j*.28,0] += .56*np.sin((j+1)*.48)-x
        yield 'trunk', trunk
        if j in (4,7,10,12):
            span = (16-j)*.21
            y = 1.35+j*.28
            yield 'branch', block(-span,span,y,y+.1,5.59,5.7)
            for k in range(-3,4):
                c = k*span/3
                yield 'pine', block(c-.4,c+.4,y+.09,y+.32+.09*(k%2),5.47,5.7)
    for i in range(4):
        yield 'tread', block(-1,1,0,.25*(i+1),-5.2+i*.4,-4.8+i*.4)


def bridge():
    """Local +Z runs out to the mirror room; shear keeps end cuts flush."""
    for z in np.arange(.3,18,2.9):
        for x in (-.9,.9):
            yield 'foot', block(x-.25,x+.25,0,.35,z-.25,z+.25)
            yield 'stilt', block(x-.15,x+.15,.35,.8,z-.15,z+.15)
        yield 'capbeam', block(-1.2,1.2,.8,.98,z-.13,z+.13)
    for z in np.linspace(1.6,17.5,7):
        yield from wedged_bent(.9,z,1.25,4.35)
        yield 'saddle', block(-.12,.12,3.96,4.71,z-.1,z+.1)
    for x in (-.9,0,.9):
        yield 'stringer', block(x-.1,x+.1,.98,1.15,0,18)
        y = 4.71-.4*abs(x)
        yield 'plate', block(x-.1,x+.1,y,y+.2,1.32,18)
    for i in range(72):
        yield 'walk', block(-1.2,1.2,1.15,1.25,i*.25,(i+1)*.25)
    for x in (-.9,.9):
        for j in range(6):
            z = 1.8+2.65*j
            for y in (1.6,2.15):
                yield 'rail', block(x-.06,x+.06,y,y+.1,z,z+2.25)
    for i, color in enumerate(('violet','paper','scarlet','ochre','jade')):
        yield color, block(-.7+i*.28,-.42+i*.28,1.32,3.7,17.55,17.6)
    yield from canopy(1.5,18,1.32,4.31,.4)


def gallery(bays):
    # Four-metre boxes with a central stair, twelve rising rows per box.
    width = bays*4
    for x in range(0,width+1,4):
        for j in range(12):
            z = -j-.5
            y = .6+.3*j
            yield 'pad', block(x-.24,x+.24,0,.18,z-.24,z+.24)
            yield 'stud', block(x-.15,x+.15,.18,y-.31,z-.15,z+.15)
            yield 'joist', block(x-.13,x+.13,y-.31,y-.11,z-.5,z+.5)
        for z in (-.5,-11.5):
            y = 5.6-.3*z
            yield 'column', block(x-.13,x+.13,.49+.3*int(-z),y-.32,z-.13,z+.13)
        raker = block(x-.12,x+.12,5.28,5.6,-12.5,.5)
        raker.vertices[:,1] -= .3*raker.vertices[:,2]
        yield 'raker', raker
    for x in range(0,width,4):
        for i in range(3):
            yield 'entry', block(x+1.55,x+2.45,0,.15*(i+1),.6-.3*i,.9-.3*i)
    for j in range(12):
        z = -j-1
        y = .6+j*.3
        yield 'tier', block(-.15,width+.15,y-.11,y,z,z+1)
        for x in range(0,width,4):
            yield 'step', block(x+1.55,x+2.45,y,y+.15,z,z+.34)
            for a in (x+.17,x+2.48):
                for k in range(6):
                    yield 'mat', block(a,a+1.35,y,y+.05,z+.16+.14*k,z+.3+.14*k)
    for j in range(26):
        z = -12.5+.5*j
        p = block(-.35,width+.35,5.6,5.77,z+.16,z+.34)
        p.vertices[:,1] -= .3*p.vertices[:,2]
        yield 'purlin', p
        for i in range(width*2+1):
            x = -.25+i*.5
            tile = block(x,x+.5,5.77,5.91,z,z+.5)
            tile.vertices[:,1] -= .3*tile.vertices[:,2]
            yield 'kawara', tile


def members():
    yield 'gravel', block(-23,21,-.25,0,-21,19)
    yield from stage()
    for role,m in bridge():
        v = m.vertices
        v[:] = np.column_stack((-3.6-v[:,2],v[:,1],4.8+v[:,0]+v[:,2]/3))
        yield role,m
    for role,m in gallery(9):
        yield role,m.apply_translation([-18,0,-8])
    for role,m in gallery(6):
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[7,0,-6]
        yield role,m
