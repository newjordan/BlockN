"""Imagined Kuwana tidal castle: two independent mitre locks. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, wedged_bent, tokyo, sori
from .omi_biwa import pavilion


REACH = 10.35
ANGLE = np.arctan2(3.6, REACH)
LENGTH = np.hypot(REACH, 3.6)


def bearing():
    """Fixed square shoe and circular journal with 5 mm radial play."""
    shoe = trimesh.creation.annulus(.245, .65, height=.5, sections=48)
    xy = shoe.vertices[:, :2]
    outside = np.linalg.norm(xy, axis=1) > .4
    xy[outside] *= .65 / abs(xy[outside]).max(axis=1, keepdims=True)
    pin = trimesh.creation.cylinder(.24, .5, sections=48)
    for role, m in [('shoe',shoe), ('journal',pin)]:
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]+[0,-.25,0]
        yield role, m


def leaf():
    yield 'heel', block(-.4,.4,0,8,-.4,.4)
    for role,m in bearing():
        top = m.copy().apply_translation([0,8.5,0])
        yield role,m
        yield role,top
    end = LENGTH-.55
    nose = block(end,LENGTH,0,8,-.38,.38)
    x,_,z = nose.vertices.T
    mask = x>end
    x[mask] += z[mask]*np.tan(ANGLE)
    yield 'mitre',nose
    for a,b in zip(np.linspace(.4,end,33),np.linspace(.4,end,33)[1:]):
        yield 'plank',block(a,b,0,8,-.12,.12)
    for s in (-1,1):
        for j in range(6):
            y = j*1.52
            yield 'wale',block(.4,end,y,y+.4,*sorted((s*.12,s*.33)))
            for x in np.linspace(.65,end-.25,9):
                yield 'boss',block(x-.08,x+.08,y+.12,y+.28,*sorted((s*.33,s*.37)))
        brace = block(.4,end,0,.32,*sorted((s*.37,s*.4)))
        brace.vertices[:,1] += .4+6.88*(brace.vertices[:,0]-.4)/(end-.4)
        yield 'brace',brace


def gates(angle):
    """Mirror the machined end face; rotate about fixed heels toward the banks."""
    if not ANGLE <= angle <= np.pi/2:
        raise ValueError('outside gate travel')
    turn = trimesh.transformations.rotation_matrix(-angle,[0,1,0])
    for s in (1,-1):
        for role,m in leaf():
            if role!='shoe':
                m.apply_transform(turn)
            yield role,m.apply_scale([s,1,1]).apply_translation([-s*REACH,0,0])


def gallery():
    for x in range(-16,17,2):
        yield from place(wedged_bent(4,0,0,5),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,5,s*4,s)
            if x<16 and abs(x+1)>2:
                yield 'plaster',block(x+.2,x+1.8,0,2.4,s*4-.08,s*4+.08)
                for i in range(7):
                    a = x+.3+i*.21
                    yield 'renji',block(a,a+.09,2.4,4.17,s*4-.07,s*4+.07)
    for s in (-1,1):
        yield 'keta',block(-16.4,16.4,5.64,6,s*4.32-.2,s*4.32+.2)
    yield from sori(18,6,5.8,3,6.18,10)
    yield 'ridge',block(-12.4,12.4,9.18,9.6,-.28,.28)


def island(center):
    for x in range(-8,9,2):
        yield "joist",block(x-.2,x+.2,6.7,7,-44,44)
    for z in range(-44,44,2):
        yield 'crib',block(-9,9,-1,6.7,z,z+2)
        for i in range(8):
            a = z+i*.25
            yield 'board',block(-9,9,7,7.2,a,a+.25)
        for s in (-1,1):
            for j in range(16):
                yield 'revetment',block(*sorted((9*s,9.1*s)),j*.45,j*.45+.45,z,z+2)
    for z in (-31,31):
        yield from place(pavilion(3 if center else 2),0,z,1)
    if center:
        yield from place(pavilion(5),0,0,1)
    else:
        yield from place(gallery(),0,0,1)
    for s in (-1,1):
        for i in range(-21,22):
            if abs(i)==13:
                continue
            x,z = s*8.6,i*2
            yield 'red',block(x-.1,x+.1,0,1.5,z-.1,z+.1)
            yield 'gold',block(x-.13,x+.13,1.5,1.65,z-.13,z+.13)
            for y in (.55,1.2):
                yield 'red',block(x-.08,x+.08,y,y+.12,z-1,z+1)


def members():
    for x in (-40,0,40):
        for role,m in island(x==0):
            yield role,m.apply_translation([x,0 if role in ('crib','joist','board','revetment') else 7.2,0])
    for x in (-20,20):
        for z in (-26,26):
            yield from place(gates(ANGLE if x<0 else 1.46),x,z,2 if z>0 else 0)
            for s in (-1,1):
                a = x+s*REACH
                yield 'bed',block(a-.65,a+.65,-1,-.5,z-.65,z+.65)
                yield 'anchor',block(*sorted((a+s*.65,a+s*1.65)),7.2,8.5,z-.65,z+.65)
