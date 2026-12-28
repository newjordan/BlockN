"""Tsurugaoka-inspired axial Hachiman shrine, Y up, approach from -Z."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import kondo
from .kigumi import block, mitesaki


def lattice():
    # Five continuous top housings meet five inverted stock lengths. All
    # shoulders stay on the same cut plane despite the rectangular grid.
    for cross in (False,True):
        pitch, spacing = (3.5,4) if cross else (4,3.5)
        end = pitch*2+.5
        edge = []
        for j in range(-2,3):
            a,b = j*pitch-.2,j*pitch+.2
            edge.extend([(a,.6),(a,.3),(b,.3),(b,.6)])
        for i in range(-2,3):
            m = extrude_profile([(-end,0),(-end,.6),*edge,(end,.6),(end,0)],.4)
            m.apply_translation([0,0,i*spacing])
            if cross:
                m.vertices[:] = m.vertices[:,[2,1,0]]*[1,-1,1]+[0,.6,0]
            yield 'cross' if cross else 'summer',m.apply_translation([0,1,-52])


def maiden():
    yield from lattice()
    for x in range(-8,9,4):
        for z in np.linspace(-59,-45,5):
            yield 'pad',block(x-.4,x+.4,0,1,z-.4,z+.4)
    for i in range(68):
        x = -8.5+i*.25
        yield 'board',block(x,x+.25,1.6,1.8,-59.5,-44.5)
    for upper in (False,True):
        for role,m in kondo.roof(upper):
            m.vertices[:] = (m.vertices-[0,1.2,0])*[.5,.64,.58]+[0,1.8,-52]
            yield role,m


def roofs():
    # Strip ends share the exact valley line: 32-.75*d = 29-.5*abs(x).
    for center,width in ((0,19),(26,13)):
        for sign in (-1,1):
            inside = (center==0)==(sign==1)
            for i in range(-4*width,4*width):
                for j in range(16):
                    m = block(i/4,(i+1)/4,0,.18,j/16,(j+1)/16)
                    x,y,z = m.vertices.T
                    d = z*(np.minimum(8,4+abs(x)*2/3) if inside else 8)
                    y += 32-.75*d
                    z[:] = center+sign*d
                    if sign<0:
                        m.invert()
                    yield 'kawara',m
            for x in range(-width+1,width):
                end = min(8,4+abs(x)*2/3) if inside else 8
                m = block(x-.09,x+.09,31.75,32,0,end)
                m.vertices[:,1] -= .75*m.vertices[:,2]
                yield 'taruki',m.apply_scale([1,1,sign]).apply_translation([0,0,center])
        yield 'ridge',block(-width-.6,width+.6,32.18,32.8,center-.3,center+.3)
        for i in range(-width+3,width,3):
            yield 'gilt',block(i-.24,i+.24,32.8,33.24,center-1,center+1)
    for i in range(-24,24):
        for j in range(24):
            m = block(i/4,(i+1)/4,0,.18,j/24,(j+1)/24)
            x,y,z = m.vertices.T
            stop = 4+abs(x)*2/3
            z[:] = stop+z*(26-2*stop)
            y += 29-.5*abs(x)
            yield 'valley',m
    yield 'ridge',block(-.2,.2,29.18,29.62,4,22)


def shrine():
    for center,width in ((0,16),(26,10)):
        for s in (-1,1):
            z = center+s*6
            axes = np.linspace(-width,width,10 if not center else 6)
            for x in axes:
                yield 'column',block(x-.3,x+.3,16,24.6,z-.3,z+.3)
                yield from mitesaki(x,24.6,z,s)
            yield 'keta',block(-width-1,width+1,26.4,26.8,z-.24,z+.24)
            for a,b in zip(axes,axes[1:]):
                if a<0<b and (not center or s<0):
                    continue
                yield 'paper',block(a+.3,b-.3,16,24.6,z-.05,z+.05)
                for x in np.linspace(a+.36,b-.36,12):
                    yield 'kumiko',block(x-.05,x+.05,16,24.6,z-.16,z-.05)
                for y in range(17,25):
                    yield 'rail',block(a+.3,b-.3,y,y+.12,z-.22,z-.16)
        for x in (-width,width):
            yield 'paper',block(x-.08,x+.08,16,26.8,center-5.7,center+5.7)
            for z in np.linspace(center-5.6,center+5.6,39):
                yield 'kumiko',block(x-.16,x+.16,16,26.8,z-.05,z+.05)
            for i in range(24):
                z = center-6+i*.5
                yield 'gable',block(x-.12,x+.12,26.8,31.75-.75*max(abs(z-center),abs(z+.5-center)),z,z+.5)
        for x in axes:
            yield 'tie',block(x-.22,x+.22,26.8,27.25,center-6,center+6)
            for d in (-4,0,4):
                yield 'kingpost',block(x-.16,x+.16,27.25,31.35-.75*abs(d),center+d-.16,center+d+.16)
        for d in (-4,0,4):
            y = 31.75-.75*abs(d)
            yield 'purlin',block(-width-2,width+2,y-.4,y,center+d-.18,center+d+.18)
    for z in range(7,20,2):
        for x in (-4,4):
            yield 'column',block(x-.2,x+.2,16,25.6,z-.2,z+.2)
        yield 'tie',block(-4.5,4.5,25.6,26,-.16+z,.16+z)
        m = block(-6,0,28.75,29,z-.1,z+.1)
        m.vertices[:,1] += .5*m.vertices[:,0]
        yield 'taruki',m
        yield 'taruki',m.copy().apply_scale([-1,1,1])
        yield 'kingpost',block(-.15,.15,26,28.75,z-.15,z+.15)
    for i in range(4):
        w = 3-.25*i
        yield 'dais',block(-w,w,16+i*.25,16.25+i*.25,28+i*.2,31.5)
    for x in (-1.6,1.6):
        for z in (29,31):
            yield 'column',block(x-.15,x+.15,17,18.3,z-.15,z+.15)
    yield 'gilt',block(-2,2,18.3,18.55,28.7,31.3)
    yield from roofs()


def approach():
    for i in range(80):
        z = -40+.375*i
        y = (i+1)/5
        yield 'tread',block(-6,6,0,y,z,z+.375)
        for s in (-1,1):
            x = s*6.4
            yield 'curb',block(x-.4,x+.4,0,y+.35,z,z+.375)
            if i%4==0:
                yield 'lantern',block(x-.2,x+.2,y+.35,y+1.7,z,z+.375)
                yield 'gilt',block(x-.32,x+.32,y+1.7,y+2,z-.12,z+.495)
    for j in range(188):
        z = -10+j*.25
        yield 'board',block(-24,24,15.85,16,z,z+.25)
    for i in range(16):
        for x in range(-24,24,2):
            yield 'ishi',block(x,x+2,i,min(i+1,15.85),-10,37)
        for s in (-1,1):
            x = sorted((s*6.8,s*24))
            yield 'bank',block(*x,i,i+1,-40+i*1.875,-10)


def members():
    yield from approach()
    yield from maiden()
    yield from shrine()
