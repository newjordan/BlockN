"""Hengshan-inspired hanging monastery. Rock face Z=0; ascent toward +X."""
from core.architectural_geometry import extrude_profile
from .kigumi import block, _U, _W
from .uto import bored
from .yingxian import cluster


def anchor():
    # One two-metre strip of cliff. Cross-key bears on both rock shoulders.
    beam = bored(-.1,.1,-4,.4,-.32,.32,0).apply_scale([4,4,1])
    beam.vertices[:] = beam.vertices[:,[2,0,1]] + [0,0,2]
    yield 'needle',beam
    yield 'lock',block(-.8,.8,-.16,.16,1.84,2.16)
    for a,b in [(-1,-.32),(.32,1)]:
        for l,r in [(0,1.84),(2.16,4)]:
            yield 'jaw',block(a,b,-.4,.4,l,r)
        for lo,hi in [(-.4,-.16),(.16,.4)]:
            yield 'lip',block(a,b,lo,hi,1.84,2.16)
    yield 'stop',block(-.32,.32,-.4,.4,3.6,4)


def station(x,h,base):
    for role,m in anchor():
        yield role,m.apply_translation([x,h-.8,0])
    yield 'ishi',block(x-1,x+1,base,h-1.2,0,4)
    yield 'ishi',block(x-1,x+1,h-.4,44+(x*17)%5,0,4)
    yield 'rock',block(x-1,x+1,base,48+(x*13)%7,4,9)
    yield 'foot',block(x-.45,x+.45,h-9,h-8,-1,0)
    brace = block(x-.22,x+.22,h-8,h-1.2,-1,-.32)
    brace.vertices[:,2] -= (brace.vertices[:,1]-h+8)*1.55
    yield 'raker',brace


def flight(base):
    for j in range(40):
        x = .3*j
        y = (j+1)*.2
        yield 'tread',block(x,x+.3,y-.2,y,-13.8,-10.2)
        for z in (-13.65,-10.35):
            pin = block(x+.1,x+.2,y,y+1,z-.05,z+.05)
            top = pin.vertices[:,1]>y
            pin.vertices[top,1] += pin.vertices[top,0]*2/3-y+.1
            yield 'baluster',pin
    for z in (-13.65,-10.35):
        rail = block(0,12,1.1,1.22,z-.08,z+.08)
        rail.vertices[:,1] += _U*8
        yield 'rail',rail
    for j in range(6):
        x = 1+2*j
        h = x*2/3-.7
        yield from station(x,h,base)
        cap = block(x-.32,x+.32,h-.4,h+.4,-13.8,-10.2)
        top = cap.vertices[:,1]>h
        cap.vertices[top,1] = cap.vertices[top,0]*2/3-.5
        yield 'saddle',cap
    for z in (-13.3,-10.7):
        runner = block(0,12,-.5,-.2,z-.14,z+.14)
        runner.vertices[:,1] += 8*_U
        yield 'runner',runner
        for j in range(40):
            x = j*.3
            # Tapered bedding below each horizontal tread.
            wedge = extrude_profile([(x,j*.2-.2),(x+.3,j*.2),(x,j*.2)],.28)
            yield 'wedge',wedge.apply_translation([0,0,z])


def roof():
    # Folded pitch with lifted corners and separately laid glazed pan tiles.
    for s in (-1,1):
        for i in range(100):
            x = (i-50)*.25
            for j in range(15):
                a,b = sorted((-5+s*j*.33,-5+s*(j+1)*.33))
                for role,w,h in [('kawara',.25,.12),('taruki',.1,-.19)]:
                    if role=='taruki' and i%2:
                        continue
                    m = block(x,x+w,min(0,h),max(0,h),a,b)
                    u = (j+(_W if s>0 else 1-_W))/15
                    m.vertices[:,1] += 6.7+3*(1-u)**2+.85*u*(m.vertices[:,0]/12.5)**8
                    yield role,m
    yield 'ridge',block(-12.5,12.5,9.82,10.14,-5.16,-4.84)
    for s in (-1,1):
        for j in range(6):
            x = s*(12.35+j*.11)
            yield 'finial',block(x-.055,x+.055,10.14+j*.1,10.48+j*.1,-5.2,-4.8)


def hall(base):
    for x in range(-11,12,2):
        yield from station(x,0,base)
    yield from gallery()


def gallery():
    for j in range(14):
        yield 'joist',block(-12,12,-.4,-.12,-13.7+j,-13.45+j)
    for j in range(96):
        yield 'board',block(-12+j*.25,-11.75+j*.25,-.12,0,-14,0)
        yield 'baluster',block(-12+j*.25,-11.92+j*.25,0,1,-13.8,-13.7)
    yield 'rail',block(-12,12,1,1.14,-13.84,-13.66)
    for s in (-1,1):
        z = -5+3.5*s
        for x in range(-10,11,4):
            yield 'column',block(x-.24,x+.24,0,5,z-.24,z+.24)
            for role,m in cluster(0):
                m.vertices[:] = (m.vertices-[0,5,-10])*[-s*.6,.6,-s*.6]+[x,5,z]
                yield role,m
            yield 'packer',block(x-.13,x+.13,5.36,6.08,z-.13,z+.13)
        yield 'plate',block(-11,11,6.08,6.36,z-.2,z+.2)
        for i in range(-10,10):
            if s<0 and abs(i+.5)<2:
                continue
            yield 'panel',block(i,i+1,0,1.2,z-.36,z-.26)
            yield 'silk',block(i,i+1,1.2,4.6,z-.36,z-.26)
            for j in range(6):
                yield 'lattice',block(i+j/6,i+j/6+.04,1.2,4.6,z-.42,z-.36)
            for j in range(10):
                yield 'lattice',block(i,i+1,1.2+j*.34,1.25+j*.34,z-.46,z-.42)
    for x in range(-10,11,4):
        yield 'tie',block(x-.15,x+.15,6.36,6.66,-8.7,-1.3)
        yield 'king',block(x-.15,x+.15,6.66,9.16,-5.15,-4.85)
    yield 'spine',block(-12,12,9.16,9.51,-5.16,-4.84)
    yield 'altar',block(-7,7,0,1,-4,-2)
    for x in (-4,0,4):
        for j,w in enumerate((1.5,1.3,1,.8,.5,.3,.15)):
            yield 'stupa',block(x-w,x+w,1+j*.5,1.5+j*.5,-3-w*.6,-3+w*.6)
    yield from roof()


def members():
    for i in range(3):
        for role,m in hall(-12-8*i):
            yield role,m.apply_translation([36*i-36,12+8*i,0])
        if i<2:
            for role,m in flight(-12-8*i):
                yield role,m.apply_translation([36*i-24,12+8*i,0])
