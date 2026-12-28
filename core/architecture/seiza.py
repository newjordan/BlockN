"""Seiza palace: twin slotted cypress domes over polar instruments, Y up."""
from math import pi, sin
import numpy as np
from trimesh.transformations import rotation_matrix as rotate
from . import kondo, washi
from .tenmon import arc, LAT
from .suisya import shaft
from .kigumi import block, sori, wedged_bent, mitesaki

POLE = rotate(-LAT, [1,0,0])
POLE[1,3] = 6.5


def instrument(hour):
    yield 'axis', shaft(0,0,-6.8,6.8,.3).apply_transform(POLE)
    for z in (-6.2,6.2):
        for role,m in washi.bearing():
            foot = m.vertices[:,1]==0
            m.apply_translation([0,-4.5,z]).apply_transform(POLE)
            # Plumb the legs from the sloping shoulders, trim to deck.
            if foot.any():
                height = 3.975
                m.vertices[foot,2] -= height*sin(LAT)
                m.vertices[foot,1] = 0
            yield role,m
    # Three independently phased meridians; radial seams terminate at the shaft.
    for j,r in enumerate((3,4,5)):
        spin = rotate((hour*(j+1)+j*4)*pi/12,[0,0,1])
        tilt = rotate(pi/2,[1,0,0])
        for side in (-1,1):
            frame = POLE@spin@rotate(side*pi/2,[0,0,1])@tilt
            for i in range(-34,34):
                m = arc(r,.18,.24,i*pi/72,(i+1)*pi/72)
                if i in (-34,33):
                    end = np.abs(m.vertices[:,0]) < .11*r
                    m.vertices[end,0] = .3
                yield 'orbit'+str(j),m.apply_transform(frame)
                mark = block(r+.09,r+(.34 if i%6==0 else .2),-.024,.024,-.09,.09)
                yield 'index',mark.apply_transform(frame@rotate((i+.5)*pi/72,[0,0,1]))
    yield 'sun', shaft(0,0,-.6,.6,1.1).apply_transform(POLE)


def dome(azimuth):
    # Two opposed open sectors and an oculus. Meridional ribs back the skin.
    for i in range(96):
        a = azimuth+i*pi/48
        for y in (.22,6.28):
            m = arc(9.5,.72,.44,a,a+pi/48)
            yield 'track',m.apply_transform(rotate(-pi/2,[1,0,0])).apply_translation([0,y,0])
        if i%48<10:
            continue
        if i%2==0:
            yield 'mast',block(9.3,9.7,.44,6.06,-.18,.18).apply_transform(rotate(a,[0,1,0]))
        for j in range(30):
            for role,r,d,w in [('copper',9.65,.1,1),('domerib',9.35,.3,.22)]:
                if role=='domerib' and i%2:
                    continue
                m = block(r,r+d,0,1,0,w)
                radius,v,u = m.vertices.copy().T
                t,b = (v+j)*pi/68,a+u*pi/48
                m.vertices[:] = np.column_stack((radius*np.cos(t)*np.cos(b),
                    6.5+radius*np.sin(t),-radius*np.cos(t)*np.sin(b)))
                m.invert()
                yield role,m


def tower(hour,azimuth):
    for h in (0,6,12):
        for z in range(-10,11,4):
            yield from wedged_bent(10,z,h,h+5.7)
            for x in range(-8,9,4):
                yield 'column',block(x-.23,x+.23,h,h+5.7,z-.23,z+.23)
            yield 'carrier',block(-10.4,10.4,h+5.7,h+5.9,z-.24,z+.24)
        for s in (-1,1):
            for x in range(-10,11,2):
                yield from mitesaki(x,h+3.75,10*s,s)
        for i in range(70):
            yield 'board',block(-10.5,10.5,h+5.9,h+6,-10.5+i*.3,-10.2+i*.3)
        yield from sori(13,13,2.5,1.25,h+4.75)
    for stream in (dome(azimuth),instrument(hour)):
        for role,m in stream:
            yield role,m.apply_translation([0,18,0])


def members(hour=1):
    for i in range(4):
        yield 'bank',block(-53+i,53-i,2*i,2*i+2,-22+i,25-i)
    for i in range(40):
        yield 'approach',block(-6,6,0,(i+1)*.2,-38+.4*i,-37.6+.4*i)
    yield "landing",block(-6,6,6,8,-20,-19)
    yield "landing",block(-6,6,4,8,-21,-20)
    yield "landing",block(-6,6,2,8,-22,-21)
    for role,m in kondo.members():
        yield role,m.apply_translation([0,8,0])
    for s in (-1,1):
        for role,m in tower(s*hour,pi/2-5*pi/48+s*.32):
            yield role,m.apply_translation([35*s,8,0])
