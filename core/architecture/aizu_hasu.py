"""Hasu — imagined Aizu moon procession over the moat. Metres, Y up."""
import numpy as np
from . import renritsu
from .gion_hashigo import eye
from .hikone_kaidan import journal
from .kigumi import block
from .takayama_shishi import oval

SITES = [(20+12*i,3,-25) for i in range(-3,4)]


def hinges():
    for site in SITES:
        for i in range(6):
            c,s = np.cos(i*np.pi/3),np.sin(i*np.pi/3)
            frame = np.array([[c,0,s],[0,1,0],[-s,0,c]])
            yield site+1.5*frame[:,2],frame


def lug(x,w,r,size,length,up):
    m = eye(x,w,r,size,length-size)
    v = m.vertices
    v[:,1:] = up*v[:,[2,1]]*[1,-1]
    return m


def seat(r=.09):
    yield 'spindle',journal(-.65,.65,r)
    for s in (-1,1):
        yield 'stile',lug(.43*s,.11,r,.18,.9,-1)
        yield 'washer',journal(.595*s-.055,.595*s+.055,r,.145)


def petal(r=.09):
    yield 'heel',lug(0,.30,r+.004,.15,.58,1)
    # Piecewise ruled silk, with a shared cambers-and-widths table for both ribs.
    y = np.linspace(.58,4.1,17)
    t = np.linspace(0,1,17)
    width = .3-.24*t+.54*np.sin(np.pi*t)
    bow = .19*np.sin(np.pi*t)
    for i in range(16):
        for role,a,b,d in [('silk' if i<11 else 'blush',-1,1,.024),
                           ('rib',-1,0,.055),('rib',0,1,.055)]:
            m = block(a,b,y[i],y[i+1],-d,d)
            v = m.vertices
            k = i+(v[:,1]>y[i]+.1).astype(int)
            if role=='rib':
                v[:,0] = (a+b)*(width[k]-.045)+.045*v[:,0]
            else:
                v[:,0] *= width[k]-.045
            v[:,2] += bow[k]
            yield role,m


def radial(parts):
    for pivot,frame in hinges():
        for role,m in parts():
            m.vertices[:] = m.vertices@frame.T+pivot
            yield role,m


def moving():
    yield from radial(petal)


def members():
    yield from renritsu.members()
    yield 'moat',block(-29,69,-2.2,-2,-38,-12)
    for i in range(-11,12):
        x = 20+4*i
        for z in (-29,-25,-21):
            yield 'pile',block(x-.23,x+.23,-2,1,z-.23,z+.23)
        yield 'capbeam',block(x-.24,x+.24,1,1.42,-31,-19)
    for z in range(-31,-18):
        yield 'runner',block(-25,65,1.42,1.68,z-.1,z+.1)
    for i in range(300):
        x = -25+i*.3
        yield 'board',block(x,x+.298,1.68,1.8,-31.2,-18.8)
    for x,h,z in SITES:
        for i in range(14):
            a = x-2.1+i*.3
            yield 'dais',block(a,a+.3,1.8,2.1,z-2.1,z+2.1)
        yield 'wick',block(x-.15,x+.15,2.1,4,z-.15,z+.15)
        yield oval('moon',[x,4.95,z],[1.06,1.06,1.06])
    yield from radial(seat)
    yield from moving()
