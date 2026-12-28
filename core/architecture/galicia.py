"""Imagined Galician pilgrimage rotunda with six satellite shell chapels. Y up, m."""
import numpy as np
from .kigumi import block

HALF = np.pi/24
T = np.tan(HALF)


def sector(a,b,lo,hi,u=-1,v=1):
    """Apothem coordinates; adjacent mitres meet on radial planes."""
    m = block(a,b,lo,hi,u,v)
    m.vertices[:,2] *= m.vertices[:,0]*T
    return m


def crown():
    """Split compression ring. Drive the side key radially from the eye."""
    yield 'lower',sector(4,5,28,28.6)
    yield 'upper',sector(4,5,29.6,30)
    for s in (-1,1):
        cheek = sector(4,5,28.6,29.6)
        z = cheek.vertices[:,2]
        z[s*z<0] = -.22 if s<0 else .32
        yield 'cheek',cheek
    tongue = block(4,5,28.6,29.6,-.22,.22)
    x,_,z = tongue.vertices.T
    z[z>0] += .08*(x[z>0]-4)
    yield 'tongue',tongue
    key = block(3.8,5,28.6,29.6,.22,.32)
    x,_,z = key.vertices.T
    z[z<.32] += .08*(x[z<.32]-4)
    yield 'key',key


def height(r):
    return 30-16*((r-5)/19)**2


def bay(detail):
    yield from crown()
    yield 'ishi',block(23,25,0,.6,-1,1)
    yield 'post',block(23.4,24.6,.6,12,-.6,.6)
    yield 'plate',sector(23.3,24.7,12,12.6)
    seat = block(23.3,24,12.6,13,-.45,.45)
    x,y,_ = seat.vertices.T
    y[y>12.6] += (24-x[y>12.6])*(height(24-19/12)-14)/(19/12)
    yield 'capital',seat
    yield 'lantern',block(4.15,4.85,30,34,-.18,.18)
    yield 'halo',sector(4,5,34,34.5)
    cap = sector(.08,5.4,34.5,34.72)
    cap.vertices[:,1] += (5.4-cap.vertices[:,0])*1.45
    yield 'copper',cap
    for j in range(4):
        for side in (-1,1):
            yield 'gold',block(23.36,24.64,2+j*2.9,2.16+j*2.9,*sorted((side*.6,side*.66)))
    for r,q in zip(np.linspace(5,24,13),np.linspace(5,24,13)[1:]):
        rib = block(r,q,-1,0,-.45,.45)
        rib.vertices[:,1] += height(rib.vertices[:,0])
        yield 'rib',rib
        for sign in (-1,1):
            band = belt(r,q)
            if sign < 0:
                band.vertices[:,2] *= -1
                band.invert()
            yield 'band',band
        for k in range(detail):
            a,b = r+(q-r)*k/detail,r+(q-r)*(k+1)/detail
            for i in range(-4,4):
                panel = sector(a,b,0,.14,i/4,(i+1)/4)
                x,y,z = panel.vertices.T
                z[:] = np.sign(z)*(.45+(abs(z)/(T*x)-.25)*(T*x-.45)/.75)
                # Fluted shell over straight chord segments, flush along each rib.
                y += np.interp(x,[r,q],[height(r),height(q)])+flute(x,z)
                yield ('gold' if i in (-1,0) else 'jade' if i in (-4,3) else 'kawara'),panel


def flute(x,z):
    # Leave the bearing strip flat over the principal.
    return .46*np.maximum(abs(z)-.45,0)*(1-abs(z)/(T*x))


def belt(r,q):
    m = sector(r,r+.07,-.13,0,0,1)
    x,y,z = m.vertices.T
    z[z==0] = .45
    y += np.interp(x,[r,q],[height(r),height(q)])
    return m


def members():
    for n in range(7):
        a = n*np.pi/3
        scale = .34 if n else 1
        offset = np.array([np.cos(a),0,np.sin(a)])*(33.5 if n else 0)
        for j in range(24):
            angle = j*2*HALF
            c,s = np.cos(angle),np.sin(angle)
            matrix = np.array([[c,0,s],[0,1,0],[-s,0,c]])*scale
            for role,m in bay(1 if n else 5):
                m.vertices[:] = m.vertices@matrix+offset
                yield role,m
