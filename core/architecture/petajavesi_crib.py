"""Petäjävesi-inspired log cross church, invented lantern carpentry. Y up, m."""
import numpy as np
from .kigumi import block

T = np.tan(np.pi/8)


def turn(stream, n):
    c,s = np.cos(n*np.pi/4),np.sin(n*np.pi/4)
    for role,m in stream:
        m.vertices[:] = m.vertices@[[c,0,s],[0,1,0],[-s,0,c]]
        yield role,m


def wedge(a,b,y,h,u=-1,v=1):
    m = block(a,b,y,y+h,u,v)
    m.vertices[:,2] *= T*m.vertices[:,0]
    return m


def truss():
    """Diagonal pendentive and mitred starter pierced by one square drift key."""
    for role,y,h,a,b in [('beam',21,1,9.45,10.55),('shoe',22,.6,9.5,10.5)]:
        for sign in (-1,1):
            jaw = block(a,b,y,y+h,*sorted((sign*.2,sign*4.6)))
            x,_,z = jaw.vertices.T
            end = abs(z)>1
            z[end] = sign*T*x[end]
            yield role,jaw
        yield 'lip',block(a,9.8,y,y+h,-.2,.2)
        yield 'lip',block(10.2,b,y,y+h,-.2,.2)
    yield 'key',block(9.8,10.2,20.7,22.6,-.2,.2)


def crib(j):
    # Reverse the projecting half of the corner lap every course.
    for a,b in [(9.5,10),(10,10.5)]:
        m = wedge(a,b,22.6+j*.4,.4)
        x,_,z = m.vertices.T
        mid = x==10
        # Move the seam vertex along the tangent to the corner bisector.
        d = (-1)**j*.27
        x[mid] -= np.sign(z[mid])*T*d
        z[mid] += d
        yield ('pine' if j%2 else 'log'),m


def lantern(n):
    if n%2:
        yield from truss()
    else:
        yield 'beam',wedge(9.45,10.55,21,1)
        yield 'shoe',wedge(9.5,10.5,22,.6)
    for j in range(12):
        yield from crib(j)
    for i in range(-3,4):
        yield 'post',block(9.65,10.35,27.4,32.6,i*1.25-.16,i*1.25+.16)
    for y in (28,31.8,32.6):
        yield 'gold',wedge(9.42,10.58,y,.4) if y==32.6 else block(10.35,10.5,y,y+.16,-4,4)
    for r,q,h,k in [(12,8,33,35),(8,5,35,40),(5,2,40,42),(2,.1,42,51)]:
        for j in range(10):
            for i in range(14):
                tile = wedge(r+(q-r)*(j+1)/10,r+(q-r)*j/10,0,.16,i/7-1,(i+1)/7-1)
                x,y,_ = tile.vertices.T
                y += h+(x-r)*(k-h)/(q-r)
                yield ('jade' if j==0 else 'kawara'),tile


def arm():
    yield 'ishi',block(10,40,0,.6,-10,10)
    for i in range(80):
        yield 'board',block(10,40,.6,.8,i/4-10,i/4-9.75)
    yield 'post',block(9,10,.8,20,9,10)
    yield 'tie',block(9,10,20,21,-9,10)
    for j in range(48):
        y = .8+j*.4
        w = 9.5 if j<28 else (20-y-.4)/.8
        if w>1e-6:
            for s in (-1,1):
                gap = 2 if j<12 else 0
                yield 'log',block(39.5,40,y,y+.4,*sorted((s*gap,s*w)))
    for s in (-1,1):
        for j in range(28):
            y = .8+j*.4
            for i in range(6):
                x = 10+i*5
                for a,b in ([(0,1.4),(3.6,5)] if 10<=j<22 else [(0,5)]):
                    yield ('pine' if j%2 else 'log'),block(x+a,x+b,y,y+.4,*sorted((s*9.5,s*10)))
        for i in range(6):
            x = 12.5+i*5
            for t in range(-1,2):
                yield 'gold',block(x+t*.55-.05,x+t*.55+.05,4.8,9.6,*sorted((s*9.68,s*9.82)))
            for y in (6.35,7.95):
                yield 'gold',block(x-1.1,x+1.1,y,y+.1,*sorted((s*9.82,s*9.94)))
        for i in range(15):
            x = 11+2*i
            post = block(x-.2,x+.2,.8,14.2,*sorted((s*6.6,s*7)))
            top = post.vertices[:,1]>1
            post.vertices[top,1] = 19.8-.8*abs(post.vertices[top,2])
            yield 'post',post
            rafter = block(x-.2,x+.2,-.52,0,*sorted((0,s*10.8)))
            rafter.vertices[:,1] += 20.32-.8*abs(rafter.vertices[:,2])
            yield 'rib',rafter
            for j in range(6):
                yield 'pew',block(x-.32,x+.32,.8,1.22,*sorted((s*(1.6+j*.8),s*(2.38+j*.8))))
        for i in range(80):
            for j in range(36):
                tile = block(10+i*.39,10.39+i*.39,0,.15,*sorted((s*j*.3,s*(j+1)*.3)))
                tile.vertices[:,1] += 20.32-.8*abs(tile.vertices[:,2])
                yield ('jade' if j in (0,34) else 'kawara'),tile


def members():
    yield 'ishi',block(-10,10,0,.6,-10,10)
    for i in range(80):
        yield 'board',block(-10,10,.6,.8,i/4-10,i/4-9.75)
    for n in range(8):
        if not n%2:
            yield from turn(arm(),n)
        yield from turn(lantern(n),n)
