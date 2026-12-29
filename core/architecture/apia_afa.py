"""Apia ‘Afa — speculative Samoan council fale and woven public dais, metres."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .fale import plan
from .kigumi import block
from .woolhall import cut_stock


def strand(x, phase, turns):
    """Sweep one ply of laid coconut fibre round a filleted rectangular circuit."""
    path = []
    for i in range(4):
        a = i*pi/2
        y = 26.33 + (.74 if i in (0,3) else -.74)
        z = 1.2 if i<2 else -1.2
        for t in np.linspace(a,a+pi/2,12,endpoint=False):
            path.append((y+.24*cos(t),z+.24*sin(t),t))
        b = a+pi/2
        for d in np.linspace(0,1.48 if i%2==0 else 2.4,48,endpoint=False):
            path.append((y+.24*cos(b)-d*sin(b),z+.24*sin(b)+d*cos(b),b))
    y,z,t = np.array(path).T
    length = np.hypot(np.diff(y,append=y[0]),np.diff(z,append=z[0]))
    u = phase+turns*2*pi*(length.cumsum()-length)/length.sum()
    v = np.arange(8)*pi/4
    dx = .055*np.cos(u[:,None])+.043*np.cos(v)
    dr = .055*np.sin(u[:,None])+.043*np.sin(v)
    points = np.stack((x+dx,y[:,None]+dr*np.cos(t[:,None]),z[:,None]+dr*np.sin(t[:,None])),axis=-1)
    a = np.arange(dx.size).reshape(dx.shape)
    b,c = np.roll(a,-1,1),np.roll(a,-1,0)
    d = np.roll(c,-1,1)
    faces = np.stack([a,b,c,c,b,d],axis=-1).reshape(-1,3)
    return trimesh.Trimesh(points.reshape(-1,3),faces,process=False)


def crutch(turns=9):
    if turns not in range(6,13):
        raise ValueError('lay')
    for s in (-1,1):
        m = cut_stock([-.68,-.43,-.19,.19,.43,.68],[1,25.24,25.46,26,27],
                      [0,.55,1.1],lambda i,j,k: not (j==3 and k==0 or j==1 and i in (1,3)))
        # Split below the eyes into two spreading legs.
        _,y,z = m.vertices.T
        z[y==1] += 5
        if s<0:
            m.apply_scale([1,1,-1])
        yield 'breadfruit',m
    yield 'spine',block(-3,3,26,27.15,-.55,.55)
    yield 'packer',block(-.18,.18,27.15,27.375,-.55,.55)
    for x in (-.31,.31):
        for i,r in enumerate(('coir','ochre','umber')):
            yield r,strand(x,i*2*pi/3,turns)


def course(i,j,a,b,h,d,roof=True):
    m = block(a,b,h,h+d,i,j)
    for v in m.vertices:
        r,y,t = v
        x,z,_ = plan(t,r/2)
        v[:] = 2*x,y+(27.43-22*(r/30)**2 if roof else 0),2*z
    return m


def members():
    for x in range(-24,25,6):
        for role,m in crutch():
            yield role,m.apply_translation([x,0,0])
    yield 'crest',block(-24,24,27.375,28.55,-1.5,1.5)
    yield 'ishi',block(-24,24,-1,1,-.5,.5)
    for i in range(72):
        for j in range(30):
            r = 1.5+j
            yield 'rib',course(i,i+.105,r,r+1,0,.42)
            if j%2==0:
                yield 'purlin',course(i,i+1,r,r+.23,.42,.21)
            for k in range(10):
                band = j in (5,6,19,20,26,27)
                role = ('russet' if (k+3*i+j)%7 else 'straw') if band else ('leaf' if (k+j+i)%4 else 'palm')
                yield role,course(i+k/10,i+(k+1)/10,r,r+1,.63,.48+.06*(j%2))
        if i%36<24:
            yield 'crest',course(i,i+1,.05,1.5,27.375,1.175,False)
        yield 'ishi',course(i,i+1,.5,31,-1,2,False)
        for j in range(11):
            r = 7+j*1.75
            for k in range(4):
                yield ('mat' if (i+k+j)%2 else 'rush'),course(i+k/4,i+(k+1)/4,r,r+1.75,1,.05,False)
            if j in (2,5,8) and i%6:
                yield 'cushion',course(i+.15,i+.85,r+.3,r+1.25,1.05,.21,False)
        cap = 27.43-22*(28.5/30)**2
        yield 'ring',course(i,i+1,27.5,28.5,cap-.65,.65,False)
        yield 'post',course(i,i+.19,27.6,28.4,1,cap-1.65,False)
        for k in range(12):
            yield ('ochre' if k%3 else 'umber'),course(i-.018,i+.208,27.55,28.45,cap-2+k*.1,.08,False)
        if i%6:
            for k in range(14):
                yield ('rush' if k%4 else 'russet'),course(i+.21,i+.99,28.1,28.19,cap-.88-k*.19,.18,False)
        else:
            for k in range(6):
                yield 'tread',course(i+.2,i+1,31+k*.48,31.48+k*.48,-1,1.8-k*.2,False)
