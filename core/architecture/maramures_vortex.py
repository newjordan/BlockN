"""Maramureș ridge sanctuary. Speculative counter-twisted oak shells; metres Y up."""
from math import pi, tau
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .petajavesi_crib import turn, wedge, T
from .hida_school import sector


def saddle():
    """Mortised mitre ring drops onto shoulders. Drive from the outer face."""
    x = [6,6.22,6.78,7]
    m = cut_stock(x,[0,.7],[-3,-.42,.42,3],lambda i,j,k: i!=1 or k!=1)
    a,_,z = m.vertices.T
    z[abs(z)>1] *= T*a[abs(z)>1]/3
    yield 'saddle',m
    m = cut_stock(x,[-1,0,.7,1,1.4],[-.65,-.42,-.18,.18,.42,.65],
                  lambda i,j,k: j==0 or i==1 and 1<=k<=3 and not (j==2 and k==2))
    a,y,_ = m.vertices.T
    y[y==1] += .14*(a[y==1]-6.5)
    yield 'shoulder',m
    m = block(5.65,7.35,.7,1,-.18,.18)
    a,y,_ = m.vertices.T
    y[y==1] += .14*(a[y==1]-6.5)
    yield 'tusk',m


def spiral(n,hand):
    # Each horizontal slice is a scaled, rotated octagon. The ribs directly
    # under the shingles follow the same station schedule as the seam battens.
    for j in range(n):
        def strip(r,q,u,v):
            m = wedge(r,q,j*.55,.55,u,v)
            x,y,z = m.vertices.T
            t = y/(n*.55)
            a = hand*pi/2*t
            scale = .036+.964*(1-t)**1.45
            x[:],z[:] = scale*(x*np.cos(a)-z*np.sin(a)),scale*(x*np.sin(a)+z*np.cos(a))
            return m
        yield 'rib',strip(6.22,6.78,-.14,.14)
        yield 'batten',strip(6.78,6.99,-1,1)
        for k in range(15):
            role = 'verdigris' if k==7 or j in (1,n//2,n-4) else ('ash' if (k+j)%3 else 'shale')
            yield role,strip(6.99,7.16,2*k/15-1,2*(k+1)/15-1)


def face(h,n,hand,door):
    yield 'mast',block(6,7,0,h-1,-.65,.65)
    for role,m in saddle():
        yield role,m.apply_translation([0,h,0])
    for role,m in spiral(n,hand):
        yield role,m.apply_translation([0,h+1.4,0])
    for i in range(22):
        yield 'board',wedge(.04,6,0,.23,i/11-1,(i+1)/11-1)
    for j in range((h-8)*2):
        for s in (-1,1):
            m = wedge(6.3,6.7,j*.5,.5,*sorted((0,s)))
            z = m.vertices[:,2]
            z[z==0] = .65*s
            if door and j<10:
                continue
            if 5<=j<=9 and not door:
                yield 'light',m
            else:
                yield 'log' if j%2 else 'pine',m
    for j in range(12):
        a = 9-2*j/12
        for k in range(21):
            m = wedge(a-2/12,a,h-10,.18,k/10.5-1,(k+1)/10.5-1)
            m.vertices[:,1] += (9-m.vertices[:,0])*1.5
            yield 'verdigris' if j==0 else 'shale',m
    yield 'lip',wedge(6.7,7,h-8,1)
    for j in range(2):
        y = h-7+j*5.5
        m = wedge(6,7,y,.5)
        z = m.vertices[:,2]
        # Keep the full ring outboard of the masts.
        m.vertices[:,0] += 1
        z[:] = np.sign(z)*T*m.vertices[:,0]
        yield 'belt',m
    for i in range(23):
        u = 2*i/23-1
        yield 'pale',wedge(7.2,7.48,h-6.5,2,u,u+.046)
    yield 'gold',wedge(7.14,7.54,h-4.5,.16)


def tower(h,n,hand):
    for i in range(8):
        yield from turn(face(h,n,hand,i==6),i)
    yield 'yoke',block(-6,6,h-3,h-2,-.55,.55)
    yield 'stem',block(-.19,.19,h-9,h-3,-.19,.19)
    profile = [(0,.27),(.4,1.45),(1.2,1.83),(3.9,2.28),(4.6,2.96),(4.9,3)]
    for i in range(64):
        for (y,r),(b,d) in zip(profile,profile[1:]):
            m = sector(r-.18,r,h-3-b,b-y,i*tau/64,(i+1)*tau/64)
            m.vertices[m.vertices[:,1]<h-3-(y+b)/2,::2] *= d/r
            yield 'bronze',m
    top = h+1.4+n*.55
    yield 'gold',block(-.24,.24,top,top+3,-.24,.24)
    yield 'gold',block(-1.2,1.2,top+1.7,top+2,-.17,.17)


def members():
    for i in (-1,0,1):
        x = 19*i
        y = 0 if i else 4
        for role,m in tower(14,42,-1) if i else tower(24,64,1):
            yield role,m.apply_translation([x,y,0])
        for j in range(12+y*3):
            for k in range(19):
                yield 'hill',block(x+k-9.5,x+k-8.5,y-(j+1)/3,y-j/3,-11-j*.3,11+j*.3)
        for j in range(12+y*3):
            z = -11-.55*j
            yield 'tread',block(x-2.7,x+2.7,y-(j+1)/3,y-j/3,z-.55,z)
