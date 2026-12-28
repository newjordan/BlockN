"""Voss riding hall study, metres Y up. Scissor crowns with opposed saddle keys."""
import numpy as np
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def saddle():
    for s in (-1,1):
        m = cut_stock([-2,-.18,.18,2],[-.4,-.18,.18,.4],sorted([0,.48*s]),
                      lambda i,j,k: i!=1 or j!=1)
        x,y,z = m.vertices.T
        # Keep the rectangular drift passage level through both inclined blades.
        y += 23+np.where((abs(x)>1)|(abs(y)>.3),s*.5*x,0)
        yield 'fir' if s<0 else 'pine',m
    for s in (-1,1):
        m = block(-.18,.18,22.82,23.18,-.82,.82)
        x,y,z = m.vertices.T
        face = s*(y-23)<0
        y[face] = 23+.15*z[face]
        yield 'heel' if s<0 else 'toe',m


def spring(x):
    t = (np.abs(x)-2)/14
    return 22-8*t*(1+t)


def panel(a,b,c,d,h,k):
    m = block(a,b,h,k,c,d)
    m.vertices[:,1] += spring(m.vertices[:,0])
    return m


def truss():
    yield from saddle()
    for s in (-1,1):
        for i in range(2,16,2):
            a,b = sorted([s*i,s*(i+2)])
            for h in (0,2):
                yield 'chord',panel(a,b,-.48,.48,h-.4,h+.4)
            for sign in (-1,1):
                m = block(a,b,.4,1.6,*sorted([0,.26*sign]))
                x,y,z = m.vertices.T
                x[:] = a+.12*(x-a)+1.76*np.where(sign>0,(y-.4)/1.2,(1.6-y)/1.2)
                y += np.interp(x,[a,b],spring(np.array([a,b])))
                yield 'web',m
        x = s*15.6
        yield 'ishi',block(x-.78,x+.78,0,.6,-.8,.8)
        m = block(x-.4,x+.4,.6,5.6,-.48,.48)
        top = m.vertices[:,1]>1
        m.vertices[top,1] += (16-abs(m.vertices[top,0]))*(spring(14)-6)/2
        yield 'mast',m
        yield 'stave',block(1.6*s-.14,1.6*s+.14,24.8,27,-.26,.26)
        # Fill from upper scissor to horizontal lantern sill.
        m = block(*sorted((s,1.85*s)),23,24.4,*sorted((0,.48*s)))
        low = m.vertices[:,1]<24
        m.vertices[low,1] = 23.4+.5*abs(m.vertices[low,0])
        yield 'shoe',m
    yield "sill",block(-2,2,24.4,24.8,-2,2)


def members():
    yield 'sand',block(-22,22,-.75,0,-54,54)
    for z in range(-48,49,4):
        yield from place(truss(),0,z)
    for s in (-1,1):
        for j in range(24):
            c = -48+j*4
            for h in (1,2,4,5):
                yield 'rail',block(15.6*s-.12,15.6*s+.12,h,h+.25,c+.48,c+3.52)
            for i in range(10):
                u = c+.5+.3*i
                yield 'pale',block(15.84*s-.11,15.84*s+.11,0,4,u,u+.26)
                yield 'renji',block(1.6*s-.07,1.6*s+.07,24.8,27,u,u+.08)
            for i in range(6):
                x = s*(12.1+.5*i)
                yield 'bench',block(x-.25,x+.25,0,.45+.35*i,c,c+4)
        for i in range(2,16,2):
            a,b = sorted((i*s,(i+.5)*s))
            m = block(a,b,2.4,2.8,-51,51)
            m.vertices[:,1] += spring(i)+(abs(m.vertices[:,0])-i)*(spring(i+2)-spring(i))/2
            yield "purlin",m
        m = block(s*1.6-.2,s*1.6+.2,27,27.3,-51,51)
        m.vertices[[2,3,6,7],1] += 2.9*(1-abs(m.vertices[[2,3,6,7],0])/3)
        yield 'cap',m
    for j in range(-102,102):
        c = j*.5
        for s in (-1,1):
            for i in range(4,34):
                a,b = sorted((s*i/2,s*(i+1)/2))
                for role,h,k in [('kawara',3,3.15),('deck',2.8,3)]:
                    m = panel(a,b,c,c+.5,h,k)
                    x,y,z = m.vertices.T
                    # Match the two-metre chord planes rather than a smooth curve.
                    u = i//4*2
                    y += spring(u)+(abs(x)-u)*(spring(u+2)-spring(u))/2-spring(x)
                    yield role,m
            for i in range(6):
                m = block(*sorted((s*i/2,s*(i+1)/2)),27.3,27.65,c,c+.5)
                m.vertices[:,1] += 2.9*(1-abs(m.vertices[:,0])/3)
                yield 'crown',m
        yield 'ridge',block(-.18,.18,30.2,30.9,c,c+.5)
    for s in (-1,1):
        z = s*48.7
        for i in range(-31,31):
            x = i/2+.25
            yield 'red',block(x-.23,x+.23,7 if abs(x)<4 else 0,
                              spring(max(2,abs(x)))+1.15,z-.22,z+.22)
        for i in range(24):
            m = block(-.14,.14,1,6.6,-.12,.12)
            theta = i*np.pi/12
            a,b = np.cos(theta),np.sin(theta)
            m.vertices = m.vertices @ [[a,b,0],[-b,a,0],[0,0,1]]+[0,15,z+.34*s]
            yield 'sun',m
        yield 'gold',block(-1,1,14,16,z+.34*s-.12,z+.34*s+.12)
