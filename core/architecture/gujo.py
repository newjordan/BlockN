"""Gujō water festival palace. Interpretive tipping bamboo flumes; metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent


def half(inner, outer, depth, square=False):
    """Lower half sleeve along Z; optional flat bedding and vertical shoulders."""
    vertices, faces = [], []
    for i,t in enumerate(np.linspace(0,np.pi,17)):
        a,b = np.cos(t),-np.sin(t)
        r = outer/max(abs(a),abs(b)) if square else outer
        for radius,z in [(inner,-1),(inner,1),(r,1),(r,-1)]:
            vertices.append([radius*a,radius*b,z*depth/2])
        if i:
            for j in range(4):
                p,q = 4*i+j,4*i+(j+1)%4
                faces.extend([[p-4,q-4,q],[p-4,q,p]])
    faces.extend([[0,2,1],[0,3,2],[64,65,66],[64,66,67]])
    m = trimesh.Trimesh(vertices,faces,process=False)
    if m.volume<0:
        m.invert()
    return m


def tipper(angle):
    if not -.12<=angle<=.12:
        raise ValueError('outside flume travel')
    yield 'pin',trimesh.creation.cylinder(.115,1.6,sections=32)
    for s in (-1,1):
        for role,k in [('bed',1),('lid',-1)]:
            m = half(.12,.29,.24,True)
            yield role,m.apply_transform(np.diag([1,k,k,1])).apply_translation([0,0,s*.6])
        yield 'boss',trimesh.creation.cylinder(.2,.08,sections=32).apply_translation([0,0,s*.76])
    turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    hub = trimesh.creation.annulus(.115,.25,height=.52,sections=32)
    x,y,z = hub.vertices.T
    mask = y>.15
    y[mask] = .32
    yield 'hub',hub.apply_transform(turn)
    for role,r,x0,x1 in [('bamboo',.32,-1.6,3.32),('ballast',.26,-1.6,-.68)]:
        m = half(.26 if role=='bamboo' else .012,r,x1-x0)
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        yield role,m.apply_translation([(x0+x1)/2,.64,0]).apply_transform(turn)


def gallery(head):
    yield 'ishi',block(-12,12,-1,0,-8,8)
    for j in range(-24,24):
        yield 'board',block(-12,12,0,.14,j/3,(j+1)/3)
    for x in range(-10,11,2):
        yield from place(wedged_bent(7,0,.14,head),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,head,s*7,s)
            yield 'fly',block(x-.12,x+.12,head+.46,head+.55,*sorted((s*7.84,s*8.9)))
            yield 'cord',block(x-.04,x+.04,head-3,head-.65,s*5-.04,s*5+.04)
            for j in range(9):
                radius = .38+.24*np.sin(j*np.pi/8)
                lamp = trimesh.creation.cylinder(radius,.18,sections=16)
                lamp.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
                yield 'red' if j%2 else 'gold',lamp.apply_translation([x,head-3.09-j*.18,s*5])
    for s in (-1,1):
        yield 'beam',block(-11,11,head+.64,head+.94,s*7.32-.2,s*7.32+.2)
        yield 'plate',block(-11.9,11.9,head+.55,head+.63,*sorted((s*8.3,s*9)))
        for j in range(-47,48):
            yield 'rail',block(j/4-.05,j/4+.05,.14,1.3,s*7.75-.06,s*7.75+.06)
        yield 'beam',block(-12,12,1.3,1.5,s*7.75-.1,s*7.75+.1)
    for role,m in sori(11.9,9,8.5,5,head+.94,16):
        if role=='fascia' and abs(m.vertices[:,2].mean())>8.5:
            shoe = m.copy()
            y = shoe.vertices[:,1].reshape(2,2,2)
            y[:,1,:] = y[:,0,:]
            y[:,0,:] = head+.63
            yield 'shoe',shoe
        yield role,m
    yield 'ridge',block(-3.4,3.4,head+5.94,head+6.52,-.5,.5)


def members():
    for i in range(4):
        x,h = 24*i-36,4.8*(3-i)
        yield 'bank',block(x-12,x+12,-3,h-1,-25,25)
        yield 'water',block(x-12,x+12,h-1,h-.72,-9,9)
        for s in (-1,1):
            for r,m in gallery(16 if not i else 10):
                yield r,m.apply_translation([x,h,s*17])
        for j in range(5):
            u,y = x-9.6+4.8*j,h+6.5-.96*j
            for k in range(-3,4):
                z = 2.3*k
                for s in (-1,1):
                    yield 'fork',block(u-.29,u+.29,h-1,y-.29,z+s*.6-.12,z+s*.6+.12)
                for r,m in tipper(.12*np.cos((j+k+i)*1.5)):
                    yield r,m.apply_translation([u,y,z])
