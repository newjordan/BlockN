"""Echizen festival study: nine suspended drums in three tiered keeps.
Invented square-drive beaters. Metres, Y up; zero stroke touches the hide.
"""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .mino import sleeve
from .woolhall import cut_stock


def drive():
    xs = [-.36,-.1,.1,.36]
    ys = [-.2,-.08,.08,.2]
    shaft = cut_stock([-2,-.1,.1,2],ys,[-.2,.2],lambda i,j,k: i!=1 or j!=1)
    lever = cut_stock(xs,[-2.6,*ys,.45],[-.4,-.2,.2,.4],
                      lambda i,j,k: not (1<=j<=3 and k==1 or i==1 and j==2))
    key = block(-.1,.1,-.08,.08,-.65,.55)
    for role,m in [('arbor',shaft),('lever',lever),('cotter',key)]:
        x,y,z = m.vertices.T
        lip = np.isclose(abs(x),.1)&np.isclose(abs(y),.08)
        x[lip] *= 1-.35*z[lip]
        yield role,m


def beater(angle):
    if not 0<=angle<=.8:
        raise ValueError('outside strike arc')
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    def rock(m):
        return m.apply_transform(turn).apply_translation([0,7,-1.65])
    for role,m in drive():
        yield role,rock(m)
    yield 'mallet',rock(block(-.52,.52,-3.4,-2.6,-.4,.4))
    for x in (-1.65,1.65):
        yield 'journal',rock(sleeve(.6,.2,.32,True).apply_translation([x,0,0]))
        yield 'bearing',sleeve(.56,.325,.5,False,True).apply_translation([x,7,-1.65])
        yield 'standard',block(x-.28,x+.28,0,6.5,-2.15,-1.15)


def drum():
    profile = [(1.34,-1.2),(1.56,-.85),(1.68,0),(1.56,.85),(1.34,1.2),
               (1.19,1.2),(1.41,.85),(1.53,0),(1.41,-.85),(1.19,-1.2),(1.34,-1.2)]
    yield 'barrel',trimesh.creation.revolve(profile,sections=48).apply_translation([0,4,0])
    for s in (-1,1):
        hide = trimesh.creation.cylinder(radius=1.34,height=.05,sections=48)
        yield 'hide',hide.apply_translation([0,4,s*1.225])
        for t in np.arange(32)*np.pi/16:
            pin = trimesh.creation.cylinder(radius=.045,height=.04,sections=8)
            yield 'stud',pin.apply_translation([1.24*np.cos(t),4+1.24*np.sin(t),s*1.27])
        hoop = trimesh.creation.annulus(1.56,1.72,height=.16,sections=48)
        x,y,z = hoop.vertices.T
        inner = np.hypot(x,y)<1.6
        hoop.vertices[inner,:2] *= (1-.12*s*z[inner]/(.85*1.56))[:,None]
        yield 'band',hoop.apply_translation([0,4,.77*s])
        yield 'sling',block(-.09,.09,5.71,8,.77*s-.08,.77*s+.08)
        yield 'beam',block(-3,3,8,8.48,.77*s-.21,.77*s+.21)
        for x in (-3,3):
            yield 'red',block(x-.21,x+.21,0,8,.77*s-.21,.77*s+.21)


def keep(levels):
    yield 'ishi',block(-13,13,-1.5,-.25,-10,10)
    for i in range(-26,26):
        yield 'board',block(i/2,(i+1)/2,-.25,0,-10,10)
    for i in (-1,0,1):
        yield from place(drum(),7*i,0)
        yield from place(beater(.36*abs(i)),7*i,0)
    for n in range(levels):
        a,b,h = 12-2*n,8-n,10+7*n
        foot = h-3.4 if n else 0
        for x in range(-a,a+1,2):
            yield from place(wedged_bent(b,0,foot,h),x,0,1)
            for s in (-1,1):
                yield from tokyo(x,h,s*b,s)
                if x<a and (n or s>0):
                    yield 'plaster',block(x+.2,x+1.8,max(foot,h-3.4),h-.3,s*b-.07,s*b+.07)
                    for j in range(6):
                        u = x+.32+.26*j
                        yield 'renji',block(u,u+.09,max(foot,h-3.4),h-.3,s*b+.07*s-.05,s*b+.07*s+.05)
        for s in (-1,1):
            yield 'red',block(-a-.6,a+.6,h+.64,h+.96,s*(b+.32)-.19,s*(b+.32)+.19)
        # Fly beams reach beneath both fascia runs. Cut each shoe to the
        # lower four corners of its actual curved fascia segment.
        for s in (-1,1):
            for x in range(-a,a+1,2):
                yield 'fly',block(x-.15,x+.15,h+.4,h+.64,*sorted((s*(b+.84),s*(b+2))))
            yield 'plate',block(-a-2,a+2,h+.64,h+.67,*sorted((s*(b+1.65),s*(b+2))))
        def roof(run,rise,rows):
            for role,m in sori(a+2,b+2,run,rise,h+.96,rows):
                if role=='fascia' and abs(m.vertices[:,2].mean())>b+1.65:
                    shoe = m.copy()
                    # kigumi stock uses U,V,W in binary order (V stride two).
                    v = shoe.vertices[:,1].reshape(2,2,2)
                    v[:,1,:] = v[:,0,:]
                    v[:,0,:] = h+.67
                    yield role,m
                    yield 'shoe',shoe
                else:
                    yield role,m
        if n+1==levels:
            yield from roof(b+1.5,3.8,14)
            yield 'ridge',block(-5,5,h+4.76,h+5.25,-.5,.5)
        else:
            yield from roof(2.5,2.2,10)
            for x in range(-a+2,a-1,2):
                for s in (-1,1):
                    z = s*(b-1.4)
                    yield 'core',block(x-.16,x+.16,h-.39,h+3.32,z-.16,z+.16)
            yield 'deck',block(-a+.5,a-.5,h+3.32,h+3.6,-b+.5,b-.5)


def members():
    yield 'court',block(-48,48,-2,-1.5,-24,19)
    for i in (-1,0,1):
        yield from place(keep(3 if i else 5),31*i,5*abs(i))
        for j in range(6):
            z = 5*abs(i)-10-.65*j
            yield 'tread',block(31*i-8,31*i+8,-1.5,-.25*j,z-.65,z)
