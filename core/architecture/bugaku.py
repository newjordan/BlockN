"""Imagined Inland Sea bugaku theatre. Fixed crescent boxes around a raft, Y up."""
import numpy as np
from .garan import place
from .hakama_shoro import rod
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock


def cradle():
    """U stock wraps the float; two headed tusks lock it above a pierced cap."""
    x = [-1.5,-1.12,-1.04,-.88,-.8,.8,.88,1.04,1.12,1.5]
    yield 'sling',cut_stock(x[1:-1],[-1.4,-1,.6,1,1.2,1.4],[-.25,.25],
                            lambda i,j,k: not j or (i!=3 and not (j==3 and i in (1,5))))
    yield 'cap',cut_stock(x,[.6,1],[-.45,-.25,.25,.45],
                          lambda i,j,k: k!=1 or i in (0,4,8))
    for s in (-1,1):
        key = cut_stock([-.08,.08],[.96,1,1.2,1.28],[-.68,-.45,.62],
                        lambda i,j,k: not k or j==1)
        yield 'kusabi',key.apply_translation([s*.96,0,0])


def raft():
    for x in range(-12,13,3):
        yield 'float',block(x-.8,x+.8,-1,.6,-14,14)
        for z in range(-12,13,3):
            yield from place(cradle(),x,z)
        yield 'runner',block(x-.32,x+.32,1,1.52,-13.5,13.5)
    for i in range(-54,54):
        yield 'board',block(-13.5,13.5,1.52,1.7,i/4,i/4+.25)


def tower():
    for level,r in enumerate((11,7,3)):
        h = 10+level*7
        for turn in range(4):
            for i in range(r):
                x = 2*i+1-r
                stock = [('pillar',block(x-.29,x+.29,h-8.42 if level else 1.7,h-1.8,-r-.29,-r+.29)),
                         *mitesaki(x,h-1.8,-r,-1)]
                if level:
                    stock.append(('screen',block(x-.72,x+.72,h-4,h-2,-r-.1,-r+.1)))
                    for j in range(-4,5):
                        u = x+j*.16
                        stock.append(('renji',block(u-.025,u+.025,h-4,h-2,-r-.15,-r-.1)))
                elif x:
                    stock.extend([('paper',rod([x,6,-r-1],[x,7.4,-r-1],.39)),
                                  ('gold',rod([x,7.4,-r-1],[x,8.8,-r-1],.08))])
                yield from place(stock,0,0,turn)
            for d in (0,1.6):
                t = (3-d)/(r+2.75)
                depth = (6 if level==2 else (r+3)*.55)*(.48*t+.52*t*t)-.12
                yield from place([('plate',block(-r-d,r+d,h,h+depth,-r-d-.21,-r-d+.21))],0,0,turn)
            yield from place([('nuki',block(-r-.4,r+.4,h-2.4,h-2,-r-.13,-r+.13))],0,0,turn)
        for x in range(-r+1,r,2):
            yield 'tie',block(x-.16,x+.16,h-2,h-1.6,-r,r)
        for i in range(-4*r,4*r):
            yield 'board',block(-r,r,h-1.6,h-1.42,i/4,i/4+.25)
        # Lower roofs stop at the next colonnade; only the crown closes.
        a = r+3
        for role,m in sori(a,a,a-.25,6 if level==2 else a*.55,h,2*a):
            if level==2 or abs(m.vertices[:,[0,2]]).max()>r-3:
                yield role,m
    yield "king",block(-.28,.28,22.58,29.8,-.28,.28)
    yield 'spire',rod([0,29.8,0],[0,36,0],.23)
    for i in range(9):
        yield 'gold',rod([0,30.4+i*.5,0],[0,30.6+i*.5,0],1.24-i*.1)
    for i in range(-24,24):
        yield 'stage',block(-6,6,1.7,2.1,i*.25,i*.25+.25)
    for s in (-1,1):
        x = s*5
        for u in (x-.8,x+.8):
            yield 'stand',block(u-.13,u+.13,2.1,5.8,4.78,5.22)
        yield 'taiko',rod([x,4,4.4],[x,4,5.6],1.35)
        for z in (4.32,5.6):
            yield 'skin',rod([x,4,z],[x,4,z+.08],1.31)


def crescent():
    # Two mirrored 126-degree grandstands; five rising ranks and a folded canopy.
    for i in range(2,30):
        t = i*np.pi/40
        for radius in (21,29):
            x,z = radius*np.sin(t),radius*np.cos(t)
            yield 'pile',rod([x,-3,z],[x,10,z],.31)
        yield "sleeper",rod([20*np.sin(t),1.1,20*np.cos(t)],[30*np.sin(t),1.1,30*np.cos(t)],.24)
        yield 'beam',rod([20*np.sin(t),9.7,20*np.cos(t)],[30*np.sin(t),9.7,30*np.cos(t)],.28)
        yield 'king',rod([25*np.sin(t),9.7,25*np.cos(t)],[25*np.sin(t),12.6,25*np.cos(t)],.21)
        if i==29:
            break
        def strip(a,b,lo,hi,j=0,n=1):
            m = block(i+j/n,i+(j+1)/n,lo,hi,a,b)
            u,y,r = m.vertices.copy().T
            m.vertices[:,0] = r*np.sin(u*np.pi/40)
            m.vertices[:,2] = r*np.cos(u*np.pi/40)
            return m
        yield 'floor',strip(20,30,1.3,1.7)
        yield 'rail',strip(20,20.2,2.75,2.94)
        for j in range(5):
            yield 'picket',strip(20,20.15,1.7,2.75,j*4,20)
            yield 'seat',strip(22+j*1.3,23.3+j*1.3,1.7,2.1+.42*j)
        for j in range(6):
            for k in range(24):
                r = 19+k*.5
                m = strip(r,r+.5,0,.16,j,6)
                m.vertices[:,1] += 12.6-.45*abs(np.linalg.norm(m.vertices[:,[0,2]],axis=1)-25)
                yield 'kawara',m
                if j%2==0:
                    spar = strip(r,r+.5,-.22,0,j*3,18)
                    spar.vertices[:,1] += 12.6-.45*abs(np.linalg.norm(spar.vertices[:,[0,2]],axis=1)-25)
                    yield 'taruki',spar


def members():
    yield 'sea',block(-36,36,-3.2,0,-30,35)
    yield from raft()
    yield from tower()
    for role,m in crescent():
        mirror = m.copy().apply_scale([-1,1,1])  # exporter recentres stock in place
        yield role,m
        yield role,mirror
