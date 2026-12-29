"""Hakata race: imagined seven-team kabuto floats, Y up, metres."""
from .garan import gallery, place
from .sanmon import members as gate
from .takayama_shishi import oval
from .woolhall import block, cut_stock, brace

SITES = [(8*i,0,-2*abs(i)) for i in range(-3,4)]
POLES = (-1.8,-.6,.6,1.8)
BENTS = (-1,1)


def chassis(p=.05):
    """Raised integral pole ears pass through yokes. Opposed folding cotters."""
    if not .03 <= p <= .07:
        raise ValueError('cotter half depth')
    for x in POLES:
        zs = [-4,*[z+d for z in BENTS for d in (-.12,-p,p,.12)],4]
        yield 'pole',cut_stock([x-.13,x-.08,x+.08,x+.13],
            [1.44,1.7,1.98,1.98+2*p,2.2],zs,
            lambda i,j,k: j==0 or (i==1 and k%4 and not (j==2 and k%4==2)))
    for z in BENTS:
        yield 'yoke',cut_stock([-2.35,*[x+d for x in POLES for d in (-.08,.08)],2.35],
            [1.7,1.98],[z-.22,z-.12,z+.12,z+.22],lambda i,j,k: not(i%2 and k==1))
        for x in POLES:
            for s in (-1,1):
                m = block(-.31,.31,0,p,z-p,z+p)
                v = m.vertices
                seam = v[:,1]==(0 if s==1 else p)
                v[seam,1] += v[seam,0]*p*2
                yield ('upper' if s==1 else 'lower'),m.apply_translation([x,1.98+(s+1)*p/2,0])


def crew(legs):
    for a in POLES:
        x = a+.29
        for z in (-3.56,-2.75,-1.94,1.94,2.75,3.56):
            if legs:
                for s in (-1,1):
                    yield 'tabi',block(x+.1*s-.07,x+.1*s+.07,0,.83,z-.11,z+.11)
            else:
                yield 'happi',block(x-.21,x+.21,.83,1.44,z-.16,z+.16)
                yield 'sash',block(x-.22,x+.22,.95,1.04,z-.17,z+.17)
                yield oval('skin',[x,1.59,z],[.135,.18,.14])
                yield 'sash',block(x-.14,x+.14,1.65,1.69,z-.14,z+.14)


def load(color):
    yield from chassis()
    yield from crew(False)
    for x in (-1.2,0,1.2):
        yield 'sill',block(x-.11,x+.11,1.98,2.25,-1.6,1.6)
    for i in range(16):
        yield 'board',block(-2.3,2.3,2.25,2.36,-1.6+i*.2,-1.4+i*.2)
    for s in (-1,1):
        for z in (-1.32,1.32):
            x = s*1.94
            yield 'lacquer',block(x-.13,x+.13,2.36,5,z-.13,z+.13)
            for j in range(6):
                yield oval('gilt' if j%2 else color,[x,2.68+.39*j,z],[.27,.22,.27])
        for j in range(10):
            yield 'gilt',brace(s*(.63+.17*j),6.4+.31*j,-1.34,s*.17,.31)
    for j in range(11):
        w = 1.8-.055*j
        yield color if j%3 else 'gilt',block(-w,w,2.36+.24*j,2.6+.24*j,-1.09,1.09)
    yield 'lacquer',block(-2.22,2.22,5,5.25,-1.62,1.62)
    yield oval(color,[0,5.25,0],[1.89,1.76,1.53])
    yield oval('gilt',[0,6.34,-1.32],[.67,.67,.19])
    yield oval('sun',[0,6.34,-1.5],[.44,.44,.08])


def moving():
    for j,(x,_,z) in enumerate(SITES):
        yield from place(load(('ruby','jade','violet')[j%3]),x,z)
        yield from place(crew(True),x,z)


def members():
    yield 'court',block(-56,56,-.4,0,-32,23)
    yield from place(gate(),0,12)
    for s in (-1,1):
        yield from place(gallery(-16,16),s*36,12,scale=1.1)
        yield from place(gallery(-20,20),s*34,-12,1 if s<0 else 3)
        for i in range(8):
            x = s*(28+i*.46)
            for z in range(-31,7):
                yield 'stand',block(x-.23,x+.23,0,.28*(i+1),z,z+.99)
    for x in range(-28,29,8):
        for z in range(-31,4,2):
            yield 'sash',block(x-.06,x+.06,0,.012,z,z+1)
    yield from moving()
