"""Fez-inspired merchants' court with four high belvederes and cedar galleries."""
from math import cos, sin, pi, sqrt
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def bracket():
    """Shouldered cantilever; the inside face of its tapered cotter bears on the post."""
    yield 'post',cut_stock([-.36,-.18,.18,.36],[0,4,4.6,5],[-.36,.36],
                          lambda i,j,k: (i,j)!=(1,1))
    def bevel(m):
        v = m.vertices
        mask = v[:,2]==.59
        v[mask,2] += .16*(v[mask,1]-4.3)
        return m
    yield 'corbel',bevel(cut_stock([-.3,-.18,-.09,.09,.18,.3],[4,4.6],
                                  [-2.5,-.36,.36,.59,.96],
                                  lambda i,j,k: not k or (0<i<4 and (i,k)!=(2,2))))
    yield 'cotter',bevel(block(-.09,.09,3.75,4.8,.36,.59))
    for j in range(3):
        yield 'scroll',block(-.24,.24,3.4+.2*j,3.6+.2*j,-1-.59*j,-.36)
    yield 'plate',block(-1.75,1.75,4.6,4.84,-2.38,-1.92)


def star(x,h,z):
    for layer in range(2):
        for i in range(4):
            a = pi*(i/2+layer/4)
            m = block(-.265,.265,.22,.265,0,.05)
            u,v,_ = m.vertices.copy().T
            m.vertices[:,0] = x+u*cos(a)-v*sin(a)
            m.vertices[:,1] = h+u*sin(a)+v*cos(a)
            yield ('gold' if layer else 'jade'),m.apply_translation((0,0,z+.05*layer))


def wing():
    for floor in range(4):
        h = 5*floor
        for i in range(8):
            x = -12.25+3.5*i
            for role,m in bracket():
                yield role,m.apply_translation((x,h,15))
            yield 'post',block(x-.3,x+.3,h,h+4.6,21,21.6)
            yield 'joist',block(x-.18,x+.18,h+4.3,h+4.6,16,23)
            yield 'lintel',block(x-1.75,x+1.75,h+4.6,h+4.84,15.7,23)
            yield 'deck',block(x-1.75,x+1.75,h+4.84,h+5,12.5,14.64)
            yield 'deck',block(x-1.75,x+1.75,h+4.84,h+5,15.36,23)
            if floor or i not in (3,4):
                for s in (-1,1):
                    a = x+s*1.1
                    yield 'lime',block(a-.65,a+.65,h,h+4.6,22.55,23)
                yield 'lime',block(x-.45,x+.45,h+3,h+4.6,22.55,23)
                for j in range(6):
                    a = x-.45+.15*j
                    yield 'shutter',block(a,a+.145,h,h+3,22.68,22.88)
            if i==7:
                continue
            # Stepped arch spandrels, scribed to a semicircle.
            for j in range(20):
                a = -1.39+j*.139
                low = 2.46+sqrt(1.39**2-(abs(a+.0695)+.0695)**2+1e-12)
                yield 'arch',block(x+1.75+a,x+1.889+a,h+low,h+4,14.85,15.15)
            yield 'head',block(x+.36,x+3.14,h+4,h+4.6,14.85,15.15)
        if floor:
            for j in range(35):
                a = -14+.8*j
                yield 'spindle',block(a,a+.06,h,h+1.12,12.62,12.76)
                yield from star(a+.43,h+.56,12.64)
                for b in (.135,.935):
                    yield 'rail',block(a+.06,a+.8,h+b,h+b+.05,12.62,12.76)
            yield 'rail',block(-14,14,h+1.12,h+1.23,12.59,12.79)
    for i in range(28):
        x = -13.5+i
        yield "king",block(x-.12,x+.12,20,23.1,17.63,17.87)
        for a,b in ((12.25,17.75),(17.75,23.25)):
            yield slope("rafter",x-.12,x+.12,a,b,lambda x,z:23.1-.6*abs(z-17.75),.2)
    for j in range(44):
        z = 12.25+j*.25
        for i in range(56):
            x = -14+i*.5
            yield slope('tile' if (i+j)%4 else 'jade',x,x+.5,z,z+.25,
                        lambda x,z:23.3-.6*abs(z-17.75),.13)
    yield 'ridge',block(-14,14,23.37,23.65,17.55,17.95)


def tower():
    for j in range(5):
        h = 5*j
        for s in (-4,4):
            for t in (-4,4):
                yield 'post',block(s-.36,s+.36,h,h+4.5,t-.36,t+.36)
            yield 'beam',block(-4.5,4.5,h+4.5,h+4.8,s-.35,s+.35)
        yield 'board',block(-4.5,4.5,h+4.8,h+5,-4.5,4.5)
        for turn in range(4):
            for i in range(9):
                x = (i-4)*.8
                if j<4:
                    yield from place([('lime',block(x-.4,x+.4,h,h+4.8,4.36,4.5))],0,0,turn)
                else:
                    yield from place([('screen',block(x-.06,x+.06,h,h+4.8,4,4.12))],0,0,turn)
    for turn in range(4):
        for j in range(20):
            z = .15+j*.25
            for i in range(16):
                m = block(i/8-1,(i+1)/8-1,0,.15,z,z+.25)
                m.vertices[:,0] *= m.vertices[:,2]
                m.vertices[:,1] += 25+1.24*(5.15-m.vertices[:,2])
                yield from place([('tile' if i%3 else 'jade',m)],0,0,turn)
    yield 'gold',block(-.16,.16,31.18,33,-.16,.16)


def members():
    yield 'sand',block(-25,25,-.4,0,-25,25)
    for turn in range(4):
        yield from place(wing(),0,0,turn)
        yield from place(place(tower(),18.5,18.5),0,0,turn)
    for i in range(48):
        for j in range(48):
            x,z = i*.5-12,j*.5-12
            yield ('jade' if (i+j)%2 else 'lime'),block(x,x+.5,0,.04,z,z+.5)
