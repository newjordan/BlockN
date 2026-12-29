"""Akita Kantō — imagined lantern training palace, metres, Y up."""
import numpy as np
import trimesh
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock, brace


def ring(r, R, a, b):
    return trimesh.creation.revolve([(r,a),(R,a),(R,b),(r,b),(r,a)], sections=24)


def extension(height=16):
    """Hollow culms with turned rebates. Two stepped half-shells capture both lips."""
    if height <= 1:
        raise ValueError('short extension')
    for s,end in ((-1,7),(1,height)):
        profile = [(.12,0),(.22,0),(.22,.5),(.18,.5),(.18,.7),(.22,.7),
                   (.22,end),(.12,end),(.12,0)]
        m = trimesh.creation.revolve(profile,sections=24)
        yield 'root' if s<0 else 'tip',m.apply_transform(
            trimesh.transformations.rotation_matrix(-s*np.pi/2,[1,0,0]))
    for half in range(2):
        m = cut_stock(range(15),[-1,-.7,-.5,-.32,.32,.5,.7,1],[.18,.22,.33],
                      lambda i,j,k: (k or j in (1,5)) and 0<=i-2*(j==3)<12)
        i,_,r = m.vertices.T.copy()
        angle = (i+half*12)*np.pi/12
        m.vertices[:,0] = r*np.cos(angle)
        m.vertices[:,2] = -r*np.sin(angle)
        yield ('shell','lid')[half],m
    for h in (-.84,.76):
        yield 'binding',ring(.33,.37,h,h+.08).apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))


def standard(height,angle):
    if abs(angle)>.19:
        raise ValueError('outside practice arc')
    for s in (-1,1):
        z = .8*s
        yield 'bearing',ring(.27,.46,z-.2,z+.2)
        yield 'leg',block(-.34,.34,-1.7,-.45,z-.2,z+.2)
        yield 'foot',block(-1,1,-1.95,-1.7,z-.4,z+.4)
    yield 'axle',trimesh.creation.cylinder(.26,2.4,sections=24)
    turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    for role,m in extension(height):
        yield role,m.apply_translation([0,7,0]).apply_transform(turn)
    for j in range(9):
        y = height+6.8-1.36*j
        n = min(3,j+1)
        yield 'rod',block(-n*1.48,n*1.48,y,y+.1,-.09,.09).apply_transform(turn)
        for i in range(-n,n):
            x = (i+.5)*1.48
            for role,r,a,b in [('cord',.035,-.24,0),('cap',.36,-.32,-.24),
                               ('red' if j%3==1 else 'paper',.5,-1.15,-.32),
                               ('cap',.36,-1.23,-1.15)]:
                m = block(x-r,x+r,y+a,y+b,-r,r)
                if r==.5:
                    m.vertices[:,0] += .12*np.sign(m.vertices[:,0]-x)*(m.vertices[:,1]-y+.32)
                yield role,m.apply_transform(turn)


def gallery(h):
    for i in range(-8,9):
        z = i*4
        for s in (-1,1):
            x = s*2
            yield 'ishi',block(x-.6,x+.6,0,.6,z-.6,z+.6)
            yield 'hashira',block(x-.31,x+.31,.6,h,z-.31,z+.31)
            for role,m in mitesaki(0,h,2*s,s):
                yield role,m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0])).apply_translation([0,0,z])
            for d in (-1,1):
                m = brace(0,h-2,x,d*1.7,1.64)
                m.vertices[:,[0,2]] = m.vertices[:,[2,0]]
                m.invert()
                yield 'knee',m.apply_translation([0,0,z])
        yield 'nuki',block(-3,3,h-1.2,h-.84,z-.17,z+.17)
        yield 'beam',block(-4,4,h+1.8,h+2.12,z-.17,z+.17)
        yield 'king',block(-.19,.19,h+2.12,h+5.3,z-.19,z+.19)
    for x in (-2,2):
        yield "nuki",block(x-.18,x+.18,h-.36,h,-34,34)
    for k in range(18):
        yield "board",block(-2.7+.3*k,-2.405+.3*k,0,.26,-34,34)
    for x in (-3.6,3.6):
        yield 'plate',block(x-.18,x+.18,h+2.12,h+2.48,-34,34)
    yield from sori(4.5,35,4.4,3,h+2.32,8)
    yield 'ridge',block(-.23,.23,h+5.3,h+5.9,-30.8,30.8)


def members():
    for i in range(-4,4):
        for role,m in gallery(12-abs(i+.5)*1.6):
            yield role,m.apply_translation([(i+.5)*20,0,0])
    for i in range(-3,4):
        x = 20*i
        deck = 8-abs(i)*2
        for j in range(-4,5):
            z = j*7
            for dx in (-6,0,6):
                a = x+dx
                yield 'ishi',block(a-.65,a+.65,0,.45,z-.65,z+.65)
                yield 'post',block(a-.4,a+.4,.45,deck-.7,z-.4,z+.4)
                for s in (-1,1):
                    yield 'knee',brace(a,deck-1.55,z,1.3*s,.85)
            yield 'beam',block(x-8,x+8,deck-.7,deck-.23,z-.32,z+.32)
            for role,m in standard(21-abs(i)-abs(j),.045*i):
                yield role,m.apply_translation([x,deck+1.95,z])
        for k in range(50):
            a = x-8+.32*k
            yield 'board',block(a,a+.315,deck-.23,deck,-29,29)
        for k in range(deck*5):
            z = 29+.36*k
            yield 'tread',block(x-4,x+4,0,deck-.2*k,z,z+.36)
