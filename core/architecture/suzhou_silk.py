"""Speculative Jiangnan silk exchange. Y up, looms astride the east-west canal."""
import numpy as np
import trimesh
from .kigumi import block
from .woolhall import cut_stock
from .hardanger_opera import bearing


def turned(x,z,r,bore=None):
    m = (trimesh.creation.annulus(bore,r,height=.1) if bore else
         trimesh.creation.cylinder(r,height=.1))
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    return m.apply_translation([x,0,z])


def rocker():
    """Two foot rails share one spindle. Vertical pins lock both through arms."""
    xs = [x+d for x in (-.8,.8) for d in (-.08,-.024,.024,.08)]
    yield 'shaft',cut_stock([-1,*xs,1],[-.18,-.07,.07,.18],[-.18,-.024,.024,.18],
                            lambda i,j,k:not (i in (2,6) and k==1 or j==1 and i not in (0,4,8)))
    for s in (-1,1):
        x = .8*s
        arm = cut_stock([-.08,-.024,.024,.08],[-.07,.07],[-1.4,-.024,.024,1.4],
                        lambda i,j,k:i!=1 or k!=1)
        yield 'arm',arm.apply_translation([x,0,0])
        yield 'peg',block(x-.024,x+.024,-.24,.24,-.024,.024)
        yield 'journal',turned(1.05*s,0,.117)
        for z in (-.58,.58):
            yield 'wrist',turned(.67*s,z,.045)
        yield 'treadle',block(-.9,.9,.07,.15,s*1.2-.17,s*1.2+.17)


def loom():
    yield from rocker()
    for s in (-1,1):
        z = .58*s
        yield 'lower' if s<0 else 'upper',block(-.72,.72,.12,.21,z-.055,z+.055)
        for d in (-1,1):
            x = .67*d
            eye = turned(x,z,.11,.047)
            p = eye.vertices[:,1:]
            outer = np.linalg.norm(p-[0,z],axis=1)>.09
            p[outer] = (p[outer]-[0,z])*(.12/np.abs(p[outer]-[0,z]).max(1)[:,None])+[0,z]
            yield 'eye',eye
            yield 'stile',block(x-.05,x+.05,.21,2.32,z-.05,z+.05)
        yield 'cap',block(-.72,.72,2.32,2.43,z-.055,z+.055)
        for j in range(27):
            x = (j-13)*.044+.011*s
            yield 'silk' if s<0 else 'jade',block(x-.007,x+.007,.21,2.32,z-.008,z+.008)
    for s in (-1,1):
        x = 1.05*s
        ring = bearing().apply_scale([.1,.3,.3])
        yield 'bearing',ring.apply_translation([x,0,0])
        yield 'bench',block(x-.13,x+.13,-.62,-.24,-1.5,1.5)


def hall(n,h):
    end = 6*n
    for x in range(-8,9,2):
        yield 'span',block(x-.32,x+.32,3,4,-end,end)
        for s in (-1,1):
            yield 'pile',block(x-.44,x+.44,-1,3,s*7-.45,s*7+.45)
    for j in range(-4*end,4*end):
        yield 'floor',block(-9,9,4,4.2,j/4,j/4+.249)
    for z in range(-end,end+1,6):
        for s in (-1,1):
            x = 7*s
            yield 'column',block(x-.36,x+.36,4.2,h,z-.36,z+.36)
            for k in range(3):
                y = h+.6*k
                w = .86+.52*k
                for d in ([0] if not k else [-w+.72,w-.72]):
                    yield 'dou',block(x+d-.25,x+d+.25,y,y+.2,z-.25,z+.25)
                    yield 'gong',block(x+d-.18,x+d+.18,y+.2,y+.4,z-w,z+w)
                yield 'jade',block(x-w,x+w,y+.4,y+.6,z-.2,z+.2)
        yield 'tie',block(-9,9,h+1.8,h+2.2,z-.2,z+.2)
        yield 'king',block(-.21,.21,h+2.2,h+7.85,z-.21,z+.21)
    for s in (-1,1):
        yield 'plate',block(7*s-.23,7*s+.23,h+2.2,h+2.644,-end-1,end+1)
        for j in range(-end-2,end+2):
            for k in range(22):
                a,b = sorted((s*k/2,s*(k+1)/2))
                tile = block(a,b,0,.27,j,j+.998)
                x,y,z = tile.vertices.T
                y += h+2+(11-abs(x))**2*6/121+2.3*(abs(z)/(end+2))**8*(abs(x)/11)**3
                yield 'ink' if k%2 else 'tile',tile
        for j in range(21):
            yield 'crest',block(-.24,.24,h+8.27+j*j*.006,h+8.61+j*j*.006,
                                s*(end+2+j*.1)-.06,s*(end+2+j*.1)+.06)
    yield 'ridge',block(-.24,.24,h+8.27,h+8.61,-end-2,end+2)
    for s in (-1,1):
        for j in range(-end,end):
            x = 7.5*s
            yield "gong",block(x-.1,x+.1,4.2,5.55,j-.07,j+.07)
        yield "dou",block(x-.13,x+.13,5.55,5.72,-end,end)
        for j in range(-end,end+1):
            for k in range(11):
                a,b = sorted((s*k,s*(k+1)))
                rib = block(a,b,-.15,0,j-.09,j+.09)
                u,v,w = rib.vertices.T
                v += h+2+(11-abs(u))**2*6/121+2.3*(abs(w)/(end+2))**8*(abs(u)/11)**3
                yield "rafter",rib
    for z in range(-end+6,end,6):
        for x in (-4,0,4):
            for role,m in loom():
                yield role,m.apply_translation([x,4.82,z])


def members():
    yield 'canal',block(-67,67,-1,0,-7,7)
    for s in (-1,1):
        a,b = sorted([7*s,38*s])
        yield 'bank',block(-64,64,-1,3,a,b)
    for i in range(-2,3):
        for role,m in hall(5-abs(i),17-3*abs(i)):
            yield role,m.apply_translation([24*i,0,0])
