"""Ōtsu-inspired karakuri court. Seven double-eaved houses, three puppet
bascules apiece. External lines keep the dancers upright. Metres, Y up.
"""
import numpy as np
from .dalarna_resning import spindle
from .woolhall import cut_stock
from .kigumi import block, solid, sori, mitesaki, _U, _V, _W
from .chichibu import roundwood


def lock():
    """Right axle end. Shoulder bears on the cheek; drive key down from above."""
    def taper(m):
        x,y,_ = m.vertices.T
        edge = np.isclose(x,2.1)
        x[edge] += .1*y[edge]
        return m
    yield 'tang',taper(cut_stock([1.4,1.9,2.1,2.32],[-.18,.18],[-.18,-.09,.09,.18],
                                lambda i,j,k:(i,k)!=(1,1)))
    yield 'cheek',cut_stock([1.4,1.9],[-.8,-.18,.18,.56],[-.48,-.18,.18,.48],
                            lambda i,j,k:(j,k)!=(1,1))
    yield 'kusabi',taper(cut_stock([1.9,2.1],[-.52,-.18,.18,.61],[-.09,.09],lambda *_:True))


def bridge(silk):
    yield 'axle',spindle(.29,-1.4,1.4)
    for side in (-1,1):
        for role,m in lock():
            yield role,m.apply_scale([side,1,1])
        x = 1.65*side
        yield 'bearer',block(x-.25,x+.25,-1.24,-.8,-.48,3)
    yield 'knuckle',spindle(.48,-1.32,1.32,.30)
    for x in (-1,1):
        yield 'arm',block(x-.22,x+.22,-.16,.16,-8,-.45)
        yield 'socket',spindle(.29,x-.22,x+.22,.16).apply_translation([0,0,-8.26])
        for i in range(13):
            z = -.8-i*.55
            yield 'pale',block(x-.05,x+.05,.32,1,z-.05,z+.05)
        yield 'rail',block(x-.09,x+.09,1,1.13,-7.6,-.7)
    for i in range(30):
        yield 'tread',block(-1.26,1.26,.16,.32,-.74-i*.24,-.506-i*.24)
    yield 'wrist',spindle(.15,-1.28,1.28).apply_translation([0,0,-8.26])
    yield 'obi',block(-.56,.56,.15,.35,-8.63,-7.89)
    for j in range(16):
        t = (j+_U)*np.pi/8
        r = .48-.29*_V+.07*_W
        yield silk if j%4 else 'gold',solid(np.column_stack((r*np.sin(t),.35+1.5*_V,-8.26+r*np.cos(t))))
    yield 'mask',roundwood(.32,.62,0,1.85,-8.26)
    yield 'hat',roundwood(.65,.14,0,2.47,-8.26)
    yield 'hat',roundwood(.23,.56,0,2.61,-8.26)
    for s in (-1,1):
        yield silk,block(*sorted([s*.25,s*.94]),1,1.79,-8.44,-8.08)
        yield 'eye',block(s*.13-.04,s*.13+.04,2.19,2.26,-8.59,-8.54)
    yield 'mouth',block(-.08,.08,2,2.06,-8.59,-8.57)


def house(h,silk):
    for x in (-6,0,6):
        for role,m in bridge(silk):
            yield role,m.apply_translation([x,h,-10])
    for z in (-8,-4,0,4,8):
        yield 'tie',block(-10,10,h-1.78,h-1.24,z-.27,z+.27)
        for x in (-9,-3,3,9):
            yield 'ishi',block(x-.58,x+.58,0,.52,z-.58,z+.58)
            yield 'mast',block(x-.35,x+.35,.52,h-1.78,z-.35,z+.35)
    for i in range(72):
        z = -9+i/4
        yield 'board',block(-10,10,h-1.24,h-1,z,z+.248)
    for x in range(-9,10,3):
        yield 'joist',block(x-.16,x+.16,h-1,h+.16,-9,9)
    for j in range(72):
        yield 'board',block(-10,10,h+.16,h+.32,j/4-9,j/4-8.752)
    for level,(a,b,y,rise,run) in enumerate([(9,8,h+.32,3,5),(6,5,h+11.32,6,6.95)]):
        for z in (-b,b):
            s = np.sign(z)
            for x in np.linspace(-a,a,7):
                yield 'pillar',block(x-.23,x+.23,y,y+6,z-.23,z+.23)
                yield from mitesaki(x,y+6,z,s)
            yield 'keta',block(-a-2,a+2,y+7.8,y+8,z+s*1.2-.24,z+s*1.2+.24)
            for j in range(36):
                x = a*((j+.5)/18-1)
                low = y+4.8-.47*np.cos(3*np.pi*x/a)
                yield silk,block(x-a/37,x+a/37,low,y+6,z-.07,z+.07)
                yield 'gold',block(x-a/37,x+a/37,low-.08,low,z-.08,z+.08)
                if j%3==1:
                    yield 'cord',block(x-.04,x+.04,y+3.6,y+6,z+s*.5-.04,z+s*.5+.04)
                    yield 'lamp',roundwood(.31,.94,x,y+2.66,z+s*.5)
        for x in (-a,a):
            yield 'beam',block(x-.25,x+.25,y+5.54,y+6,-b,b)
            for z in np.linspace(-b,b,9)[1:-1]:
                yield 'pillar',block(x-.22,x+.22,y,y+5.54,z-.22,z+.22)
            for j in range(64):
                z = b*(j/32-1)
                yield 'renji',block(x-.07,x+.07,y,y+4,z,z+.08)
        yield from sori(a+2,b+2,run,rise,y+8,rows=8)
        if not level:
            for x in (-6,-2,2,6):
                yield 'heart',block(x-.3,x+.3,y,y+10.5,-.3,.3)
                yield 'summer',block(x-.3,x+.3,y+10.5,y+10.8,-5.4,5.4)
            yield 'loft',block(-6.4,6.4,y+10.8,y+11,-5.4,5.4)
        else:
            yield 'ridge',block(-1.7,1.7,y+14,y+14.58,-.25,.25)
            for x in (-1.3,1.3):
                yield 'gold',roundwood(.24,1.44,x,y+14.58,0)


def members():
    yield 'court',block(-95,95,-.6,0,-43,16)
    for j in range(-3,4):
        for role,m in house(19-4*abs(j),('indigo','lip','jade')[j%3]):
            yield role,m.apply_translation([26*j,0,-7*abs(j)])
