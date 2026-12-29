"""Gion Ōgi — imagined Kyoto dance amphitheatre. Metres, Y up."""
import numpy as np
from .chichibu import roundwood
from .garan import place
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock


TOP = 9 + 17*.3


def keeper():
    """Twin opposed wedges trap a square-mortised thrust board above the journal."""
    def taper(m):
        x,y,z = m.vertices.T
        mask = np.isclose(y,.48)
        y[mask] += x[mask]*np.sign(z[mask])*.06
        return m
    yield 'tenon',taper(cut_stock([-.4,.4],[0,.3,.48,.7],[-.4,-.26,-.1,.1,.26,.4],
                                  lambda i,j,k:j!=1 or k%2==0))
    yield 'cap',cut_stock([-.94,-.4,.4,.94],[0,.3],[-.94,-.4,.4,.94],
                          lambda i,j,k:i!=1 or k!=1)
    for s in (-1,1):
        yield 'keeper',taper(block(-1.16,1.16,.3,.48,s*.18-.08,s*.18+.08))


def radial(parts,degrees):
    a = np.radians(degrees)
    c,s = np.cos(a),np.sin(a)
    for r,m in parts:
        m.vertices[:,[0,2]] = m.vertices[:,[0,2]] @ [[c,-s],[s,c]]
        yield r,m


def sector(inner,outer,y,h,angle):
    m = block(-1,1,y,y+h,-outer,-inner)
    m.vertices[:,0] *= -m.vertices[:,2]*np.tan(np.radians(angle/2))
    return m


def leaf(i):
    y = 9+.3*(i+8)
    eye = roundwood(.88,.24,0,y,0,.61)
    v = eye.vertices
    mask = np.hypot(v[:,0],v[:,2])>.8
    v[mask,::2] *= .88/np.abs(v[mask,::2]).max(1)[:,None]
    yield 'eye',eye
    yield 'rib',block(-.14,.14,y,y+.17,-18,-.88)
    for j in range(24):
        d = 6+j*.5
        color = 'gilt' if j in (0,1,19,23) else ('carmine' if i%2 else 'silk')
        yield color,sector(d,d+.5,y+.17,.065,9.3)
        for s in (-1,1):
            m = sector(d,d+.065,y+.09,.08,9.3)
            m.vertices[s*m.vertices[:,0]<0,0] = s*.14
            yield 'batten',m


def fan():
    yield 'mast',roundwood(.97,8.76,0,0,0)
    yield 'bearing',roundwood(1.24,.24,0,8.76,0)
    yield 'journal',roundwood(.6,TOP-9,0,9,0)
    for i in range(-8,9):
        yield from radial(leaf(i),9*i)
        yield 'washer',roundwood(.82,.06,0,9.24+.3*(8+i),0,.61)
    for r,m in keeper():
        yield r,m.apply_translation([0,TOP,0])


def box_gallery(a,b,levels):
    for k in range(levels):
        base = 7*k
        xs = range(2-a,a-1,4)
        for side in (-1,1):
            z = (b-2)*side
            for x in xs:
                yield 'pillar',roundwood(.31,5.2,x,base,z)
                yield from mitesaki(x,base+5.2,z,side)
                yield 'lamp',roundwood(.34,1.1,x,base+4.1,z+side)
                yield 'cord',roundwood(.035,.28,x,base+5.2,z+side)
            yield 'purlin',block(1-a,a-1,base+6.7,base+7,z-.26,z+.26)
            yield 'nuki',block(1-a,a-1,base+4.75,base+5.1,z-.15,z+.15)
            yield 'rail',block(1-a,a-1,base+1.9,base+2.1,z-.1,z+.1)
            for x in np.arange(2-a,a-2,.25):
                yield 'renji',block(x,x+.055,base+.8,base+1.9,z-.055,z+.055)
        for x in xs:
            yield 'summer',block(x-.19,x+.19,base+6.4,base+6.7,2-b,b-2)
            if k==levels-1 and abs(x)<=a-b:
                yield 'king',block(x-.17,x+.17,base+6.7,base+10.9,-.17,.17)
            yield 'tie',block(x-.2,x+.2,base+.35,base+.62,1-b,b-1)
        for x in np.arange(1-a,a-1,.25):
            yield 'board',block(x,x+.249,base+.62,base+.8,1-b,b-1)
        run = b-.2 if k==levels-1 else 2
        yield from sori(a,b,run,4 if k==levels-1 else 1.6,base+7,rows=12)
        if k==levels-1:
            yield 'ridge',block(run-a,a-run,base+10.9,base+11.7,-.32,.32)
        else:
            for s in (-1,1):
                yield 'carrier',block(1-a,a-1,base+6.7,base+7,s*(b-4)-.32,s*(b-4)+.32)
            a,b = a-2,b-2


def members():
    yield from fan()
    yield from place(box_gallery(30,10,3),0,12)
    for s in (-1,1):
        yield from place(box_gallery(18,6,2),26*s,-16,1)
    for j in range(-18,19):
        for r in range(2,17,2):
            yield from radial([('stage',sector(r,r+2,0,1.55,4))],4*j)
    for j in range(-6,7):
        for k in range(12):
            r,y = 19+k,1+.31*k
            yield from radial([('riser',sector(r,r+1,0,y,6)),
                               ('seat',sector(r+.32,r+.81,y,.4,5.45))],6*j)
