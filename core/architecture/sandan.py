"""Sandan: three switchback gate keeps on the mountain ascent. Y up, metres."""
import numpy as np
import trimesh
from . import kawamachi, suigun
from .kigumi import block, sori, wedged_bent
from .uto import bored


def drive():
    """Two keyed winding drums coupled by a cross-bored handspike shaft."""
    for x in (-3,3):
        for role,m in suigun.drum():
            yield role,m.apply_translation([x,0,0])
    # Alternate bores by a quarter turn, leaving a solid web between them.
    for s in (-1,1):
        a,b = sorted((0,s*1.3))
        shaft = bored(a/3,b/3,-.08,.08,-.24,.24,s*.2).apply_scale([3,3,1])
        spike = block(s*.6-.12,s*.6+.12,-.12,.12,-1.36,1.36)
        for role,m in [('coupler',shaft),('handspike',spike)]:
            if s>0:
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
            yield role,m


def comb(length, centers):
    """One continuous half-lapped bar, notches open on the +Z face."""
    # Stitch contiguous slices with a common mid-plane and omit internal caps.
    cuts = [0]+[c+d for c in centers for d in (-.12,.12)]+[length]
    pieces = []
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        for level in range(2-i%2):
            m = block(a,b,-.12,.12,.16*(level-1),.16*level)
            nx,_,nz = m.face_normals.T
            hidden = ((nx<0)&(i>0)&(level==0)) | ((nx>0)&(i<len(cuts)-2)&(level==0))
            if not i%2:
                hidden |= nz*(1-2*level)>0
            m.update_faces(~hidden)
            pieces.append(m)
    bar = trimesh.util.concatenate(pieces)
    bar.merge_vertices()
    return bar


def grille():
    rows = np.arange(7)*.6+.45
    cols = np.arange(17)*.5+.4
    rail = comb(8.8,cols)
    stile = comb(4.5,rows)
    stile.apply_transform(trimesh.transformations.rotation_matrix(np.pi,[1,1,0]))
    for y in rows:
        yield 'rail',rail.copy().apply_translation([-4.4,y,0])
    for x in cols-4.4:
        yield 'stile',stile.copy().apply_translation([x,0,0])


def mechanism(lift):
    if not 0 <= lift <= 4.4:
        raise ValueError('gate travel 0–4.4 m')
    for role,m in grille():
        if role=='stile':
            foot = m.vertices[:,1]<.01
            m.vertices[foot,1] = .2*m.vertices[foot,2]
        yield role,m.apply_translation([0,lift,0])
    for role,m in drive():
        yield role,m.apply_translation([0,10,.832])
    for s in (-1,1):
        x = s*3
        yield 'haul',block(x-.04,x+.04,lift+4.5,10,-.04,.04)
        for dx in (-1.45,1.45):
            yield 'strap',block(x+dx-.22,x+dx+.22,10.36,12,.61,1.05)
        for z in (-.38,.38):
            yield 'runner',block(s*4.36-.22,s*4.36+.22,0,9.3,z-.2,z+.2)
        yield 'backstop',block(*sorted((4.42*s,4.58*s)),0,9.3,-.18,.18)


def keep(lift):
    tilt = trimesh.transformations.rotation_matrix(np.arctan(.2),[1,0,0])
    for role,m in mechanism(lift):
        m.apply_transform(tilt)
        if role in ('runner','backstop','strap'):
            if role=='strap':
                m.vertices[m.vertices[:,1]>11,1] = 12
            else:
                m.vertices[m.vertices[:,1]<1,1] = 0
        yield role,m.apply_translation([0,0,-9])
    for s in (-1,1):
        for h in (2,5,8):
            yield 'anchor',block(*sorted((4.58*s,5*s)),h-.2,h+.2,-9+.2*h-.65,-7)
    for z in (-7,-2,2,6):
        for s in (-1,1):
            yield 'pier',block(*sorted((5*s,11*s)),0,12,z-1.15,z+1.15)
        yield 'summer',block(-11,11,12,12.7,z-1.15,z+1.65)
    for role,m in kawamachi.bridge_keep():
        if role not in ('pier','summer'):
            yield role,m.apply_translation([0,4,0])
    for s in (-1,1):
        # Flank watch houses over the two rampart shoulders.
        for z in range(-8,9,4):
            for role,m in wedged_bent(4,z,12,15):
                yield role,m.apply_translation([17*s,0,0])
        for dx in (-4,4):
            x = 17*s+dx
            yield 'keta',block(x-.2,x+.2,15,15.4,-8.2,8.2)
            for z in range(-8,8,4):
                yield 'plaster',block(x-.1,x+.1,12,13,z+.2,z+3.8)
                for j in range(12):
                    u = z+.3+j*.3
                    yield 'renji',block(x-.05,x+.05,13,15,u,u+.08)
        for z in (-8,8):
            yield 'plaster',block(17*s-3.8,17*s+3.8,12,13,z-.1,z+.1)
        for z in range(-8,9,2):
            yield "rafterseat",block(17*s-4.4,17*s+4.4,15.4,15.96,z-.11,z+.11)
        for role,m in sori(5.3,9.3,5,3,15.7):
            yield role,m.apply_translation([17*s,0,0])
        yield 'ridge',block(17*s-.3,17*s+.3,18.7,19.1,-4.3,4.3)
        for i in range(12):
            for j in range(6):
                yield 'ishi',block(*sorted(((11+j*2)*s,(13+j*2)*s)),i,i+1,-10,9)


def members():
    for i,lift in enumerate((4.4,2.1,0)):
        x,y,z = (-7 if i!=1 else 7),i*8,i*38-38
        yield 'terrace',block(-32,32,-3,y,z-12,z+12)
        for role,m in keep(lift):
            yield role,m.apply_translation([x,y,z])
        if i<2:
            for j in range(40):
                u = x*(1-(j+.5)/20)
                v = z+12+j*.35
                yield 'approach',block(u-6,u+6,-3,y+.2*(j+1),v,v+.35)
                for s in (-1,1):
                    yield 'curb',block(u+s*5.8-.2,u+s*5.8+.2,y+.2*(j+1),y+.2*(j+4),v,v+.35)
