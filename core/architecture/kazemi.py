"""Kazemi — mountain wind castle. Sixty independently removable storm leaves, Y up."""
from functools import lru_cache
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from . import tenshukaku
from .garan import place, slope
from .kigumi import block


def horizontal(profile, thickness):
    m = extrude_profile(profile, thickness)
    m.vertices[:] = m.vertices[:, [0,2,1]]*[1,-1,1]
    return m


@lru_cache(None)
def bearing():
    # Split on the journal diameter. Each cheek captures two flared half keys.
    arc = [(.103*np.cos(t), .103*np.sin(t)) for t in np.linspace(np.pi,0,17)]
    seam = [(-.44,0),(-.31,0),(-.35,.14),(-.21,.14),(-.25,0), *arc,
            (.25,0),(.21,.14),(.35,.14),(.31,0),(.44,0)]
    cheek = horizontal([*seam,(.44,.24),(-.44,.24)], .24)
    bow = horizontal([(-.07,-.14),(.07,-.14),(.03,0),(.07,.14),(-.07,.14),(-.03,0)], .24)
    return cheek,bow


def shutter(angle):
    if not -90 <= angle <= 90:
        raise ValueError('shutter travel in degrees')
    cheek,bow = bearing()
    for y in (.32,3.68):
        for s in (-1,1):
            yield 'socket',cheek.copy().apply_scale([s,1,s]).apply_translation([0,y,0])
            yield 'butterfly',bow.copy().apply_translation([s*.28,y,0])
        journal = trimesh.creation.cylinder(.1,.24,sections=32)
        journal.vertices[:] = journal.vertices[:,[0,2,1]]*[1,-1,1]+[0,y,0]
        yield 'journal',journal
    rotate = trimesh.transformations.rotation_matrix(np.radians(angle),[0,1,0])
    yield 'stile',block(-.12,.12,.44,3.56,-.12,.12).apply_transform(rotate)
    for s in (-1,1):
        a,b = sorted((s*.12,s*.88))
        for i in range(8):
            yield 'cedar',block(a,b,.44+i*.39,.83+i*.39,-.045,.045).apply_transform(rotate)
        for y in (.54,1.92,3.32):
            yield 'batten',block(a,b,y,y+.14,-.115,-.045).apply_transform(rotate)


def crossing(angle):
    for i in range(240):
        yield 'walk',block(-30+i/4,-29.75+i/4,-.16,0,-3.6,3.6)
    for i in range(11):
        x = -30+6*i
        yield 'transom',block(x-.24,x+.24,-1.2,-.7,-3.7,3.7)
        for z in (-3,3):
            yield 'shoe',block(x-.6,x+.6,-19,-18,z-.6,z+.6)
            yield 'mast',block(x-.32,x+.32,-18,-1.2,z-.32,z+.32)
            yield 'portal',block(x-.18,x+.18,0,3.8,z-.18,z+.18)
        for h in (-18,-12.4,-6.8):
            yield 'rung',block(x-.24,x+.24,h,h+.4,-2.68,2.68)
            yield slope('windbrace',x-.18,x+.18,-2.68,2.68,
                        lambda u,v: h+.4+4.72*(.5+(-1)**i*v/5.36),.48)
            if i<10:
                for z in (-3,3):
                    yield 'girt',block(x+.32,x+5.68,h,h+.4,z-.24,z+.24)
                    yield slope('windbrace',x+.32,x+5.68,z-.18,z+.18,
                                lambda u,v: h+.4+4.72*(.5+(-1)**i*(u-x-3)/5.36),.48)
    yield 'stringer',block(-30,30,-.7,-.16,-.24,.24)
    for s in (-1,1):
        z = 3*s
        yield 'stringer',block(-30,30,-.7,-.16,z-.24,z+.24)
        yield 'lintel',block(-30.18,30.18,3.8,4.16,z-.3,z+.3)
        for x in range(-27,28,6):
            yield 'track',block(x-2.82,x+2.82,0,.2,z-.28,z+.28)
            for dx in (-1.84,0,1.84):
                yield from place(shutter(s*angle),x+dx,z)
        for j in range(12):
            a,b = sorted((s*j*.375,s*(j+1)*.375))
            def curve(u,v):
                return 4.34+2*((1-abs(v)/4.5)**2-1/9)
            for i in range(120):
                x = -30+i*.5
                yield slope('kawara',x,x+.5,a,b,curve,.14)
                yield slope('rafter',x+.16,x+.34,a,b,lambda u,v:curve(u,v)-.18,.18)
    yield 'ridge',block(-30,30,6.26,6.54,-.22,.22)


def members(angle=48):
    yield 'ravine',block(-31,31,-20,-19,-18,18)
    for s in (-1,1):
        for j in range(10):
            a,b = sorted((s*(30.6),s*(62+j*.35)))
            yield 'crag',block(a,b,-1.2-(j+1)*1.78,-1.2-j*1.78,-18,18)
        a,b = sorted((s*30.24,s*62))
        yield 'terrace',block(a,b,-1.2,0,-18,18)
        yield from place(tenshukaku.members(),s*46.161111111111,0,2+s)
    yield from crossing(angle)
