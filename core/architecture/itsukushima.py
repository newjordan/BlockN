"""Tidal nagare-zukuri sanctuary, open sea galleries and a six-legged torii.
Metres, Y up, deck datum zero. Water is a thin removable tide indicator.
"""
import numpy as np

from . import build, torii
from .garan import gallery, place, slope
from .kigumi import block, wedged_bent
from .schema import BuildRequest


def platform(left, right, z):
    """One four-metre strip; butt joints of the runners share a cap."""
    for x in range(left, right+1, 4):
        # Pull terminal bents inboard so neighbouring strips can butt together.
        u = min(right-.4, max(left+.4, x))
        for role, m in place(wedged_bent(1.4, 0, -4, -.88), u, z, 1):
            yield 'pile' if role == 'hashira' else role, m
        yield 'capbeam', block(u-.26,u+.26,-.88,-.54,z-2,z+2)
    for x in range(left,right,4):
        for offset in (-1.65,-.55,.55,1.65):
            c = z+offset
            yield 'runner', block(x,x+4,-.54,-.14,c-.12,c+.12)
        for i in range(16):
            a = x+i*.25
            yield 'deck', block(a,a+.25,-.14,0,z-2,z+2)


def fence(length):
    for i in range(length//2+1):
        x = .1+i*(length-.2)*2/length
        yield 'newel', block(x-.09,x+.09,0,1,-.09,.09)
        if i:
            for y in (.26,.66):
                yield 'rail', block(x-2+.4/length+.09,x-.09,y,y+.09,-.06,.06)
    yield 'handrail', block(0,length,1,1.14,-.1,.1)


def precinct():
    for z in range(-8,9,4):
        yield from platform(-16,16,z)
    for x in (-2,2):
        yield from place(platform(-30,-10,0), x, 0, 1)
    for side in (-1,1):
        c = side*34
        yield from platform(c-18,c+18,0)
        for role,m in place(gallery(-16,16),c,0):
            if role not in ('plaster','sill'):
                yield role,m
        for z in (-1.9,1.9):
            yield from place(fence(36),c-18,z)
        yield from place(fence(20),3.8*side,-30,1)
        yield from place(fence(12),4 if side>0 else -16,-9.8)
        for z in (-9.6,2):
            yield from place(fence(8),15.8*side,z,1)
    yield from place(fence(32),-16,9.8)


def sanctuary():
    """Long front skirt, short rear pitch. Each purlin has six supports."""
    axes = (-12, -8, -4, 4, 8, 12)
    for x in axes:
        yield from place(wedged_bent(4,0,0,6),x,2,1)
        yield 'beam', block(x-.22,x+.22,6,6.4,-2.4,6.4)
        for z in (-2,6):
            if x in (-4, 12):
                continue
            yield 'sill', block(x+.2,x+3.8,0,.38,z-.12,z+.12)
            yield 'lintel', block(x+.2,x+3.8,4.8,5.12,z-.12,z+.12)
            for j in range(24):
                a = x+.23+j*.15
                yield 'lattice', block(a,a+.09,.38,4.8,z-.07,z+.07)
    for side in (-1,1):
        for j in range(19):
            z = -1.8+j*.4
            if j < 8:  # Open side doors to both galleries.
                continue
            yield 'panel', block(side*12-.08,side*12+.08,0,5.2,z,z+.4)
    for j in range(19):
        a = -3.8+j*.4
        yield "panel", block(a,a+.4,0,5.2,5.92,6.08)
    yield 'dais', block(-5,5,0,.65,2,5)
    for x in (-3,0,3):
        yield 'altar', block(x-1,x+1,.65,1.98,3,4.5)
        yield 'gilt', block(x-1.2,x+1.2,1.98,2.12,2.8,4.7)

    def line(x,z):
        return 11.8-np.where(z<3, .52*(3-z)-.012*(3-z)**2, .8*(z-3))

    for z in (-2,0,3,6):
        h = line(0,z)
        for x in axes:
            yield 'strut', block(x-.16,x+.16,6.4,h-.36,z-.16,z+.16)
        yield 'purlin', block(-14,14,h-.36,h,z-.16,z+.16)
    # Outer eave carried by the open worship porch.
    h = line(0,-6)
    for x in axes:
        yield 'porch', block(x-.2,x+.2,0,h-.36,-6.2,-5.8)
    yield 'purlin', block(-14,14,h-.36,h,-6.16,-5.84)
    for i in range(56):
        a = -14+i*.5
        for j in range(32):
            z = -8+j*.5
            yield slope('taruki',a+.16,a+.34,z,z+.5,line,.24)
            yield slope('bark',a,a+.5,z,z+.5,lambda u,v:line(u,v)+.24,.18)
    yield 'ridge', block(-14.3,14.3,12.22,12.8,2.74,3.26)
    for x in range(-10,11,2):
        yield 'katsuogi', block(x-.21,x+.21,12.8,13.22,1.8,4.2)
    for x in (-13,13):
        for s in (-1,1):
            a = x+s*.14
            blade = block(a-.14,a+.14,12.8,15.6,2.85,3.15)
            blade.vertices[:,2] += s*(blade.vertices[:,1]-12.8)*.74
            yield 'chigi', blade


def offshore():
    result = build(BuildRequest(product=torii.PRODUCT, width=7.5,height=6,depth=1,
                                seed=23, parameters={'cap-sweep':'deep-sweep'}))
    roles = {p.id:p.role for p in result.document.placements}
    for part in result.scene.blocks:
        m = part.mesh.copy()
        m.vertices[:] = m.vertices*3+[0,-4,-44]
        yield roles[part.parameters['primitive_id']],m
    for x in (-7.6,7.6):
        for z in (-48,-40):
            yield 'plinth', block(x-.8,x+.8,-4,-3.46,z-.8,z+.8)
            yield 'outrigger', block(x-.48,x+.48,-3.46,4,z-.48,z+.48)
        # Split cheeks clasp the raking trunk at mid-height.
        for s in (-1,1):
            a = x+s*.85
            yield 'brace', block(a-.12,a+.12,4.36,4.94,-49,-39)
        for z in (-48,-40):
            yield 'yoke', block(x-1.2,x+1.2,4,4.36,z-.22,z+.22)


def members():
    yield 'bed', block(-60,60,-4.4,-4,-56,20)
    yield 'water', block(-60,60,-2.1,-2,-56,20)
    yield from precinct()
    yield from sanctuary()
    yield from offshore()
