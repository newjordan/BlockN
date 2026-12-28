"""python -m scripts.kumasi_sun_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kumasi_sun import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ruby='ce3022',jade='148880',ochre='ea8033',ink='392337',gold='ffd04c',
                  fringe='ad2614',shaft='73321b',band='ffa637',bronze='ad5418',
                  crown='69331c',runner='368e86',fork='bc5526',tongue='cf7338',
                  pin='ffbc23',head='ffdf61',strut='cf7b31',strutEye='ce843c',
                  blade='863f23',bladeEye='90472a',tip='a54c23',seat='843724')
    path = OUT/'kumasi_sun.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.68,-1],[0,10,0],99,None),
             ('interior',[.48,-.44,-1],[0,25,0],20,None),
             ('section',[0,0,-1],[0,15,0],95,None),
             ('joinery',[.64,.46,-1],[.88,25,0],1.85,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9.2)&(z<9.2)&(((z>-.21)&(y>12))|(roles=='shaft')&(abs(z)<1))
        if i==2:
            keep = (tri[:,:,2].max(1)>-.25)&(tri[:,:,2].min(1)<9.1)
            tri[:,:,2] = np.clip(tri[:,:,2],-.25,9.1)
            return keep
        if i==3:
            tri[:] = stock
            keep = (y>24.5)&(y<26.2)&(np.abs(tri[:,:,2]).max(1)<.245)&(tri[:,:,0].min(1)>.39)&(x<5)
            keep &= np.isin(roles,['runner','fork','pin','head','strutEye','strut'])
            tri[(roles=='head')&(z<0),:,2] -= .68
            tri[(roles=='fork')&(z<0),:,2] -= .32
            tri[roles=='pin',:,2] -= .53
            return keep
        return np.ones(len(tri),bool)
    compare('kumasi_sun',tri,rgb,views,filters)


if __name__=='__main__':
    main()
