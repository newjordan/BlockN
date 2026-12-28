"""python -m scripts.kofuku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kofuku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira='bb4219',paper='fff2c7',renji='a8381e',gold='ffc543',
                  lacquer='681a17',masu='fce8bc',hijiki='b83118',step='b3a894',
                  upper='e57032',lower='b64219',peg='ffcc55',tail='b64219',head='e57032',
                  light='ffd373',patina='367369',paving='cfb595',rail='d04c24')
    path = OUT/'kofuku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.67,.54,-1],[0,7,0],86,None),
             ('interior',[.29,.56,-1],[-28.5,3,0],13,None),
             ('section',[0,0,-1],[-25,10,0],36,(2,0)),
             ('joinery',[1,.72,-.45],[-25.05,10.65,-8.5],2.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<7.8)&(tri[:,:,2].max(1)>-3.3)&(x<-18)
        if i==3:
            keep = (x>-28.5)&(x+28.5<-z*np.tan(np.pi/8))&(z<-7)&np.isin(roles,['upper','lower','peg','head','tail'])
            tri[np.isin(roles,['upper','head']),:,1] += .32
            tri[roles=='peg',:,1] += .91
            return keep
        return np.ones(len(tri),bool)
    compare('kofuku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
