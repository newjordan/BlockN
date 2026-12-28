"""python -m scripts.sencha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sencha import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hedge='315c38',tips='85a544',earth='84664f',leaf='69863a',vat='cc8742',hoop='412c27',
                  rocker='b34b21',fork='e2a558',stretcher='268588',drawpin='ffcb33',bamboo='edbd75',
                  paper='ffedc6',column='b7371c',track='602817',shutter='922f1a')
    path = OUT/'sencha.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.54,-1],[0,3,-15],104,None),
             ('interior',[.42,.43,-1],[0,2,0],11,None),
             ('section',[-1,0,0],[0,10,0],37,(0,0)),
             ('joinery',[.7,.64,-1],[0,2,0],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (roles=="board")&(y<1.3) | ((abs(x)<9)&(z>-3)&(z<7)&(tri[:,:,1].max(1)<5.5)&(y>1.2))
        if i==3:
            keep = (abs(x)<1.6)&(abs(z)<1)&np.isin(roles,['rocker','fork','drawpin','stretcher','track'])
            tri[roles=='drawpin',:,0] += .68
            tri[roles=='stretcher',:,1] += .55
            return keep
        return np.ones(len(tri),bool)
    compare('sencha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
