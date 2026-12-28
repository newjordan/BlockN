"""python -m scripts.shibata_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shibata import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(through='277478',spur='cd7736',tusk='ffc037',strut='a65a2a',
                  knee='d9954f',valley='ae6534',jack='dd9347',barge='fff4dd')
    path = OUT/'shibata.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.47,1],[0,10,0],43,None),
             ('interior',[.6,.68,1],[0,17,0],19,None),
             ('section',[0,0,-1],[0,12,0],34,(2,-.1)),
             ('joinery',[.59,.73,-1],[0,22.3,-1],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y>11)&(abs(x)<7)&(abs(z)<5)&~np.isin(roles,['kawara','fascia','barge','shachi','ridge','gable','rafter','jack','valley'])&((tri[:,:,2].max(1)<2.7)|np.isin(roles,['board','tread','string','landing','spur','strut','tie','knee']))
        if i==3:
            keep = np.isin(roles,['through','spur','tusk'])
            tri[roles=='tusk'] += [1.07,0,-.35]
            tri[roles=='spur'] += [0,.91,.31]
            return keep
        return np.ones(len(tri),bool)
    compare('shibata',tri,rgb,views,filters)


if __name__=='__main__':
    main()
