"""python -m scripts.takijo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takijo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cliff='736d66',headland='718270',pool='246582',spring='4ec7cf',stream='39acbe',
                  rapid='caf8ff',rail='cc3521',pendant='b74120',sleeve='ae5321',neck='eeb15c',
                  pin='ffbc16',cotter='ffbc16',tusk='e29444',step='d69f60',pier='943b20')
    path = OUT/'takijo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.51,-1],[0,16,6],120,None),
             ('interior',[-.32,.38,-1],[0,9,-3],19,(2,-10)),
             ('section',[-1,0,0],[0,21,6],80,(0,0)),
             ('joinery',[.8,.48,-1],[5,-.76,-24],3.35,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==2:
            return (x<10)|(x>=28)|(roles=="cliff")
        if i==3:
            keep = (x>0)&(z<-23)&np.isin(roles,['beam','pendant','cotter','tusk'])
            tri[roles=='cotter',:,2] -= .82
            tri[roles=='pendant',:,0] += .94
            return keep
        return np.ones(len(tri),bool)
    compare('takijo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
