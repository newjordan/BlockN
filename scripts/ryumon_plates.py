"""python -m scripts.ryumon_plates [--reload]"""
import sys
import numpy as np
from core.architecture import ryumon
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pool='267983',stream='58bcdf',spray='acedef',foam='efffff',crag='535765',
                  left='b84728',right='b84728',blade='d58b48',oakkey='ffcc33',web='90351f',
                  hashira='ae3525',igusa='e3c585',heri='575337',cushion='393248',jade='50ae82',
                  bronze='bd7e38',gold='ffbf34',indigo='344269',landing='c18a58',transom='af552e')
    path = OUT/'ryumon.glb'
    if '--reload' not in sys.argv:
        export(path,ryumon.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.41,-1],[0,30,0],139,None),
             ('interior',[.38,.62,-1],[0,49,22],61,(2,10)),
             ('section',[-1,0,0],[0,48,22],46,(0,-.05)),
             ('joinery',[1,.48,-.75],[0,44.9,9],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y>46)&(y<55)&~np.isin(roles,['plaster','indigo','batten','renji','jade','scale','gold','eye'])
        if i==2:
            return (tri[:,:,0].min(1)<6)&(tri[:,:,0].max(1)>-1)&(z>5)&(y>25)
        if i==3:
            keep = (abs(x)<1.1)&(tri[:,:,2].min(1)<10)&(tri[:,:,1].max(1)>42)&np.isin(roles,['left','right','blade','oakkey'])
            for role,dx in [('left',.38),('right',-.38),("oakkey",.35)]:
                tri[roles==role, :,0] += dx
            tri[roles=="oakkey", :,1] += 1.06
            return keep
        return np.ones(len(tri),bool)
    compare('ryumon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
