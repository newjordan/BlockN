"""python -m scripts.ujicha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ujicha import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='939461',leaf='73933c',tray='d39851',louvre='ab6738',vent='d9ac69',
                  disc='d3974b',band='88452c',journal='b85024',cotter='faad25',head='bf5932',
                  washer='31837d',landing='c18a58',post='5c3324')
    path = OUT/'ujicha.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.75,.62,-1],[0,9,24],79,None),
             ('interior',[.54,.49,-1],[0,3,0],15,(2,-4.6)),
             ('section',[-1,0,0],[0,5,0],16,(0,-.05)),
             ('joinery',[.8,.55,-1],[.55,1,-2.5],4.2,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<7)&(y<6.6)&~np.isin(roles,['louvre','renji','plaster'])
        if i==2:
            return ((abs(x)<3)&(abs(z)<7)&(roles!="rack")) | (np.isin(roles,["board","earth","vent"])&(z<7))
        if i==3:
            keep = (abs(x-1.5)<1.2)&(abs(z+2.5)<1.2)&np.isin(roles,['poppet','disc','band','journal','head','cotter','washer'])
            for role,delta in [('disc',[-1.67,0,0]),('band',[-1.67,0,0]),('washer',[0,.53,0]),('cotter',[0,0,-.68])]:
                tri[keep&(roles==role)] += delta
            return keep
        return np.ones(len(tri),bool)
    compare('ujicha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
