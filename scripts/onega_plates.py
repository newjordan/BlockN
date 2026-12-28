"""python -m scripts.onega_plates [--reload]"""
import sys
import numpy as np
from core.architecture import onega
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='51829a',islet='737859',silver='a4b4bc',aspen='cec6b3',pearl='ede2cc',
                  drum='995e37',spire='ffca58',verge='a55c32',bark='534035',shake='765848',
                  silllogDark='91542d',caplogDark='bc793b',silllog='a16034',caplog='d9954b',mast='894126',frame='7c2816',gold='ffbf39',
                  blue='265489',ochre='c7721f',wine='992a28',deck='b17a4a')
    path = OUT/'onega.glb'
    if '--reload' not in sys.argv:
        export(path,onega.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.28,-1],[0,23,0],55,None),
             ('interior',[.21,.18,-1],[0,5,5],19,(2,1)),
             ('section',[0,0,-1],[0,24,0],54,(2,0)),
             ('joinery',[.65,.84,1],[12*onega.T,.2,12],3.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            keep = (tri[:,:,1].max(1)<=.40001)&(tri[:,:,1].min(1)<.39)&(z>5)&np.isin(roles,['silllog','caplog'])
            tri[keep&(roles=='caplog'),:,1] += .54
            return keep
        return np.ones(len(tri),bool)
    compare('onega',tri,rgb,views,filters)


if __name__=='__main__':
    main()
