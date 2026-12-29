"""python -m scripts.dvina_koch_plates [--reload]"""
import sys
import numpy as np
from core.architecture import dvina_koch
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(needle='df702d',kerb='ffb347',drift='14caba',rib='ce9055',chain='ffcb45',lake='51829a',islet='737859',silver='a4b4bc',aspen='cec6b3',pearl='ede2cc',
                  drum='995e37',spire='ffca58',verge='a55c32',bark='534035',shake='765848',
                  silllogDark='91542d',caplogDark='bc793b',silllog='a16034',caplog='d9954b',mast='894126',frame='7c2816',gold='ffbf39',
                  blue='265489',ochre='c7721f',wine='992a28',deck='b17a4a')
    path = OUT/'dvina_koch.glb'
    if '--reload' not in sys.argv:
        export(path,dvina_koch.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.39,-1],[0,21,0],68,None),
             ('interior',[.28,.24,-1],[0,5,5],23,(2,0)),
             ('section',[0,0,-1],[0,24,0],56,(2,0)),
             ('joinery',[.7,.86,1],[0,13.1,9],3.3,None)]

    def filters(i):
        if i==3:
            keep = np.isin(roles,['needle','kerb','drift'])&(tri.mean(1)[:,1]<14)
            tri[roles=='kerb',:,1] += .41
            tri[roles=='drift',:,1] += 1.21
            return keep
        return np.ones(len(tri),bool)
    compare('dvina_koch',tri,rgb,views,filters)


if __name__=='__main__':
    main()
