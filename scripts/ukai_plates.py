"""python -m scripts.ukai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ukai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='23647a',pillar='bf4828',vermilion='fa5521',eave='ffb841',
                  skirt='335565',strake='bc7537',ember='ff8421',cage='fed467',
                  hoop='cb6a32',fork='d38439',tail='914732',pintle='478f98',
                  washer='ffd04a',boss='ed5432',capnut='ffc64e',jib='bc6625')
    path = OUT/'ukai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.56,-1],[0,7,-6],124,None),
             ('interior',[.26,.16,-1],[0,16,3],41,None),
             ('section',[0,0,-1],[0,11,0],116,None),
             ('joinery',[1,.55,-.62],[0,3,-25],3.8,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            keep = (tri[:,:,2].max(1)>-.32)&(abs(x)<10.7)&(roles!="bridge")
            tri[:,:,2] = np.maximum(tri[:,:,2],-.32)
            return keep
        if i==2:
            tri[:] = stock
            keep = (tri[:,:,2].max(1)>-.5)&(tri[:,:,2].min(1)<.5)
            tri[:,:,2] = np.clip(tri[:,:,2],-.5,.5)
            return keep
        if i==3:
            tri[:] = stock
            keep = (abs(x)<1)&(abs(z+25)<3.5)&np.isin(roles,['fork','tail','capnut','pintle','washer','boss','jib'])
            for r,d in [('fork',.51),('tail',.51),('capnut',.94),('washer',.23)]:
                mask = roles==r
                tri[mask,:,1] += np.sign(y[mask,None]-3)*d
            return keep
        return np.ones(len(tri),bool)
    compare('ukai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
