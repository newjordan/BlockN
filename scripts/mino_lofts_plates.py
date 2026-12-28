"""python -m scripts.mino_lofts_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mino_lofts import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(prong='288783',bridge='cf4523',trunnion='ffc548',button='c03721',
                  stile='ad5026',sheet='ffefd8',paper='fff0cd',gable='e8b568',floor='bb8147',
                  rack='a53720',rod='da9232',cap='246064',heel='573326',reed='e2b15f')
    path = OUT/'mino_lofts.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.51,-1],[0,7,-5],110,None),
             ('interior',[.46,.45,-1],[0,5,-25],16,None),
             ('section',[0,0,-1],[0,10,0],74,None),
             ('joinery',[1,.49,-.68],[3.98,1,-30],2.35,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            deck = roles=='board'
            tri[deck,:,0] = np.clip(tri[deck,:,0],-5.6,5.6)
            floor = (roles=='floor')&(abs(x)<6)
            tri[floor,:,2] = np.maximum(tri[floor,:,2],-28.2)
            return ((z>-28.2)&((abs(x)<6)|deck)&(y<11.9))|(floor&(y<7))
        if i==2:
            tri[:] = stock
            keep = (tri[:,:,2].max(1)>-.21)&(tri[:,:,2].min(1)<4.21)
            tri[:,:,2] = np.clip(tri[:,:,2],-.21,4.21)
            return keep
        if i==3:
            tri[:] = stock
            keep = (abs(z+30)<1)&(x>3.5)&np.isin(roles,['prong','bridge','heel','trunnion','button','stile'])
            tri[roles=='button',:,0] += .37
            tri[roles=='bridge',:,1] += .31
            tri[(roles=='prong')&(z<-30),:,2] -= .27
            return keep
        return np.ones(len(tri),bool)
    compare('mino_lofts',tri,rgb,views,filters)


if __name__=='__main__':
    main()
