"""python -m scripts.chaichi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import chaichi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='aa977e',terrace='786965',indigo='23607a',madder='bd4225',
                  journal='489892',arbor='be5925',lock='ffd359',lever='d99845',
                  poise='225e64',shoe='f6d16b',lot='91ab53',tea='739436',tray='da5931',
                  standard='924021',chest='ca934b',hashira='bc4223',line='f0c376')
    path = OUT/'chaichi.glb'
    if '--reload' not in sys.argv:
        export(path,chaichi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.66,-1],[0,9,5],100,None),
             ('interior',[.38,.45,-1],[15,3,-14],16,None),
             ('section',[-1,0,0],[0,10,7],72,(0,15)),
             ('joinery',[.75,.58,-1],[13,5,-14],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>6)&(y<7)&(z>-19)&(z<-8)
        if i==3:
            keep = (x>0)&np.isin(roles,['lever','arbor','journal','lock'])
            tri[roles=='lever',:,1] += 1.15
            tri[roles=='journal',:,2] += .45*np.sign(z[roles=='journal']+14)[:,None]
            tri[roles=='lock',:,0] -= 1
            return keep
        return np.ones(len(tri),bool)
    compare('chaichi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
