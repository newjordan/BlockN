"""python -m scripts.kiso_chutes_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_chutes import members, PITCH
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='687547',pier='973d27',banner='cc3724',rail='ca4220',
                  lever='ffc741',cam='b93d22',journal='ffc854',cotter='df8727',
                  drive='733522',bearing='dda55a',hinoki='ffce86',curb='914327')
    path = OUT/'kiso_chutes.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.6,-1],[0,17,0],112,None),
             ('interior',[.25,.22,-1],[4,20,13],42,None),
             ('section',[0,0,-1],[0,13,-12],63,None),
             ('joinery',[.36,.62,-1],[0,.6,0],6.3,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            keep = (tri[:,:,2].max(1)>11.7)&(abs(x-4)<24)&(z<21)
            tri[:,:,2] = np.maximum(tri[:,:,2],11.7)
            return keep
        if i==2:
            tri[:] = stock
            keep = (tri[:,:,2].max(1)>-18.1)&(tri[:,:,2].min(1)<-10)
            tri[:,:,2] = np.clip(tri[:,:,2],-18.1,-10)
            return keep
        if i==3:
            tri[:] = (stock-[4,14,0])@PITCH[:3,:3]
            keep = (abs(x-4)<3)&(abs(z)<2)&np.isin(roles,['bearing','cam','drive','journal','lever','cotter'])
            for role,dy in [('lever',1),('cam',.63),('bearing',-.73),('journal',-.34),('cotter',-1)]:
                tri[roles==role,:,1] += dy
            return keep
        return np.ones(len(tri),bool)
    compare('kiso_chutes',tri,rgb,views,filters)


if __name__=='__main__':
    main()
