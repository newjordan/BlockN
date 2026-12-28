"""python -m scripts.mifuneshin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mifuneshin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(column='b23d24',hashira='b23d24',masu='dda644',hijiki='bc3520',
                  paper='fff1c9',rib='b33c1f',crossrib='ae4827',gilt='ffcc61',boss='468b81',
                  altar='ffc653',ridge='e8ba4e',deck='b57144',light='ffb835',rail='ce3021',
                  strake='913726',apronboard='efb778',cheek='ac502d',drawkey='ffbe34',
                  pendant='dd8847',raker='804329',standard='b2311d',plinth='662916')
    path = OUT/'mifuneshin.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.83,.45,-1],[0,7,0],78,None),
             ('interior',(.39,.51,-1),[0,4,3],19,(2,-1.4)),
             ('section',[0,0,-1],[0,8,0],45,(2,-.4)),
             ('joinery',[.65,.42,-1],[0,-2.7,-22.4],4.3,None)]

    def filters(i):
        z = tri[:,:,2].mean(1)
        if i==1:
            return (tri[:,:,1].min(1)>=1.07)&(tri[:,:,1].max(1)<14)&~np.isin(roles,['kawara','taruki','fascia','tie','kingpost','ridgebeam','ridge'])
        if i==2:
            return (z<.4)|(tri[:,:,1].min(1)>=0)
        if i==3:
            keep = (abs(z+22)<.4)&np.isin(roles,['pendant','cheek','raker','drawkey','chord'])
            tri[(roles=='cheek')&(z<-22),:,2] -= .74
            tri[roles=='drawkey',:,2] -= 1.85
            return keep
        return np.ones(len(tri),bool)
    compare('mifuneshin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
