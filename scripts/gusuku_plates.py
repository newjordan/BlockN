"""python -m scripts.gusuku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gusuku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='d65a36',fascia='fff2cb',cap='d54928',gable='bf2518',barge='ffd474',
                  lacquer='b82117',seat='471826',gold='ffc855',teal='15877e',shadow='371521',
                  renji='e85431',hashira='cd271a',makito='d53b1b',hijiki='168b86',masu='ffc855',
                  column='ad160e',coil='f7b438',scale='ffeb91',horn='fff4a8',eye='181620',
                  tail='ffc558',socket='a8391b',ridge='fff3cb',beam='ad190b')
    COLORS.update(sea="307d8b",pier="b13624",railpost="d52c17",step="e59852",scarf="bc371b",hook="15877e",draw="ffcd38")
    path = OUT/'gusuku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.6,-1],[0,10,28],110,None),
             ('interior',[.25,.24,-1],[16,6,0],18,(2,-5.9)),
             ('section',[-1,0,0],[16,12,26],103,(0,16)),
             ('joinery',[.26,.39,-1],[16,21.45,0],4.9,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>6)&(z<6)&(y<9.9)&~np.isin(roles,['kawara','fascia','taruki'])
        if i==3:
            tri[roles=='hook',:,1] += .68
            tri[roles=='draw',:,2] -= 1.35
            return (x>6)&np.isin(roles,['scarf','hook','draw'])
        return np.ones(len(tri),bool)
    compare('gusuku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
