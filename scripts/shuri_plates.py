"""python -m scripts.shuri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shuri import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='d65a36',fascia='fff2cb',cap='d54928',gable='bf2518',barge='ffd474',
                  lacquer='b82117',seat='471826',gold='ffc855',teal='15877e',shadow='371521',
                  renji='e85431',hashira='cd271a',makito='d53b1b',hijiki='168b86',masu='ffc855',
                  column='ad160e',coil='f7b438',scale='ffeb91',horn='fff4a8',eye='181620',
                  tail='ffc558',socket='a8391b',ridge='fff3cb',beam='ad190b')
    path = OUT/'shuri.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.33,-1],[0,11,-3],66,None),
             ('interior',[.18,.17,-1],[0,12.4,1],10,(2,-2.5)),
             ('section',[0,0,-1],[0,12,0],54,(2,-.5)),
             ('joinery',[.5,.68,-1],[0,10.8,1.4],10,None)]
    def filters(i):
        if i==3:
            tri[roles=='tail',:,2] -= 1.7
            return np.isin(roles,['socket','tail'])
        return np.ones(len(tri),bool)
    compare('shuri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
