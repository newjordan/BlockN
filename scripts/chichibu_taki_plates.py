"""python -m scripts.chichibu_taki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_taki import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(shaft='543123',star='b02919',crank='ffbe43',pivot='fdbc39',hook='6e321f',collar='ffba2a',bearing='df9745',cheek='e36523',striker='933119',anvil='753819',cord='fff4ce',lacquer='941722')
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'chichibu_taki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],183,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.42,.23,-1],[18,9,-25],24,None),
             ('joinery',[.65,.36,-1],[18.6,13.5,-25],4.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-18)<5)&((z>-25.18)|((y>7.5)&np.isin(roles,['hook','spar','pivot','cord','lantern','ink']))) &(z<-21)&~np.isin(roles,['street','silk','indigo','beni','jade','gold'])
        if i==3:
            keep = (abs(x-18)<3)&(abs(z+25)<1.5)&(y>12.3)&np.isin(roles,['star','shaft','peg','button','bearing','crank'])
            for role,d in [('star',-.44),('button',.45),('bearing',.18)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+25) if role=='button' else d
            return keep
        return np.ones(len(x),bool)
    compare('chichibu_taki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
