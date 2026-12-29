"""python -m scripts.clwyd_canu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.clwyd_canu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="ae442a",ash="ffcc48",yew="348483",chord="834120",mast="973d2c",string="ffcb61",king="d78433",neck="cf622b",copper="37887d",slate="39465a",crest="ffbf40",tier="a96c44",bench="e7ae63",back="933433",green="617965")
    name = 'clwyd_canu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,.62,-1],[0,11,0],106,None),
             ('interior',[-1,.32,-.48],[18,12,0],40,None),
             ('section',[0,0,-1],[0,15,0],90,None),
             ('joinery',[.47,.46,-1],[38,13,-1],7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['chord','fork','ash','yew'])&(x>20)&(abs(z)<1.4)
            tri[r=='ash',:] += [0,-.48,-2.45]
            tri[r=='yew',:,2] -= 2.45
            tri[r=='chord',:,1] += 1.8
            return keep
        if i==1:
            return (x>0)&~((r=='mast')&(x<12))&(z>-7)&(r!='green')&~np.isin(r,['copper','slate','kawara'])
        if i==2:
            return (z>=-.45)&(z<3)&(r!='green')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
