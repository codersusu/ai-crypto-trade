"""Calendar selectors independent of the production ranking procedure."""
from math import log
import numpy as np


def independently(ids,history,today,turn,reset,prior):
    hot={j for j in ids if history[j]}
    core=ids[:36]
    front=ids[:30]
    tail=ids[30:]
    outside=ids[36:]
    def order(names,tag):
        return [j for j in names if j in tag]+[j for j in names if j not in tag]
    def keep(names,style):
        return order(names,prior[style])
    selected=front+order(tail,hot)[:6]
    marked=[j for j in tail if j in hot][:12]
    seats=min(9,(len(hot.intersection(outside))+1)//2)
    extra=[j for j in selected if j not in core]
    result=dict(core=core,replace=selected,
        persistent=front+order(tail,{j for j in ids if history[j]>1})[:6],
        once=front+order(tail,{j for j in ids if history[j]==1})[:6],
        fresh=front+order(tail,set(np.flatnonzero(today)))[:6],
        weekly=selected if reset else front+keep(order(tail,hot),'weekly')[:6],
        sticky=front+order(keep(tail,'sticky'),hot)[:6],
        elastic=front+marked,depth=ids[:len(front)+len(marked)],
        slots=ids[:36-seats]+order(ids[36-seats:],hot)[:seats])
    for key in ('paired','duration'):
        ordinary=[j for j in outside if j not in hot]
        available=ordinary if len(ordinary)>=len(extra) else outside[:]
        must=len(set(selected)&prior['replace'])-len((set(core)&set(selected))&prior[key])
        fixed=sum(j in prior[key] for j in available)
        need=max(len(extra)+fixed-len(available),min(must,fixed,len(extra)),0)
        mapping={}
        for i,j in enumerate(extra):
            options=available
            if key=='duration':
                options=[k for k in available if (k in prior[key] and need>0) or
                         (k not in prior[key] and need<len(extra)-i)]
            best=min(options,key=lambda k:(k in hot,k in extra,abs(log(turn[k])-log(turn[j]))))
            mapping[j]=best
            available.remove(best)
            need-=int(best in prior[key])
        if key=='duration':assert need==0
        result[key]=[mapping.get(j,j) for j in selected]
    return result
