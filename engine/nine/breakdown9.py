"""Descriptive decomposition only. All portfolio construction is already frozen."""
from lab9 import *
from itertools import product


def mechanism():
    o=csv(OUT/'origin_summary.csv')
    main=csv(OUT/'decision.csv').set_index('name')
    roots=csv(OUT/'by_asset.csv.gz')
    details=[];rows=[]
    for name in ['hot_open','hot_guard','matched_guard','matched_open','replace_open','replace_limit',
                 'replace_guard','middle_open','young_open','wide72_open','positive_guard','negative_guard']:
        ref='core_'+name.rsplit('_',1)[1]
        for period in ('whole','late'):
            tags=dict(name=name,reference=ref,period=period)
            g=o[(o.name==name)&(o.period==period)]
            k=o[(o.name==ref)&(o.period==period)]
            inc=g[g.tier=='increment']
            other=g[g.tier!='increment']
            row=dict(**tags)
            for field in ('log_price_after','log_fund','log_net'):
                key=field.removeprefix('log_')
                row[key+'_added']=inc[field].sum()
                row[key+'_long']=inc.loc[inc.side=='long',field].sum()
                row[key+'_short']=inc.loc[inc.side=='short',field].sum()
                row[key+'_shared_change']=other[field].sum()-k[field].sum()
                row[key+'_difference']=g[field].sum()-k[field].sum()
            row['cagr_gap']=main.loc[name,period]-main.loc[ref,period]
            row['zero_gap']=main.loc[name,period+'_none']-main.loc[ref,period+'_none']
            target=np.log1p(main.loc[name,period])-np.log1p(main.loc[ref,period])
            compare(row['net_difference'],target,'total relative log P&L')
            compare(row['net_difference'],row['net_long']+row['net_short']+row['net_shared_change'],'reallocation')
            # At the root level, gains and losses of each name, including capital freed elsewhere.
            q=roots[(roots.name.isin([ref,name]))&(roots.period==period)]
            u=q.pivot(index='symbol',columns='name',values='log_net').fillna(0.)
            u['delta']=u[name]-u[ref]
            compare(u.delta.sum(),target,'asset effect')
            u=u.sort_values('delta',ascending=False,kind='stable')
            row['best_extra']=u.index[0]
            row['worst_extra']=u.index[-1]
            row['largest_increment']=u.delta.iloc[0]
            row['share_pos_increment']=u.delta.iloc[0]/u.delta.clip(lower=0.).sum()
            rows.append(row)
            details.append(u.rename(columns={ref:'baseline',name:'actual'}).reset_index().assign(**tags))
    write('mechanism.csv',rows)
    write('increment_by_asset.csv.gz',pd.concat(details,ignore_index=True))


def window_changes():
    frame=csv(OUT/'nav.csv.gz',parse_dates=['date'])
    starts=csv(OUT/'restarts.csv.gz',parse_dates=['start'])
    windows=[];periods=[]
    for pool,rule in product(('hot','replace','matched','middle'),PROTECT):
        ref='core_'+rule
        name=pool+'_'+rule
        for fund in ('base','none','cap'):
            tags=dict(name=name,fund=fund,reference=ref)
            v=frame[(frame.name.isin([name,ref]))&(frame.period=='whole')&(frame.fund==fund)]
            w=v.pivot(index='date',columns='name',values='nav')
            daily=np.log(w/w.shift(fill_value=CAP))
            relative=daily[name]-daily[ref]
            for year,x in relative.groupby(relative.index.year):
                periods.append(dict(**tags,year=year,days=len(x),log_gap=x.sum(),
                        actual=np.expm1(daily.loc[x.index,name].sum()),core=np.expm1(daily.loc[x.index,ref].sum()),
                        common_annual_delta=365.*x.sum()/len(relative)))
            # Windows are highly overlapping, and fresh accounts cannot be sliced from w.
            k=starts[(starts.name.isin([name,ref]))&(starts.fund==fund)]
            a=k.pivot(index='start',columns='name',values='cagr')
            diff=a[name]-a[ref]
            for year,x in diff.groupby(diff.index.year):
                windows.append(dict(**tags,start_year=year,n=len(x),wins=(x>0).sum(),
                          low=x.min(),median=x.median(),high=x.max(),
                          reached=(a.loc[x.index,name]>=.50).sum(),median_cagr=a.loc[x.index,name].median()))
    write('relative_years.csv',periods)
    write('start_years.csv',windows)


if __name__=='__main__':
    mechanism()
    window_changes()
    print('admission, displacement and calendar effects reconciled')
