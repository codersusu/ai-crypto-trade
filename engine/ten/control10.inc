// This hook runs once per day, after the 00 settlement and before any fill.
// goal is still empty. px(0, j) is the ONLY contemporaneous price accessed.
// Inputs available: old fills and inventory, today's raw plan, lagged risk data.
const int row=i-start;
const bool active=i>=start+lag-2 && outage[i]!=1;
double first=0., second=0., sumShort=0., eta=0., rawBudget=0.;
int stages[5]={0,0,0,0,0};
auto risk=[&](int f, int j){return state[(f*T+i)*N+j];};
auto inspect=[&](int j,double dollars){
    if (dollars<=0.) return;
    const double capacity=risk(0,j);
    eta=max(eta,capacity>0.?min(1.e6,dollars/capacity):1.e6);
    stages[3]=max(stages[3],int(risk(1,j)));
    stages[4]=max(stages[4],int(risk(2,j)));
};
for (int j:held) if (q[j]<0.) {
    const double v=-q[j]*px(0,j);
    sumShort+=v;
    if(v>first){second=first;first=v;}
    else second=max(v,second);
    inspect(j,v);
}
const double buffer=1.-(.05*gross+1.05*max(5.*(first+second),2.*sumShort))/equity;
stages[0]=(buffer<.10 || first>.10*equity)?2:((buffer<.20 || first>.075*equity)?1:0);
if(active && outage[i]!=2){
    for(int k=0;k<K;k++){
        const int j=ids[sig*K+k];
        const double w=weights[sig*K+k];
        if (j<0 || fabs(w)<1.e-10) continue;
        rawBudget+=fabs(w);
        if(w<0.) inspect(j,-w*equity);
    }
    stages[2]=corr[i]>=.70;
}
stages[1]=eta>3.?2:(eta>1.?1:0);
int level=0;
for(int bit=0;bit<5;bit++) if(mask & (1<<bit)) level=max(level,stages[bit]);
double tier=level;
if(mode==0) tier=0;
if(mode==1 || mode==5 || mode==6) tier=1;
if(mode==3) tier=min(1,level);
if(mode==4) tier=max(1,level);
if(mode==7) tier=-1;
if(mode==8) tier=calendar[i];
auto adjust=[&](double raw){
    if(outage[i]==2) return 0.;
    const double limited=min(.10,raw*(5./6.));
    if(mode==7) return baseRatio*raw+limitedRatio*limited;
    if((mode==5 && raw<0.)||(mode==6 && raw>0.)) return raw;
    return tier==0.?raw:(tier==1.?limited:.5*limited);
};
if (trace){
    double *v=trace+16*row;
    v[0]=gross/equity; v[1]=first/equity; v[2]=(first+second)/equity;
    v[3]=sumShort/equity; v[4]=buffer; v[5]=eta; v[6]=corr[i];
    for(int bit=0;bit<5;bit++) v[7+bit]=stages[bit];
    v[12]=level; v[13]=tier; v[14]=rawBudget; v[15]=outage[i];
}
