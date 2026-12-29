// USDT linear perpetual ledger. All marks and traded units are per instrument.
// Daily C quantities and two-session rules mirror the R8 through R10 baseline.
// Intraday sleeves use the most recent closed trade as a sizing reference.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
using namespace std;

enum DayField { OPEN, MARK, ADV, LOW, HIGH, KNOWN_CAP, WARN, ND };
enum BarField { PRICE, CAPACITY, LAST, BOTTOM, TOP, CLOSE, FUND, LIMITED, EST, NB };
enum Stat { NAV, FEES, INCOME, DAMAGE, TURN, FILLS, GROSS, LONG, SHORT, WORST, MINSLACK,
 MAXONE, PAIR, ALL, SHOCK, DANGER, BREACH, BREACH10, NOPRICE, MISSING, BOUNDGAP, STALE,
 SMALL, CLIPPED, ZERO, PARTIAL, FORCED, WANT, DONE, ATTEMPTS, OVER, EXIT_COUNT, EXIT_ONE, EXIT_SEVEN,
 EXPOSURE, POSITIVE, NEGATIVE, LP, SP, LF, SF, LC, SC, JUMPLIMIT, TIGHT, TIGHT_ID,
 STUCK, STUCK_LONG, STUCK_SHORT, RESIDUAL, DISABLED, CAPPED, OPENRISK, ACTIVE, NEWLONG, NEWSHORT,
 GROSSPEAK, EST_CREDIT, PAUSED, BARCLOSEDD, ENDNAMES, NETMEAN, FILLEDORDERS, DAY_SLOTS, NS };
enum TradeField { TS, ID, BEFORE, CHANGE, AFTER, PRICE_FILL, COST, KIND, REQUEST, UNIT_REF, CASH, NT };
enum AssetField { PNL, FUNDING, EXPENSE, LNET, SNET, LOGNET, LOGFUND, LOGEXP, LOG_L, LOG_S, NA };
struct Position {
 double units=0, anchor=0, newAnchor=0, sleeve=0, weight=0, left=0, prior=0;
 double before=0, receive=0, flow=0, fee=0, traded=0, pre=0;
 double val=0, assetFund=0, assetFee=0, ln=0, sn=0;
 int budgetDay=-1, cycleDay=-1;
 bool changed=false, retry=false, touched=false, retryCore=false, pending=false;
};
extern "C" int run11(const int* adr,const double* day,const double* bars,const double* rules,
 const int* core,const double* wc,int kc,const int* book,const double* ws,int kb,const int* calendar,
 int n,int first,int last,const double* params,double* output,double* trades,int maxTrades,double* assets) {
 const double initial=params[0],mult=params[1],part=.0002*params[2],consume=.0001*params[2],
   minimum=params[3],penalty=params[4],coreShare=params[5];
 const int daysLag=int(params[6]),extra=int(params[7]),fund=int(params[8]),protect=int(params[9]);
 const bool daily=bool(params[10]),isEvent=bool(params[11]);
 // Only the separately registered core frequency diagnostic sizes unchanged weights again.
 const bool restrike=bool(params[12]);
 const int outage=int(params[13]);
 vector<Position> p(n);
 vector<int> active,touched;
 active.reserve(64);touched.reserve(96);
 double cash=initial,peak=initial,priorNAV=initial;
 int nt=0;
 const double INF=numeric_limits<double>::infinity();
 auto touch=[&](int j) {
   if(!p[j].touched) {p[j].touched=true;touched.push_back(j);}
 };
 auto enlist=[&](int j) {
   auto& b=p[j];
   if(!b.touched) {active.push_back(j);touch(j);}
   else if(find(active.begin(),active.end(),j)==active.end())active.push_back(j);
 };
 for(int d=first;d<=last;d++){
   double* z=output+(d-first)*NS;
   z[MINSLACK]=1.;z[JUMPLIMIT]=INF;z[WORST]=1.;z[TIGHT]=-1;z[TIGHT_ID]=-1;
   double d0=0;
   const int* offset=adr+d*n;
   auto info=[&](int j,int k){return offset[j]<0?0.:day[offset[j]*ND+k];};
   auto qty=[&](int j,int k){return rules[j*3+k];};
   auto at=[&](int j,int h,int k){return offset[j]<0?0.:bars[(long(offset[j])*24+h)*NB+k];};
   auto emit=[&](int hr,int j,double q,double delta,double price,double fee,int kind,double desired,double ref){
     if(nt<maxTrades){
       double v[NT]={double(hr),double(j),q,delta,p[j].units,price,fee,double(kind),desired,ref,cash};
       copy(v,v+NT,trades+long(nt)*NT);
     }
     nt++;
   };
   auto consume_exit=[&](int j){
     const double u=p[j].units;
     if(!u)return;
     z[EXIT_COUNT]++;
     double remain=fabs(u);
     // A counterfactual at most once per day, stopping at listing loss or sample end.
     for(int it=0;it<7 && d+it<=last;it++){
       int a=adr[(d+it)*n+j];
       if(a<0)break;
       const double* k=day+a*ND;
       const double* h=bars+(long(a)*24+1)*NB;
       const double step=qty(j,1);
       double amount=h[PRICE]>0?min({consume*h[CAPACITY],part*k[ADV]/k[OPEN],qty(j,2)}):0.;
       remain-=floor(amount/step+1.e-8)*step;
       if(remain<step*1.e-6)break;
       if(!it)z[EXIT_ONE]++;
     }
     if(d+6<=last){
       z[DAY_SLOTS]++;
       if(remain>qty(j,1)*1.e-6)z[EXIT_SEVEN]++;
     }
   };
   for(int j:active){
     auto& b=p[j];
     if(b.units!=0. && offset[j]<0){
       double val=b.units*b.prior, fee=penalty*fabs(val),before=b.units;
       cash+=val-fee;z[DAMAGE]+=fee;z[FORCED]++;
       b.val-=fee;b.assetFee+=fee;
       if(before>0){z[LC]+=fee;b.ln-=fee;}else{z[SC]+=fee;b.sn-=fee;}
       b.units=0.;b.retry=b.retryCore=b.pending=false;
       emit(24*d,j,before,-before,b.prior,fee,2,-before,b.prior);
     }
   }
   for(int h=0;h<24;h++){
     const int t=24*d+h;
     // A day t signal locked at t-2 close is available only in the registered sessions.
     int di=d-daysLag;
     bool coreOn=coreShare>0. && di>=first;
     int key=daily?(h==1 && di>=first?calendar[di*24]:-1):
           (t-1-extra>=24*first?calendar[t-1-extra]:-1);
     if(h==1 && coreOn){
       for(int a=0;a<kc;a++){
         int j=core[di*kc+a];
         if(j>=0)enlist(j);
       }
     }
     if(key>=0){
       for(int a=0;a<kb;a++){
         int j=book[key*kb+a];
         if(j>=0)enlist(j);
       }
     }
     sort(active.begin(),active.end());
     double credit=0.;
     for(int j:active){
       auto& b=p[j];b.changed=false;b.before=b.units;b.receive=b.flow=b.fee=b.traded=0.;
       if(b.budgetDay!=d){b.left=min(part*info(j,ADV),qty(j,2)*info(j,OPEN));b.budgetDay=d;}
       if(b.units){
         if(offset[j]<0)return -1;
         const double payment=-b.units*at(j,h,FUND);
         double f=payment;
         if(fund==1)f=0.;
         else if(fund==2 && f>0)f=-b.units*at(j,h,LIMITED);
         else if(fund==3 && f>0 && at(j,h,EST)>0)f=0.;
         else if(fund==4)f*=f>0?.5:1.5;
         if(!isfinite(f))return -2;
         cash+=f;credit+=max(0.,f);b.receive=f;
         z[INCOME]+=f;z[POSITIVE]+=max(0.,f);z[NEGATIVE]+=min(0.,f);
         if(at(j,h,EST)>0.)z[EST_CREDIT]+=max(0.,f);
         z[b.units>0?LF:SF]+=f;
         if(h==1&&b.units<0)consume_exit(j);
       }
       if(!h)b.pre=info(j,OPEN);
       else {
         double v=at(j,h-1,LAST);
         b.pre=v>0?v:(b.units?b.prior:0.);
       }
     }
     const double initialCash=cash;
     auto price=[&](int j){
       auto& b=p[j];
       bool legacy=daily||((h==1||h==2)&&b.cycleDay==d);
       return legacy?info(j,OPEN):b.pre;
     };
     auto beforeValue=[&](bool start){
       double gross=0.,equity=cash;
       for(int j:active){
         double v=p[j].units*(start?info(j,OPEN):p[j].pre);
         gross+=fabs(v);equity+=v;
       }
       return pair<double,double>(equity,gross);
     };
     if(!h){
       d0=beforeValue(true).first;
       if(d0<=0)return -3;
     }
     if(h==1){
       for(int j:active)p[j].newAnchor=0.;
       if(coreOn){
         for(int a=0;a<kc;a++){
           int j=core[di*kc+a];if(j<0)continue;
           double x=info(j,OPEN);
           if(x<=0){z[NOPRICE]++;continue;}
           p[j].newAnchor+=d0*coreShare*wc[di*kc+a]/x;
         }
       }
     }
     if(key>=0){
       double eq=daily?d0:beforeValue(false).first;
       if(eq<=0)return -4;
       // Missing target names are liquidated. Position sizes are re-struck daily only.
       for(int j:active)p[j].changed=true;
       for(int a=0;a<kb;a++){
         int j=book[key*kb+a];
         if(j<0)continue;
         auto& b=p[j];
         double w=ws[key*kb+a];
         if(!restrike&&(!daily||isEvent)&&w==b.weight) {b.changed=false;continue;}
         b.changed=bool(w||b.weight||b.sleeve);
         double ref=daily?info(j,OPEN):b.pre;
         if(w && ref<=0){z[NOPRICE]++;w=0.;}
         if((protect&2)&&w<0&&info(j,WARN)>0.){
           z[DISABLED]++;w=0.;
         }
         double val=w*eq;
         if((protect&1)&&fabs(val)>info(j,KNOWN_CAP)){
           val=copysign(info(j,KNOWN_CAP),val);
           z[CAPPED]++;
         }
         b.sleeve=ref>0.?val/ref:0.;
         b.weight=w;
         if(b.changed)b.retry=false;
         // changed on a present request is represented by nonzero weight. A disabled
         // former name needs a close if the target is no longer available.
       }
       for(int j:active)if(p[j].changed){
         auto& b=p[j];bool present=false;
         for(int a=0;a<kb;a++)if(book[key*kb+a]==j){present=true;break;}
         if(!present){
           b.changed=b.weight!=0.||b.sleeve!=0.;
           b.sleeve=0.;b.weight=0.;
         }
       }
     }
     // Track an unfinished daily exit after its target leaves the anchor list.
     // A change in the intraday sleeve cannot make the daily residual disappear.
     if(h==1)for(int j:active){
       auto& b=p[j];if(b.anchor||b.newAnchor||b.retryCore)b.cycleDay=d;
       b.retryCore=false;
     }
     auto involved=[&](const Position& b){
       return daily?(h==1||h==2):((h==1||h==2)&&b.cycleDay==d)||b.changed||b.retry||b.pending;
     };
     auto wanted=[&](int j){auto& b=p[j];return (h==1?b.newAnchor:b.anchor)+b.sleeve;};
     bool canTrade=!(outage && (d==outage || d==outage+1 || d==outage+2));
     if(!canTrade&&h==1)z[PAUSED]++;
     auto attempt=[&](int j,double delta,bool reduce,double goal,double scale){
       if(!canTrade)return;
       auto& b=p[j];
       double ref=price(j);
       if(fabs(delta)<1.e-15||ref<=0)return;
       double budget=delta*ref;
       if(fabs(budget)<1.e-9)return;
       z[ATTEMPTS]++;z[WANT]+=fabs(budget);
       const double lot=qty(j,1);
       // The intraday reference can fall below the day open. Apply both limits.
       double cap=min({fabs(budget)*scale,b.left,qty(j,2)*ref});
       double feeRate=.0012*mult*(1.+min(1.,45.*sqrt(cap/max(1.,info(j,ADV)))));
       double units=copysign(floor(cap/ref/lot+1.e-8)*lot,delta);
       if(reduce&&(fabs(units)>fabs(b.units)||(goal==0.&&cap>=fabs(budget))))units=-b.units;
       if(cap+1.e-7<fabs(budget))z[CLIPPED]++;
       if(cap<=0.){z[ZERO]++;return;}
       if(!units||(!reduce&&fabs(units)*ref<max(minimum,qty(j,0))-1.e-8)){
          z[SMALL]++;return;
       }
       double deal=at(j,h,PRICE);
       if(deal<=0.){z[deal<0?MISSING:ZERO]++;return;}
       const double lim=consume*at(j,h,CAPACITY);
       if(lim+1.e-8<fabs(units))z[PARTIAL]++;
       if(lim<fabs(units))units=copysign(floor(lim/lot+1.e-8)*lot,units);
       if(!units||(!reduce&&fabs(units)*deal<max(minimum,qty(j,0))-1.e-8)){
          z[SMALL]++;return;
       }
       const double fee=fabs(units)*deal*feeRate;
       double before=b.units;
       if(b.flow||b.traded)return;
       b.left=max(0.,b.left-fabs(units)*ref);
       b.units+=units;
       if(fabs(b.units)<lot*1.e-6)b.units=0.;
       b.flow=-units*deal-fee;b.fee=fee;b.traded=units;cash+=b.flow;
       z[FEES]+=fee;z[FILLS]++;z[TURN]+=fabs(units)*deal;z[DONE]+=fabs(units)*ref;
       if(!before)z[b.units>0?NEWLONG:NEWSHORT]++;
       if(fabs(units)+1.e-8>=fabs(delta))z[FILLEDORDERS]++;
       z[(before?before:b.units)>0?LC:SC]+=fee;
       emit(t,j,before,units,deal,fee,reduce?0:1,delta,ref);
     };
     if(h==1||h==2||!daily){
       // Additions may not reuse hypothetical proceeds of simultaneous exits.
       double gross=0.,equity=cash,sum=0.;
       for(int j:active){
         auto& b=p[j];
         double ref=price(j),v=ref*b.units;
         equity+=v;gross+=fabs(v);
         if(!involved(b))continue;
         double w=wanted(j);
         bool cut=b.units!=0.&&(w-b.units)*b.units<0;
         if(!cut && !(h==1&&(daily||b.cycleDay==d)) && !b.retry)sum+=fabs(w-b.units)*ref;
       }
       const double scale=min(1.,max(0.,equity-gross)/max(1.e-9,sum)/(1.+.0036*mult+.021));
       for(int j:active){
         auto& b=p[j];
         if(!involved(b))continue;
         const double w=wanted(j),v=b.units,ref=price(j);
         const bool cut=v!=0.&&(w-v)*v<0;
         const bool scheduled=daily||((h==1||h==2)&&b.cycleDay==d);
         b.pending=false;
         if(cut && (!scheduled||h==1)){
            double goal=w*v<=0?0.:w;
            attempt(j,goal-v,true,goal,1.);
            if(fabs(b.units-goal)>qty(j,1)*.99999){
               z[STUCK]++;z[b.units>0?STUCK_LONG:STUCK_SHORT]++;
               z[RESIDUAL]+=fabs(b.units-goal)*ref;
               if(!daily){
                  if(!scheduled||b.changed||b.retry)b.retry=true;
                  else b.retryCore=true;
               }
            }else {
               b.retry=false;
               // A sign flip always closes first. Opening cannot share that fill.
               if(!daily && v*w<0 && !b.units)b.pending=true;
            }
         }else if(!cut&&(!scheduled||h==2)){
            if(!b.retry)attempt(j,w-v,false,w,scale);
            b.retry=false;
         }else if(!daily&&scheduled&&h==2&&cut&&b.changed){
            // The late signal missed the only daily reduction. Revisit next hour.
            b.retry=true;
         }
       }
     }
     if(h==1){
       for(int j:active){
         auto& b=p[j];
         b.anchor=b.newAnchor;
       }
     }
     // Conservative envelope: choose the adverse end of each partial fill
     // independently and withhold positive settlements until after the stress.
     double value=cash,worst=initialCash-credit,one=0.,two=0.,shorts=0.,used=0.,gross=0.,net=0.;
     int leader=-1;
     for(int j:active){
       auto& b=p[j];
       if(!b.before&&!b.units)continue;
       double lo=at(j,h,BOTTOM),hi=at(j,h,TOP),mark=at(j,h,CLOSE);
       if(!(lo>0&&hi>=lo)){lo=info(j,LOW);hi=info(j,HIGH);z[BOUNDGAP]++;}
       if(h==23)mark=info(j,MARK);
       if(!(mark>0.)){mark=b.prior>0?b.prior:b.pre;z[STALE]++;}
       lo=min(lo,mark);hi=max(hi,mark);
       auto risk=[&](double u){return u*(u>0?.95*lo:1.05*hi);};
       worst+=min(risk(b.before),risk(b.units)+b.flow);
       double s=max(0.,-min(b.before,b.units)*1.05*hi);
       if(s>one){two=one;one=s;leader=j;}
       else if(s>two)two=s;
       shorts+=s;
       used+=max(fabs(b.before)*(b.before>0?lo:hi),fabs(b.units)*(b.units>0?lo:hi));
       double pnl=b.units*mark-b.before*b.prior+b.flow+b.receive;
       bool wasLong=(b.before?b.before:b.units)>0;
       b.val+=pnl;b.assetFund+=b.receive;b.assetFee+=b.fee;
       if(wasLong)b.ln+=pnl;else b.sn+=pnl;
       z[wasLong?LP:SP]+=pnl-b.receive+b.fee;
       if(!h)z[OPENRISK]+=fabs(b.before*b.pre);
       b.prior=mark;
       double v=b.units*mark;
       net+=v;value+=v;gross+=fabs(v);
       if(h==23){z[v>0?LONG:SHORT]+=fabs(v);if(v)z[ENDNAMES]++;}
     }
     if(used>0){
        z[ACTIVE]++;
        z[WORST]=min(z[WORST],worst/priorNAV);
        double loss=worst;
        if(loss/priorNAV<z[MINSLACK]){
            z[MINSLACK]=loss/priorNAV;z[TIGHT]=t;z[TIGHT_ID]=leader;
        }
        if(one>0){
           z[JUMPLIMIT]=min(z[JUMPLIMIT],loss/one);
           z[MAXONE]=max(z[MAXONE],one/1.05/priorNAV);
           if(loss<=5.*one)z[SHOCK]=1.;
           if(loss<=11.31*one)z[DANGER]=1.;
           if(loss<=5.*(one+two))z[PAIR]=1.;
           if(loss<=2.*shorts)z[ALL]=1.;
        }
        if(loss<=0.)z[BREACH]++;
        if(loss<=.05*used)z[BREACH10]++;
     }
     if(value<=0.)return -5;
     peak=max(peak,value);
     z[BARCLOSEDD]=max(z[BARCLOSEDD],1.-value/peak);
     z[GROSSPEAK]=max(z[GROSSPEAK],gross/value);
     z[EXPOSURE]+=gross/value/24;
     z[NETMEAN]+=net/value/24;
     if(gross>value+1.e-6)z[OVER]++;
     if(h==23){z[NAV]=value;z[GROSS]=gross;}
     active.erase(remove_if(active.begin(),active.end(),[&](int j){
       auto& b=p[j];
       return !(b.units||b.anchor||b.newAnchor||b.weight||b.sleeve||b.retry||b.pending);
     }),active.end());
   }
   double change=z[NAV]/priorNAV-1.,factor=(change==0?1.:log1p(change)/change)/priorNAV;
   for(int j:touched){
     auto& b=p[j];
     if(assets){
       double* a=assets+j*NA;
       a[PNL]+=b.val;a[FUNDING]+=b.assetFund;a[EXPENSE]+=b.assetFee;
       a[LNET]+=b.ln;a[SNET]+=b.sn;
       a[LOGNET]+=b.val*factor;a[LOGFUND]+=b.assetFund*factor;a[LOGEXP]+=b.assetFee*factor;
       a[LOG_L]+=b.ln*factor;a[LOG_S]+=b.sn*factor;
     }
     b.val=b.assetFund=b.assetFee=b.ln=b.sn=0.;b.touched=false;
   }
   touched.clear();
   for(int j:active)touch(j);
   priorNAV=z[NAV];
 }
 return nt;
}
