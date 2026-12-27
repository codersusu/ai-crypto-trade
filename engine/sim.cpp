#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
using namespace std;
// Price panels [field,day,asset], specifications [asset,4], targets [day,k].
// Cash includes synthetic notional on perpetual entry, so equity = cash + sum(q*mark).
extern "C" int sim(double *data,double *spec,int T,int N,int *ids,double *weights,int K,int a,int end,int first,int stride,int lag,
 double initial,double mult,double part,double minorder,double brake,int *mask,int *which,double *out,double *orders,int capacity,int train,double *tape,double participation){
 vector<double> q(N),goal(N),rem(N),pending(N),desired(N);
 vector<int> held,todo;
 double cash=initial,peak=initial;
 int n=0,cool=0;
 for(int i=a;i<=end;i++){
  double *day=out+(i-a)*17;
  auto px=[&](int f,int j){return data[(f*T+i)*N+j];};
  auto fut=[&](int j){return spec[j*4+3]>0;};
  auto record=[&](int j,double delta,double price,double fee,int kind){
   if(n<capacity){double *p=orders+10*n;p[0]=i;p[1]=j;p[2]=delta;p[3]=price;p[4]=fee;p[5]=q[j];p[6]=kind;p[7]=cash;p[8]=i-lag;p[9]=rem[j];}
   n++;
  };
  if(i>a && day[-17]<=0)continue;
  double equity=cash,gross=0,spot=0,deriv=0;
  for(int j:held){
    if(px(0,j)<=0){
      double p=data[(T+i-1)*N+j],dd=-q[j],fee=fut(j)?.05*fabs(dd)*p:0;
      cash-=dd*(fut(j)?p:0)+fee;equity-=dd*(fut(j)?p:0)+fee;day[9]+=fut(j)?fee:fabs(dd)*p;
      q[j]=0;pending[j]=0;record(j,dd,fut(j)?p:0,fee,2);continue;
    }
    double v=q[j]*px(0,j),f=-q[j]*px(5,j);cash+=f;equity+=v+f;day[5]+=f;gross+=fabs(v);
    if(fut(j))deriv+=fabs(v);else spot+=v;
  }
  if(equity<=0 || (deriv>0 && equity-spot<=.05*deriv)){day[11]=1;continue;}
  int sig=i-lag;bool active=i>=first && (i-first)%stride==0;
  if(train)active=i==a||i==end;
  if(mask && active && mask[sig]==0)active=false;
  bool exitnow=train && i==end;
  if(active){
   day[13]=1;day[14]=which?which[sig]:0;
   todo=held;
   double risk=(cool>0 ? .0 : 1.);
   if(brake>0 && i>a && (1.-day[-17]/peak)>.10)risk*=.5;
   if(!exitnow)for(int k=0;k<K;k++){
    int j=ids[sig*K+k];if(j<0)continue;
    double w=weights[sig*K+k]*risk;
    if(fabs(w)<1e-10)continue;
    if(find(todo.begin(),todo.end(),j)==todo.end())todo.push_back(j);
    goal[j]+=equity*w;
   }
   for(int j:todo){pending[j]=0;day[16]+=fabs(goal[j])/equity;}
   sort(todo.begin(),todo.end());
  }else todo=held;
  for(int j:todo)rem[j]=min(part*px(2,j),spec[j*4+2]*px(0,j));
  auto fill=[&](int j,double budget,bool reduce){
    double p=px(0,j),lot=spec[j*4+1];if(fabs(budget)<1.e-9)return;
    if(p<=0 || rem[j]<=0){day[7]++;return;}
    double amount=min(fabs(budget),rem[j]);
    if(amount+1.e-7<fabs(budget))day[8]++;
    double cost=(fut(j)?.0012:.0018)*mult*(1.+min(1.,45.*sqrt(amount/max(1.,px(2,j)))));
    double units=copysign(floor(amount/p/lot+1.e-8)*lot,budget);
    if(reduce && fabs(units)>fabs(q[j]))units=-q[j];
    if(!units || (fabs(units)*p<max(minorder,spec[j*4])-1e-8 && !(reduce&&fut(j)))){day[7]++;return;}
    double deal=p;
    if(tape){
      int tloc=((reduce?0:2)*T+i)*N+j;
      if(tape[tloc]<0){tape[tloc]=-2.;} else { // Dry run only. Minute driver rejects any path using placeholders.
      deal=tape[tloc];
      if(deal<=0){day[7]++;return;}
      double lmt=participation*tape[tloc+T*N];
      if(lmt<fabs(units))day[8]++;
      units=copysign(floor(min(lmt,fabs(units))/lot+1.e-8)*lot,units);
      if(!units || (fabs(units)*deal<max(minorder,spec[j*4])-1e-8 && !(reduce&&fut(j)))){day[7]++;return;}
    }
    }
    double fee=fabs(units)*deal*cost;
    rem[j]=max(0.,rem[j]-fabs(units)*p);
    gross-=fabs(q[j])*p;q[j]+=units;if(fabs(q[j])<lot*1.e-6)q[j]=0;gross+=fabs(q[j])*p;
    cash-=units*deal+fee;equity-=fee+units*(deal-p);
    day[4]+=fee;day[6]++;day[12]+=fabs(units)*deal;
    if(!active)day[15]++;
    record(j,units,deal,fee,active?1:3);
  };
  for(int j:todo){
   double p=px(0,j),v=q[j]*p;
   if(v==0)continue;
   if(active){
    if((goal[j]-v)*v<0){
     pending[j]=1;desired[j]=goal[j]*v<=0?0:goal[j]/p;
    }
   }
   if(pending[j]){
    double delta=desired[j]-q[j];if(delta*q[j]<0)fill(j,delta*p,true);
    if(fabs(q[j])<=fabs(desired[j])+spec[j*4+1]*.999999)pending[j]=0;
   }
  }
  if(active){
   double sum=0;
   for(int j:todo){
    double v=q[j]*px(0,j);
    if(v==0||(goal[j]-v)*v>0)sum+=fabs(goal[j]-v);
   }
   double scale=min(1.,max(0.,equity-gross)/max(1e-9,sum)/(1.+.0036*mult+(tape?.021:0.)));
   for(int j:todo){
    double v=q[j]*px(0,j);
    if((!v || (goal[j]-v)*v>0) && goal[j])fill(j,(goal[j]-v)*scale,false);
    goal[j]=0;
   }
  }
  held.clear();double cashlike=cash,mark=0,bad=0,badspot=0,maint=0;
  for(int j:todo){
   if(!q[j])continue;
   held.push_back(j);
   if(q[j]<0&&!fut(j))return -2;
   double f=-q[j]*px(6,j);cash+=f;day[5]+=f;
   double v=q[j]*px(1,j),lo=q[j]*px(q[j]>0?3:4,j);
   mark+=v;bad+=lo;
   if(fut(j)){day[v>0?2:3]+=fabs(v);maint+=.05*fabs(lo);}
   else{day[1]+=v;badspot+=lo;}
  }
  double nav=cash+mark,trough=cash+bad;
  day[10]=trough;
  if(nav<=0 || (maint>0 && trough-badspot<=maint)){day[11]=1;continue;}
  day[0]=nav;
  if(brake>0){
   if(cool>0){cool--;if(cool==0)peak=nav;}
   else if(nav<peak*(1.-brake))cool=14;
  }
  peak=max(peak,nav);
 }
 return n;
}

// Aggregate a trailing window of signed targets. Each output row is a net trade target.
extern "C" int smooth(int T,int N,int K,int span,int *ids,double *weights,int *output,double *amount){
 vector<double> cur(N,0.);vector<int> used;vector<int> count(N,0);
 int maxn=0;
 for(int i=0;i<T;i++){
   for(int k=0;k<K;k++){
     int row=(i-span)*K+k;
     if(i>=span && ids[row]>=0 && weights[row]!=0){
       int j=ids[row];cur[j]-=weights[row];
       if(--count[j]==0){cur[j]=0.;used.erase(find(used.begin(),used.end(),j));}
     }
     int r=i*K+k;
     if(ids[r]>=0 && weights[r]!=0){
       int j=ids[r];if(!count[j]++)used.push_back(j);cur[j]+=weights[r];
     }
   }
   int q=0;
   for(int j:used){
     if(abs(cur[j])<1e-12)continue;
     int key=i*K*span+q++;
     output[key]=j;amount[key]=cur[j]/min(i+1,span);
   }
   maxn=max(q,maxn);
 }
 return max(1,maxn);
}
