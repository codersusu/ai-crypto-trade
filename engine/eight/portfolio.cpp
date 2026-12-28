// Perpetual-only ledger. This is the round 7 fill rule with a two-sided
// feasibility gate, separate settlement planes and explicit rejection counts.
// The accounting identity is equity = synthetic cash + sum(units * mark).
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;

extern "C" int run8(const double *data, const double *spec, int T, int N,
    const int *ids, const double *weights, int K, int start, int end, int lag,
    double initial, double mult, double part, double minimum, int gate, double penalty,
    double *out, double *orders, int capacity, const double *tape, double participation, unsigned char *missing) {
  vector<double> q(N), goal(N), rem(N);
  vector<int> held, todo;
  double cash=initial;
  int n=0;
  constexpr int fields=34;
  for (int i=start; i<=end; ++i) {
    double *day=out+(i-start)*fields;
    if (i>start && day[-fields]<=0) break;
    auto px=[&](int f, int j){ return data[(f*T+i)*N+j]; };
    auto record=[&](int j, double delta, double price, double fee, int kind, int session) {
      if (n<capacity) {
        double *p=orders+10*n;
        p[0]=i; p[1]=j; p[2]=delta; p[3]=price; p[4]=fee;
        p[5]=q[j]; p[6]=kind; p[7]=cash; p[8]=i-lag; p[9]=session;
      }
      ++n;
    };
    double equity=cash, gross=0;
    for (int j:held) {
      if (px(0,j)<=0) {
        double p=data[(T+i-1)*N+j], dd=-q[j], fee=penalty*fabs(dd)*p;
        cash-=dd*p+fee; equity-=dd*p+fee;
        day[9]+=fee; day[22]++; q[j]=0.;
        record(j,dd,p,fee,2,0);
        continue;
      }
      double v=q[j]*px(0,j), f=-q[j]*px(q[j]<0?7:5,j);
      cash+=f; equity+=v+f; day[5]+=f; gross+=fabs(v);
    }
    day[28]=equity;
    if (equity<=.05*gross) { day[11]=1; break; }
    const int sig=i-lag;
    const bool active=i>=start+lag-2;
    todo=held;
    if (active) {
      day[13]=1;
      for (int k=0;k<K;k++) {
        const int j=ids[sig*K+k];
        const double w=weights[sig*K+k];
        if (j<0 || fabs(w)<1.e-10) continue;
        if (j>=N || spec[4*j+3]!=1.) return -2;
        if (find(todo.begin(),todo.end(),j)==todo.end()) todo.push_back(j);
        goal[j]+=equity*w;
      }
      // Use only known opening values. No hourly VWAP or future capacity.
      for (int j:todo) {
        day[16]+=fabs(goal[j])/equity;
        const double p=px(0,j), lot=spec[j*4+1];
        if (goal[j]==0. || p<=0.) continue;
        const double count=floor(fabs(goal[j])/p/lot+1.e-8);
        if (count>0 && count*lot*p>=max(minimum,spec[j*4])-1.e-8) {
          day[goal[j]>0?26:27]++;
        }
      }
      sort(todo.begin(),todo.end());
      if (gate && day[16]>0. && (day[26]==0 || day[27]==0)) {
        for (int j:todo) goal[j]=0.;
        day[25]=1;
      }
    }
    for (int j:todo) rem[j]=min(part*px(2,j),spec[j*4+2]*px(0,j));
    auto settle=[&](int hour){
      if (!tape) return;
      for (int j:todo) {
        double f=-q[j]*tape[(((q[j]<0?5:3)+hour)*T+i)*N+j];
        cash+=f; equity+=f; day[5]+=f;
      }
    };
    auto fill=[&](int j, double budget, bool reduce, double desired) {
      const double p=px(0,j), lot=spec[j*4+1];
      if (fabs(budget)<1.e-9) return;
      if (p<=0 || rem[j]<=0) { day[7]++; day[32]++; return; }
      const double amount=min(fabs(budget),rem[j]);
      if (amount+1.e-7<fabs(budget)) day[8]++;
      const double rate=.0012*mult*(1.+min(1.,45.*sqrt(amount/max(1.,px(2,j)))));
      double units=copysign(floor(amount/p/lot+1.e-8)*lot,budget);
      if (reduce && (fabs(units)>fabs(q[j]) || (desired==0. && amount==fabs(budget)))) units=-q[j];
      if (!units || (!reduce && fabs(units)*p<max(minimum,spec[j*4])-1.e-8)) {
        day[7]++; day[reduce?29:30]++; return;
      }
      double deal=p;
      if (tape) {
        int pos=((reduce?0:2)*T+i)*N+j;
        deal=tape[pos];
        if (deal<=0.) {
          if (missing && deal<0.) missing[i*N+j]=1;
          day[7]++; day[deal<0?23:32]++; return;
        }
        double lmt=participation*tape[pos+T*N];
        if (lmt+1.e-8<fabs(units)) { day[8]++; day[24]++; }
        if (lmt<fabs(units)) units=copysign(floor(lmt/lot+1.e-8)*lot,units);
        if (!units || (!reduce && fabs(units)*deal<max(minimum,spec[j*4])-1.e-8)) {
          day[7]++; day[31]++; return;
        }
      }
      const double fee=fabs(units)*deal*rate;
      rem[j]=max(0.,rem[j]-fabs(units)*p);
      gross-=fabs(q[j])*p;
      q[j]+=units;
      if (fabs(q[j])<lot*1.e-6) q[j]=0.;
      gross+=fabs(q[j])*p;
      cash-=units*deal+fee; equity-=fee+units*(deal-p);
      day[4]+=fee; day[6]++; day[12]+=fabs(units)*deal;
      record(j,units,deal,fee,1,reduce?1:2);
    };
    settle(1);
    if (active) {
      for (int j:todo) {
        double p=px(0,j), v=q[j]*p;
        if (v!=0. && (goal[j]-v)*v<0.) {
          double desired=goal[j]*v<=0.?0.:goal[j]/p;
          double delta=desired-q[j];
          if (delta*q[j]<0.) fill(j,delta*p,true,desired);
        }
      }
    }
    settle(2);
    if (active) {
      double sum=0.;
      for (int j:todo) {
        double v=q[j]*px(0,j);
        if (v==0. || (goal[j]-v)*v>0) sum+=fabs(goal[j]-v);
      }
      const double scale=min(1.,max(0.,equity-gross)/max(1.e-9,sum)/(1.+.0036*mult+(tape?.021:0.)));
      day[33]=scale;
      for (int j:todo) {
        const double v=q[j]*px(0,j);
        if ((!v || (goal[j]-v)*v>0) && goal[j]) fill(j,(goal[j]-v)*scale,false,0.);
        goal[j]=0.;
      }
    }
    held.clear();
    double mark=0, bad=0, maint=0, leader=0, next=0;
    for (int j:todo) {
      if (!q[j]) continue;
      held.push_back(j);
      const double f=-q[j]*px(q[j]<0?8:6,j);
      cash+=f; day[5]+=f;
      const double v=q[j]*px(1,j), low=q[j]*px(q[j]>0?3:4,j);
      mark+=v; bad+=low; day[v>0?2:3]+=fabs(v); maint+=.05*fabs(low);
      if (-v>leader) { next=leader; leader=-v; }
      else if (-v>next) next=-v;
    }
    double nav=cash+mark, trough=cash+bad;
    day[17]=leader; day[18]=leader+next; day[19]=nav-.05*(day[2]+day[3]);
    day[20]=trough-maint; day[21]=(day[2]+day[3]>nav+1.e-7);
    day[10]=trough;
    if (nav<=0. || (maint>0. && trough<=maint)) { day[11]=1; break; }
    day[0]=nav;
  }
  return n;
}
