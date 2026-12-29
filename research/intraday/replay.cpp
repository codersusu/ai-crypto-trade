// Public, offline replay only. The order clock and the market clock are separate.
// g++ -O3 -std=c++17 -fPIC -shared replay.cpp -o cache/replay.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using std::isfinite;
using std::max;
using std::min;
using i64 = int64_t;
constexpr int N = 36;
constexpr int M = 1440;
constexpr int B = M / 5;
constexpr int S = M / 15;
constexpr double NANV = std::numeric_limits<double>::quiet_NaN();

enum Daily {
    nav, cash_end, price, friction, fee, receipts, payments, penalty, turnover,
    shortfall, requested, submitted, opened, closed, partial_entry, partial_exit,
    noquote, no_volume, min_reject, step_reject, busy, capped, exit_retry,
    forced, mark_missing, funding_fallback, outage_skips, exposure, max_exposure,
    worst_margin, worst_two, worst_all, worst_one, bar_dd, stress_dd, max_duration,
    long_count, short_count, funding_events, open_end, peak_equity, capacity_cut,
    NDAY
};
enum Record {
    minute, action, row, signed_qty, execution, cost, flow, request, step,
    reference, prev_equity, rate, NREC
};

struct Market {
    int nr;
    const int32_t *ranks;   // day x 36 -> cell
    const int32_t *info;    // cell x (calendar day, stable identity id)
    const double *rules;    // cell x (prior step, minimum notional, max base)
    const double *tape;     // (cell, minute, open / VWAP / close / quantity)
    const double *five;     // (cell, bar, aggregate)
    const double *mark;     // (cell, bar, OHLC)
    const double *fund;     // (cell, hour, rate / offset ms)
    const int8_t *signals;  // (day, slot, rank)
    const int8_t *outages;
    const double *direct;   // (cell, hour) optional actual funding mark

    const int32_t *hours;   // (cell, restrict new orders / automatic settlement)
    bool restricted(int r, int tm) const { return hours && tm >= hours[2*r]; }
    bool expired(int r, int tm) const { return hours && tm >= hours[2*r+1]; }

    int id(int r) const { return info[r*2+1]; }
    bool next(int r, int d) const {
        return r+1<nr && info[(r+1)*2]==d && id(r)==id(r+1);
    }
    const double *bar(int r, int b) const { return mark+(i64(r)*B+b)*4; }
    const double *trade(int r, int u) const { return tape+(i64(r)*M+u)*4; }
    double extreme(int r,int b,int side,double fallback,double *day) const {
        auto z=bar(r,b);
        double p=z[side>0?2:1];
        if (p>0) return p;
        day[mark_missing]++;
        double alt=five[(i64(r)*B+b)*8+(side>0?6:7)];
        return alt>0?alt:fallback;
    }
};

struct Config {
    int first,stop,hold,delay,funding_mode;
    double friction_rate,participation;
    bool severe;
    int benchmark;  // 0 adverse; 1 first print; 2 VWAP
};

struct Lot {
    int r, side, start, due;
    i64 units;
    double grid, last, adverse;
    double qty() const { return units*grid*side; }
};

struct Bound {
    // At every bar allow each fill to range independently from zero to
    // complete, even when some combinations would be mutually exclusive.
    double equity, gross=0, shorts=0, top=0, second=0;
    explicit Bound(double start_cash): equity(start_cash) {}
    void add(double q, double bad) {
        double n=std::abs(q)*bad;
        gross+=n;
        if (q<0) {
            shorts+=n;
            if (n>top) { second=top; top=n; }
            else second=max(second,n);
        }
    }
    void order(double dq,double px,double bad,double fees) {
        equity+=min(0.0,dq*(bad-px))-fees;
    }
    void measure(double prev,double peak,double *day) const {
        double head=equity-.05*gross;
        day[worst_margin]=min(day[worst_margin],head/prev);
        day[worst_two]=min(day[worst_two],(head-5.25*(top+second))/prev);
        day[worst_all]=min(day[worst_all],(head-2.10*shorts)/prev);
        day[worst_one]=min(day[worst_one],(head-1.05*11.31*top)/prev);
        day[stress_dd]=max(day[stress_dd],1-equity/peak);
    }
};

struct Logger {
    double *buf;
    int limit,used=0;
    void put(int m,int act,int r,double delta,double px,double fees,double amount,
             double req,double grid,double ref,double eq,double fr=0) {
        if (!limit) return;
        if (used<limit) {
            const double v[NREC]={double(m),double(act),double(r),delta,px,fees,amount,
                                  req,grid,ref,eq,fr};
            std::copy(v,v+NREC,buf+i64(used)*NREC);
        }
        ++used;
    }
};

static i64 floor_units(double value,double grid) {
    if (!(value>0 && grid>0)) return 0;
    return i64(std::floor(min(value/grid,1e16)+1e-10));
}

struct Ledger {
    const Market &a;
    const Config &c;
    Logger &log;
    double cash=1000,high=1000;
    std::vector<Lot> lots;
    double *day=nullptr;

    double equity() const {
        double e=cash;
        for (auto &p:lots) e+=p.qty()*p.last;
        return e;
    }
    void terminal(int now,Lot &p) {
        double q=p.qty();
        double lost=std::abs(q)*p.last*(c.severe?(q>0?1.:5.):.05);
        log.put(now,4,p.r,-q,p.last,lost,0,std::abs(q),p.grid,p.last,equity());
        cash+=q*p.last-lost;
        day[penalty]+=lost;
        day[forced]++;
        day[max_duration]=max(day[max_duration],double(now-p.start));
        p.units=0;
    }
    void settle(int tm,int b,Lot &p,Bound &bound) {
        auto f=a.fund+(i64(p.r)*24+b/12)*2;
        if (!isfinite(*f)) return;
        double px=a.bar(p.r,b)[0];
        if (c.funding_mode==3 && a.direct) {
            double direct=a.direct[p.r*24+b/12];
            if (direct>0) px=direct;
        }
        if (!(px>0)) { px=p.last; day[funding_fallback]++; }
        double x=-p.qty()*px*f[0];
        if (c.funding_mode==1) x=0;
        if (c.funding_mode==2 && x>0) x=0;
        log.put(tm,3,p.r,0,px,0,x,std::abs(p.qty()),p.grid,p.last,equity(),f[0]);
        cash+=x;
        bound.equity+=min(x,0.);
        day[x>0?receipts:payments]+=std::abs(x);
        day[funding_events]++;
    }
    void fill(int tm,Lot &p,i64 n,bool open,const double *bar,Bound &bound,
              double want,double prev) {
        double q=n*p.grid*p.side*(open?1.:-1.);
        double px=c.benchmark==1?bar[0]:c.benchmark==2?bar[1]:
            (q>0?max(bar[0],bar[1]):min(bar[0],bar[1]));
        double notional=std::abs(q)*px;
        double fees=notional*c.friction_rate;
        log.put(tm,open?1:2,p.r,q,px,fees,0,want,p.grid,bar[0],prev);
        cash-=q*px+fees;
        day[friction]+=fees;
        day[fee]+=notional*min(.0005,c.friction_rate);
        day[turnover]+=notional;
        day[shortfall]+=q*(px-bar[0]);
        bound.order(q,px,p.adverse,fees);
        if (open) {
            bound.add(q,p.adverse);
            p.last=px;
            p.units=n;
            day[opened]++;
            day[p.side>0?long_count:short_count]++;
        } else {
            p.units-=n;
            if (p.units) day[partial_exit]++;
            else day[closed]++;
            day[max_duration]=max(day[max_duration],double(tm-p.start));
        }
    }
    void close_due(int u,int tm,bool halted,Bound &bound,double prev) {
        for (auto &p:lots) {
            if (p.due>tm) continue;
            if (p.due<tm) day[exit_retry]++;
            if (halted) { day[outage_skips]++; continue; }
            auto bar=a.trade(p.r,u);
            auto before=bar-4;
            if (!(bar[1]>0 && before[2]>0)) { day[noquote]++; continue; }
            double cap=min(bar[3],before[3])*c.participation;
            auto n=min(p.units,floor_units(cap,p.grid));
            if (!n) { day[no_volume]++; continue; }
            fill(tm,p,n,false,bar,bound,std::abs(p.qty()),prev);
        }
    }
    void remove_flat() {
        lots.erase(std::remove_if(lots.begin(),lots.end(),[](auto &p){return !p.units;}),lots.end());
    }
    void attempt(int d,int u,int tm,int b,const int8_t *sig,Bound &bound,double prev) {
        // Old positions, including exits due now, reserve slots until next minute.
        // Neither the fill price nor the filled volume decides the next selection.
        int side_count[]={0,0};
        double used=0;
        int previous=int(lots.size());
        for (int j=0;j<previous;++j) {
            const auto &p=lots[j];
            ++side_count[p.side>0];
            used+=std::abs(p.qty())*p.last;
        }
        for (int k=0;k<N;++k) {
            int side=sig[k];
            if (!side) continue;
            day[requested]++;
            if (a.outages[d]) { day[outage_skips]++; continue; }
            int r=a.ranks[d*N+k];
            if (a.restricted(r,tm)) continue;
            bool occupied=false;
            for (int j=0;j<previous;++j)
                if (a.id(lots[j].r)==a.id(r)) occupied=true;
            if (occupied) { day[busy]++; continue; }
            double budget=min(.05*prev,.40*prev-used);
            if (side_count[side>0]>=4 || budget<1e-8) { day[capped]++; continue; }
            side_count[side>0]++;
            used+=budget;
            auto rule=a.rules+3*r;
            auto bar=a.trade(r,u);
            auto before=bar-4;
            double grid=rule[0];
            if (!(before[2]>0 && before[3]>0)) { day[noquote]++; continue; }
            if (!(grid>0)) { day[step_reject]++; continue; }
            double target=min(budget/before[2],rule[2]);
            double available=min(target,before[3]*c.participation);
            if (available<target) day[capacity_cut]++;
            i64 want=floor_units(available,grid);
            if (!want) { day[step_reject]++; continue; }
            if (want*grid*before[2]+1e-9<rule[1]) { day[min_reject]++; continue; }
            day[submitted]++;
            if (!(bar[1]>0)) { day[noquote]++; continue; }
            i64 got=min(want,floor_units(bar[3]*c.participation,grid));
            if (!got) { day[no_volume]++; continue; }
            if (got<want) day[partial_entry]++;
            Lot p{r,side,tm,tm+c.hold,0,grid,before[2],a.extreme(r,b,side,before[2],day)};
            fill(tm,p,got,true,bar,bound,want*grid,prev);
            lots.push_back(p);
        }
    }
    int run(double *out) {
        lots.reserve(8);
        for (int d=c.first;d<c.stop;++d) {
            day=out+i64(d-c.first)*NDAY;
            std::fill(day,day+NDAY,0.);
            day[worst_margin]=day[worst_two]=day[worst_all]=day[worst_one]=1;
            double start=equity();
            for (auto &p:lots) {
                if (a.next(p.r,d)) ++p.r;
                else terminal(d*M,p);
            }
            remove_flat();
            if (!(start>0)) return -2;
            for (int b=0;b<B;++b) {
                int base=b*5,now=d*M+base;
                const int8_t *sig=nullptr;
                if (base%15==5*(c.delay/5) && now+c.delay%5<c.stop*M-255) {
                    const auto *s=a.signals+((i64(d)*S+base/15)*N);
                    for (int k=0;k<N;++k) if (s[k]) { sig=s; break; }
                }
                if (!sig && lots.empty()) continue;
                // The exchange, not a market order, terminates any remaining
                // position. Value on the preceding mark, without a post-stop
                // print or an additional funding payment at that instant.
                if (a.hours && !lots.empty()) {
                    bool expired=false;
                    for (auto &p:lots) {
                        if (a.expired(p.r,now)) { terminal(now,p); expired=true; }
                    }
                    if (expired) remove_flat();
                }
                double before=equity();
                if (!(before>0)) return -3;
                Bound bound(cash);
                bool exits=false;
                for (auto &p:lots) {
                    p.adverse=a.extreme(p.r,b,p.side,p.last,day);
                    bound.equity+=p.qty()*p.adverse;
                    bound.add(p.qty(),p.adverse);
                    if (b%12==0) settle(now,b,p,bound);
                    exits|=(p.due<now+5);
                }
                if (sig || exits) {
                    // Compute both exits and new orders using the state before
                    // this minute's fills. Independent instruments may be offsetting.
                    for (int h=0;h<5;++h) {
                        if (!(exits || (sig && h==c.delay%5))) continue;
                        double prev=equity();
                        if (!(prev>0)) return -4;
                        if (sig && h==c.delay%5) attempt(d,base+h,now+h,b,sig,bound,prev);
                        if (exits) close_due(base+h,now+h,a.outages[d],bound,prev);
                        remove_flat();
                    }
                }
                bound.measure(before,high,day);
                double gross=0;
                for (auto &p:lots) {
                    auto mark=a.bar(p.r,b);
                    if (mark[3]>0) p.last=mark[3];
                    else {
                        double fallback=a.trade(p.r,base+4)[2];
                        if (fallback>0) p.last=fallback;
                    }
                    gross+=std::abs(p.qty())*p.last;
                }
                double end=equity();
                if (!(end>0 && isfinite(end))) return -5;
                high=max(high,end);
                day[bar_dd]=max(day[bar_dd],1-end/high);
                day[exposure]+=gross/end/B;
                day[max_exposure]=max(day[max_exposure],gross/end);
            }
            if (d==c.stop-1) {
                for (auto &p:lots) terminal((d+1)*M-1,p);
                remove_flat();
            }
            day[nav]=equity();
            day[cash_end]=cash;
            day[open_end]=lots.size();
            day[peak_equity]=high;
            day[price]=day[nav]-start+day[friction]+day[penalty]+day[payments]-day[receipts];
            day[bar_dd]=max(day[bar_dd],1-day[nav]/high);
            if (!(day[nav]>0)) return -6;
        }
        return log.used;
    }
};

extern "C" int replay(int nr,const int32_t *ranks,const int32_t *info,const double *rules,
    const double *tape,const double *five,const double *mark,const double *fund,
    const int8_t *signals,const int8_t *outages,const double *direct,
    const int32_t *hours,
    int first,int stop,int hold,int delay,int funding_mode,double friction_rate,
    double participation,int severe,int benchmark,double *out,double *records,int nmax,
    int nday,int nrec) {
    if (nday!=NDAY || nrec!=NREC || delay<1 || delay>=15 || benchmark<0 || benchmark>2 || stop<=first) return -1;
    Market a{nr,ranks,info,rules,tape,five,mark,fund,signals,outages,direct,hours};
    Config c{first,stop,hold,delay,funding_mode,friction_rate,participation,
             bool(severe),benchmark};
    Logger log{records,nmax};
    Ledger account{a,c,log,1000,1000,{},nullptr};
    return account.run(out);
}
