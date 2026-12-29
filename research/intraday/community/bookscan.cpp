// Read uncompressed USD-M bookTicker or Tardis book_ticker from stdin.
// Last published vs last matched at each target are deliberately distinct.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using I = long long;
constexpr I sec = 1000000, minute = 60*sec, day = 1440*minute;
constexpr int K = 62;
struct Level {
    I t = 0, e = 0, seq = 0;
    double b = 0, B = 0, a = 0, A = 0;
};
[[noreturn]] void fail(const char* x) {
    std::fprintf(stderr,"bad quote record: %s\n",x);
    std::exit(2);
}
template<class T> T readn(const char*& p, const char* end) {
    T v{};
    auto r=std::from_chars(p,end,v);
    if(r.ec!=std::errc{} || r.ptr==p || r.ptr>end ||
       (r.ptr<end && *r.ptr!=',' && *r.ptr!='\r' && *r.ptr!='\n')) fail("field");
    p=r.ptr+1;
    return v;
}
inline void update(Level& y, const Level& x, bool pub) {
    I a=pub?y.e:y.t,b=pub?x.e:x.t;
    if (b>a || (b==a && x.seq>y.seq)) y=x;
}
int main(int argc, char** argv) {
    if(argc!=3) return 1;
    I t0=std::stoll(argv[1])*1000;
    const bool external=std::stoi(argv[2])!=0;
    std::vector<Level> phys(K*1440),dec(1440);
    I lines=0,bad=0,reverse=0,repeated=0,outside=0,prev=0,prev_u=0,valid=0;
    char line[2048];
    while(std::fgets(line,sizeof(line),stdin)){
        const char* p=line;const char* end=p+std::strlen(line);
        if(lines==0 && (!std::strncmp(line,"update_id,",10) || !std::strncmp(line,"exchange,",9)))continue;
        if(!std::strchr(line,'\n') && !std::feof(stdin))fail("oversize");
        ++lines;
        Level x;
        if (!external){
            x.seq=readn<I>(p,end);
            x.b=readn<double>(p,end);x.B=readn<double>(p,end);
            x.a=readn<double>(p,end);x.A=readn<double>(p,end);
            x.t=readn<I>(p,end)*1000;
            x.e=readn<I>(p,end)*1000;
        }else{
            for(int i=0;i<2;++i){auto next=std::strchr(p,','); if(!next)fail("no symbol");p=next+1;}
            x.seq=lines;
            x.t=readn<I>(p,end);x.e=readn<I>(p,end);
            if(std::strstr(p,",,") || *p==','){++bad; continue;}
            x.A=readn<double>(p,end);x.a=readn<double>(p,end);
            x.b=readn<double>(p,end);x.B=readn<double>(p,end);
        }
        if(!(x.t>0 && x.e>0 && x.a>x.b && x.b>0 && x.A>0 && x.B>0 &&
             std::isfinite(x.a+x.b+x.A+x.B))){
            ++bad; continue;
        }
        if(x.t<prev)++reverse;
        if(x.seq==prev_u)++repeated;
        prev=x.t;prev_u=x.seq;
        if (x.t<t0-sec*10 || x.t>=t0+day) {++outside; continue;}
        ++valid;
        I t=std::max<I>(0,x.t-t0),d=t/minute,f=t%minute;
        I j= d*K;
        j+=(f==0?0:(f<=100000?1:(f<=500000?2:2+(f+sec-1)/sec)));
        if(j<I(phys.size()))update(phys[j],x,false);
        // Both event and receive clocks must be no later than cutoff.
        x.e=std::max(x.t,x.e);
        I i=std::max<I>(0,x.e-t0-900000+minute-1)/minute;
        if(i<1440)update(dec[i],x,true);
    }
    if(std::ferror(stdin) || !lines || !valid)fail("empty");
    std::vector<std::array<double,6>> out;
    auto emit=[&](const std::vector<Level>& src,bool known) {
        Level best;
        for(auto& x:src) {
            if(x.t) update(best,x,known);
            out.push_back({double(best.t),double(best.e),best.b,best.B,best.a,best.A});
        }
    };
    emit(phys,false);emit(dec,true);
    if(std::fwrite(out.data(),sizeof(out[0]),out.size(),stdout)!=out.size())return 2;
    std::fprintf(stderr,"%lld %lld %lld %lld %lld %lld\n",lines,valid,bad,reverse,repeated,outside);
    return 0;
}
