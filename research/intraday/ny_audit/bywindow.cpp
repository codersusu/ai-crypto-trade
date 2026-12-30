// Stream Bybit's public linear tape. Keep handoff-sized same-side windows.
// A reported RPI match is an observation, never fill capacity for this order.
#include <array>
#include <charconv>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>
#include <algorithm>
using S = std::string_view;
using I = long long;
struct Print { int32_t ms; double price, signed_size; };
struct Bar { double open{},close{},qty{},notional{},rpi{},count{}; };
static_assert(sizeof(Bar)==6*sizeof(double));
struct Window { int side{}; double prior{}; };
[[noreturn]] void fail(const char* x) {
    std::fprintf(stderr,"invalid input: %s\n",x);
    std::exit(2);
}
double number(S field) {
    double x{};
    auto ans=std::from_chars(field.begin(),field.end(),x);
    if(ans.ec!=std::errc{} || ans.ptr!=field.end() || !std::isfinite(x))fail("value");
    return x;
}
int main(int argc,char** argv){
    if(argc!=5) fail("symbol, midnight_ms, decision_ms, side");
    S market=argv[1];
    I midnight=std::atoll(argv[2]), signal=std::atoll(argv[3]);
    int side=std::atoi(argv[4]);
    std::array<Bar,1440> bars{};
    std::array<Window,1440> win{};
    std::vector<Print> kept;
    for(int cut: {1,6,241,242,246,247,421,426,481,486}){
        int j=(signal-midnight)/60000+cut;
        int direction = cut<10 ? side : -side;
        for(int k=0;k<=(cut<10?0:3);k++)win.at(j+k).side=direction;
    }
    char buffer[2048];
    I count=0,rpi=0,pre=0,post=0;
    bool tagged=false,header=false;
    double prev=0;
    while(std::fgets(buffer,sizeof(buffer),stdin)){
        S line(buffer);
        if(line.size()+1>=sizeof(buffer))fail("record length");
        while(!line.empty() && (line.back()=='\r'||line.back()=='\n'))line.remove_suffix(1);
        if(line.empty())continue;
        std::array<S,11> f;
        int k=0;
        for(;;){
            auto pos=line.find(',');
            if(k>=11)fail("fields");
            f[k++]=line.substr(0,pos);
            if(pos==S::npos)break;
            line.remove_prefix(pos+1);
        }
        if(f[0]=="timestamp"){
            if(header||f[2]!="side"||(k!=10&&!(k==11&&f[10]=="RPI")))fail("header");
            tagged=(k==11);
            header=true;
            continue;
        }
        if(!header||k!=10+int(tagged)||f[1]!=market)fail("symbol or length");
        ++count;
        double t=number(f[0]), q=number(f[3]),p=number(f[4]);
        if(t<prev||q<=0||p<=0)fail("not ascending or positive");
        prev=t;
        I stamp=I(std::floor(t*1000+0.0003));
        if(stamp<midnight){++pre;continue;}
        if(stamp>=midnight+86400000){++post;continue;}
        auto& bar=bars[(stamp-midnight)/60000];
        if(!bar.count)bar.open=p;
        bar.close=p;bar.qty+=q;bar.notional+=q*p;++bar.count;
        if(tagged&&f[10]!="0"){
            if(f[10]!="1")fail("RPI");
            ++rpi;bar.rpi+=p*q;
            continue;
        }
        if(stamp<midnight+500)continue;
        auto& w=win[(stamp-midnight-500)/60000];
        if(!w.side||w.prior>=500000)continue;
        int direction=f[2]=="Buy"?1:(f[2]=="Sell"?-1:0);
        if(!direction)fail("side");
        if(direction==w.side){
            kept.push_back({int32_t(stamp-signal),p,direction*q});
            w.prior+=p*q;
        }
    }
    if(!count||std::ferror(stdin))fail("empty");
    if(std::fwrite(bars.data(),sizeof(Bar),1440,stdout)!=1440)fail("write");
    for(auto x:kept){
        if(!std::fwrite(&x.ms,4,1,stdout)||!std::fwrite(&x.price,8,1,stdout)||!std::fwrite(&x.signed_size,8,1,stdout))fail("write ticks");
    }
    std::fprintf(stderr,"%lld %lld %lld %lld %d %zu\n",count,rpi,pre,post,int(tagged),kept.size());
}
