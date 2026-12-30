// A streaming decoder for the public Binance USD-M daily trades CSV.
// No price interpolation. Only safe to use when the archive checksum verifies.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using i64 = std::int64_t;

template <class T> bool field(const char *&p, const char* e, T& out){
    auto r=std::from_chars(p,e,out);
    if(r.ec!=std::errc{} || r.ptr>=e || *r.ptr!=',') return false;
    p=r.ptr+1;
    return true;
}
struct Candle {
    double o=0,h=0,l=0,c=0,v=0,q=0,n=0,V=0,Q=0;
    void update(double px,double amount,bool buy) {
        if(!n)o=h=l=px;
        c=px; h=std::max(px,h);l=std::min(px,l);
        v+=amount;q+=amount*px;++n;
        if(buy){V+=amount;Q+=amount*px;}
    }
};
static_assert(sizeof(Candle)==9*sizeof(double));
struct Window{
    int minute=0,sign=0;
    double sum=0,late=0,post2=0,sz=0;
    i64 count=0;
};
int main(int argc, char **argv){
    if(argc!=6)return 2;
    const i64 begin=std::stoll(argv[1]),signal=std::stoll(argv[2]);
    const int direction=std::stoi(argv[3]);
    const double limit=std::stod(argv[4]);
    std::ofstream out(argv[5],std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    std::array<Candle,1440> bars{};
    std::vector<Window> windows;
    std::array<std::vector<int>,1440> ids;
    for(int k: {0,1,6,241,242,246,247,421,426,481,486}){
        int j=int((signal-begin)/60000)+k;
        if(j<0 || j+1>=1440)return 5;
        ids[j].push_back(windows.size());
        ids[j+1].push_back(windows.size());
        windows.push_back({k,k<10?direction:-direction});
    }
    i64 lines=0,bad=0,pre=0,post=0,gap=0,gap_count=0,back=0,dupes=0,reversed=0;
    i64 prev=-1,prior_ts=0,first=0,max_gap_ms=0,kept=0;
    char line[1024];
    std::setvbuf(stdin,nullptr,_IOFBF,1024*1024);
    while(std::fgets(line,sizeof(line),stdin)){
        if(!lines && std::strncmp(line,"id,",3)==0)continue;
        ++lines;
        const char* p=line;const char* e=p+std::strlen(p);
        i64 id=0,ts=0;double price=0,qty=0,q=0;
        if(!field(p,e,id)||!field(p,e,price)||!field(p,e,qty)||!field(p,e,q)||!field(p,e,ts)||
           !(*p=='f'||*p=='F'||*p=='t'||*p=='T')||!(price>0)||!(qty>0)||
           !std::isfinite(price+qty+q)||q<0){++bad;continue;}
        if(ts<begin){++pre;continue;}
        if(ts>=begin+86400000){++post;continue;}
        if(prev>=0){
            if(id>prev+1){gap+=id-prev-1;++gap_count;}
            if(id<prev)++back;
            if(id==prev)++dupes;
            if(ts<prior_ts)++reversed;
            max_gap_ms=std::max(max_gap_ms,ts-prior_ts);
        }else first=id;
        prev=id;prior_ts=ts;
        int minute=int((ts-begin)/60000);
        const int sign=(*p=='f'||*p=='F')?1:-1;
        bars[minute].update(price,qty,sign==1);
        bool save=false;
        for(int i:ids[minute]){
            auto& w=windows[i];
            i64 elapsed=ts-signal-w.minute*60000LL;
            if(sign!=w.sign||elapsed<0||elapsed>=62000)continue;
            if(elapsed<60000){
                save|=w.sum<limit;
                w.sum+=price*qty;
            }
            if(elapsed>=500 && elapsed<60500){
                save|=w.late<limit;
                w.late+=price*qty;w.sz+=qty;w.count++;
            }
            if(elapsed>=2000){
                save|=w.post2<limit;
                w.post2+=price*qty;
            }
        }
        if(save){
            ++kept;
            std::int32_t stamp=std::int32_t(ts-signal);
            double signed_qty=sign*qty;
            out.write(reinterpret_cast<char*>(&stamp),4);
            out.write(reinterpret_cast<char*>(&price),8);
            out.write(reinterpret_cast<char*>(&signed_qty),8);
        }
    }
    if(ferror(stdin)||!lines)return 3;
    out.write(reinterpret_cast<char*>(bars.data()),sizeof(bars));out.close();
    std::cout.precision(17);
    std::cout<<lines<<" "<<bad<<" "<<pre<<" "<<post<<" "<<gap<<" "<<gap_count
             <<" "<<back<<" "<<dupes<<" "<<reversed<<" "<<first<<" "<<prev<<" "<<max_gap_ms<<" "<<kept<<"\n";
    for(const auto& w:windows)
        std::cout<<w.minute<<" "<<w.sign<<" "<<w.sum<<" "<<w.late<<" "<<w.post2<<" "<<w.sz<<" "<<w.count<<"\n";
}
