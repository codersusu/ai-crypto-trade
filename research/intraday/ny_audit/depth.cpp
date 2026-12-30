// Verify public OKX books-l2 400 depth updates. Consume tar's single stdout
// member. A timestamped quote is the last event at or before that timestamp.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <stdexcept>
#include <vector>

using I=std::int64_t;
struct Level{double qty;int orders;};
// Negative keys sort bids in descending order.
using Side=std::map<I,Level>;
template<class T> T number(const char*& p,const char *end){
    if(p>=end|| *p!='"')throw std::runtime_error("opening quote");
    T v{};auto r=std::from_chars(p+1,end,v);
    if(r.ec!=std::errc{}||r.ptr>=end||*r.ptr!='"')throw std::runtime_error("field");
    p=r.ptr+1;
    return v;
}
const char* start(const char* line,const char* key){
    const char* p=std::strstr(line,key);
    if(!p)throw std::runtime_error(key);
    return p+std::strlen(key);
}
void expect(const char*& p,const char* end,char field){
    if(p>=end||*p++!=field)throw std::runtime_error("separator");
}
void edit(Side& side,int mult,const char* p,const char* end,I& changes,I& cuts){
    while(p<end&&*p=='['){
        ++p;
        double px=number<double>(p,end);expect(p,end,',');
        double quantity=number<double>(p,end);expect(p,end,',');
        int orders=number<int>(p,end);expect(p,end,']');
        if(!(px>0&&quantity>=0&&orders>=0))throw std::runtime_error("bad level");
        I price=std::llround(px*1e4)*mult;
        if(std::abs(price-px*1e4*mult)>1e-4)throw std::runtime_error("precision");
        if(quantity==0)side.erase(price);
        else side[price]={quantity,orders};
        ++changes;
        if(p<end&&*p==',')++p;
    }
    expect(p,end,']');
    while(side.size()>400){side.erase(--side.end());++cuts;}
}
void levels(const Side& side,int sign,I time,I observed,int valid){
    int i=0;
    for(const auto& [key,v]:side){
        std::cout<<time<<','<<observed<<','<<valid<<','<<sign<<','<<++i<<','
           <<std::abs(key)/1e4<<','<<v.qty<<','<<v.orders<<'\n';
    }
}
int main(int argc,char **argv){
    if(argc<3)return 1;
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);std::cout.precision(17);
    std::string pair=std::string("\"instId\":\"")+argv[1]+"\"";
    std::vector<I> targets;
    for(int i=2;i<argc;++i)targets.push_back(std::stoll(argv[i]));
    std::sort(targets.begin(),targets.end());
    I lines=0,snap=0,changes=0,cuts=0,crossed=0,undersized=0,first=0,last=0,longest=0,longgaps=0;
    size_t index=0;
    Side ask,bid;
    bool ok=false;
    std::string line;
    while(std::getline(std::cin,line)){
        const char* p=line.c_str();const char* end=p+line.size();
        if(line.find(pair)==std::string::npos)throw std::runtime_error("instrument mismatch");
        auto ts=start(p,"\"ts\":");
        I stamp=number<I>(ts,end);
        if(stamp<last)throw std::runtime_error("reversed timestamps");
        while(index<targets.size()&&stamp>targets[index]){
            if(last==0)throw std::runtime_error("no prior snapshot");
            levels(bid,-1,targets[index],last,ok);
            levels(ask,1,targets[index],last,ok);
            ++index;
        }
        if(!lines)first=stamp;
        else{longest=std::max(longest,stamp-last);longgaps+=stamp-last>1000;}
        auto action=start(p,"\"action\":\"");
        if(!std::strncmp(action,"snapshot\"",9)){ask.clear();bid.clear();++snap;}
        else if(!snap||std::strncmp(action,"update\"",7))throw std::runtime_error("action");
        edit(ask,1,start(p,"\"asks\":["),end,changes,cuts);
        edit(bid,-1,start(p,"\"bids\":["),end,changes,cuts);
        ok=!ask.empty()&&!bid.empty()&&-bid.begin()->first<ask.begin()->first;
        crossed+=!ok;
        undersized+=ask.size()!=400||bid.size()!=400;
        ++lines;
        last=stamp;
    }
    if(index!=targets.size()||!snap)return 3;
    std::cerr<<lines<<' '<<snap<<' '<<first<<' '<<last<<' '<<changes<<' '<<cuts
        <<' '<<crossed<<' '<<undersized<<' '<<longest<<' '<<longgaps<<'\n';
}
