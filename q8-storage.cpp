// Standalone CPU diagnostic. Codec libraries are not linked into the server.
#include <lz4.h>
#include <zstd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;
struct Codec {
    bool zstd;
    long long bytes=0, raw=0;
    double seconds=0;
    void test(const char *src,int n) {
        std::vector<char> packed(zstd ? ZSTD_compressBound(n) : LZ4_compressBound(n));
        size_t len=zstd ? ZSTD_compress(packed.data(),packed.size(),src,n,1)
                        : LZ4_compress_default(src,packed.data(),n,int(packed.size()));
        if(!len || ZSTD_isError(len)) std::abort();
        // Raw fallback for incompressible chunks. Ignore offset table and copy cost.
        if(len>=size_t(n)) { bytes+=n; raw+=n; return; }
        bytes+=len;
        std::vector<char> tmp(n);
        double times[3];
        for(auto &t:times) {
            auto start=Clock::now();
            auto size=zstd ? ZSTD_decompress(tmp.data(),n,packed.data(),len)
                           : size_t(LZ4_decompress_safe(packed.data(),tmp.data(),int(len),n));
            t=std::chrono::duration<double>(Clock::now()-start).count();
            if(size!=size_t(n) || std::memcmp(src,tmp.data(),n)) std::abort();
        }
        std::sort(times,times+3);
        seconds+=times[1];
    }
    void print(long long n) const {
        printf("%s bytes=%lld raw=%lld saving=%.4f%% decode_ms=%.3f\n",
               zstd?"Zstd-1":"LZ4",bytes,raw,100.*(n-bytes)/n,seconds*1000);
    }
};
static double entropy(const long long *counts,int size,double total) {
    double bits=0;
    for(int i=0;i<size;++i) if(counts[i]) bits+=counts[i]*std::log2(total/counts[i]);
    return bits/total;
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    FILE *f=std::fopen(argv[1],"rb");
    if(!f) return 1;
    Codec codecs[]={{false},{true}};
    static long long q[256],scale[65536];
    long long off,n,blocks=0,outside=0,zero=0;
    int matrices=0;
    std::vector<unsigned char> data(34*32768);
    while(std::cin>>off>>n) {
        if(n<=0 || off<0 || fseeko(f,off,SEEK_SET)) return 1;
        ++matrices;
        blocks+=n;
        while(n>0) {
            int m=int(std::min(n,32768LL));
            if(std::fread(data.data(),34,m,f)!=size_t(m)) return 1;
            for(int i=0;i<m;++i) {
                auto *p=data.data()+34*i;
                int d=p[0]+256*p[1];
                ++scale[d];
                zero+=(d&32767)==0;
                for(int j=2;j<34;++j) {
                    ++q[p[j]];
                    outside+=p[j]>=64 && p[j]<192;
                }
            }
            for(auto &codec:codecs) codec.test(reinterpret_cast<const char *>(data.data()),34*m);
            n-=m;
        }
    }
    std::fclose(f);
    if(!blocks || !std::cin.eof()) return 1;
    printf("matrices=%d blocks=%lld bytes=%lld zero_scale=%lld outside_int7=%.4f%%\n",
           matrices,blocks,blocks*34,zero,100.*outside/(32*blocks));
    printf("bits_per_symbol q=%.5f scale=%.5f LZ4=%s Zstd=%s\n",
           entropy(q,256,blocks*32),entropy(scale,65536,blocks),LZ4_versionString(),ZSTD_versionString());
    for(auto &codec:codecs) codec.print(blocks*34);
}
