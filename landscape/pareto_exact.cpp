// Exact finite skyline; original data are read only on AFS.
// stdin file argv1: uint64 n,k then row-major float64 minimization coordinates.
// output argv2: int64 witness per row (-1=front). No approximate tolerance.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include <cmath>
using namespace std;
int main(int argc,char**argv){
 if(argc!=3)return 2;
 ifstream f(argv[1],ios::binary);uint64_t n,k;f.read((char*)&n,8);f.read((char*)&k,8);
 if(n>1000000||k>100||k==0)return 3;
 vector<double> y(n*k);f.read((char*)y.data(),y.size()*8);if(!f)return 4;
 vector<double> score(n,0),lo(k,INFINITY),hi(k,-INFINITY);
 for(uint64_t i=0;i<n;i++)for(uint64_t j=0;j<k;j++){double v=y[i*k+j];if(!isfinite(v))return 5;lo[j]=min(lo[j],v);hi[j]=max(hi[j],v);}
 for(uint64_t i=0;i<n;i++)for(uint64_t j=0;j<k;j++)score[i]+=(y[i*k+j]-lo[j])/(hi[j]>lo[j]?hi[j]-lo[j]:1);
 vector<int64_t> order(n);iota(order.begin(),order.end(),0);
 stable_sort(order.begin(),order.end(),[&](int64_t a,int64_t b){return score[a]<score[b];});
 auto dom=[&](int64_t a,int64_t b){bool strict=false;for(uint64_t j=0;j<k;j++){double av=y[a*k+j],bv=y[b*k+j];if(av>bv)return false;strict|=av<bv;}return strict;};
 vector<int64_t> front,parent(n,-1);
 for(uint64_t t=0;t<n;t++){
  int64_t x=order[t],w=-1;
  for(auto a:front)if(dom(a,x)){w=a;break;}
  if(w>=0){parent[x]=w;continue;}
  size_t p=0;
  for(auto a:front){if(dom(x,a))parent[a]=x;else front[p++]=a;}
  front.resize(p);front.push_back(x);
  if(t%25000==0)cerr<<"processed="<<t<<" front="<<front.size()<<endl;
 }
 // Resolve all excluded rows to a final survivor, independently checked in Python.
 for(uint64_t i=0;i<n;i++)if(parent[i]>=0){int64_t p=parent[i];uint64_t count=0;while(parent[p]>=0){p=parent[p];if(++count>n)return 6;}parent[i]=p;}
 // Independent final pair audit, no ordering/score pruning or prior witnesses.
 for(size_t i=0;i<front.size();i++)for(size_t j=0;j<i;j++)if(dom(front[i],front[j])||dom(front[j],front[i]))return 7;
 ofstream o(argv[2],ios::binary);o.write((char*)parent.data(),n*8);
 cerr<<"DONE n="<<n<<" front="<<front.size()<<" exact_pair_audit=PASS"<<endl;return 0;
}
