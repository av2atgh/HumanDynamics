#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned long long s=88172645463325252ULL;
static double u(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)/9007199254740992.0;}
int main(int c,char**v){int M=atoi(v[1]),L=atoi(v[2]);double p=atof(v[3]);long T=atol(v[4]);
static long born[5000],h[100001];static int o[5000];int pos[5000];
for(int i=0;i<L-1;i++){pos[i]=i;o[i]=1;born[i]=-1;}
for(long t=0;t<T;t++){int y;do y=u()*M;while(o[y]);o[y]=1;born[y]=t;pos[L-1]=y;int r=0;
if(u()<p){for(int i=1;i<L;i++)if(pos[i]>pos[r])r=i;}else r=u()*L;
int z=pos[r];o[z]=0;if(t>T/10){long w=t-born[z]+1;h[w>100000?100000:w]++;}pos[r]=pos[L-1];}
double n=T-T/10-1;if(c>5)for(int i=5;i<=c-1;i++)printf("%s %.4e\n",v[i],h[atoi(v[i])]/n);else for(int i=1;i<=100000;i++)if(h[i])printf("%d %ld\n",i,h[i]);}
