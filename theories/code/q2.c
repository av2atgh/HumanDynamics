// mode 0: one agent, active task priority = u^s (s>1: effort lowers priority), L-1 rest tasks, random choice w.p. 1-p
// mode 1: Oliveira-Vazquez pair: I executed only if both select it; otherwise both execute O (max of L-1). random choice w.p. 1-p per agent
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static unsigned long s=88172645463325252UL;static double u(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*0x1p-53;}
static double h[2][4000];
int main(int c,char**v){int mode=atoi(v[1]),L=atoi(v[2]);double p=atof(v[3]),e1=atof(v[4]);long T=100000000;double x[64],I[2],O[2];
for(int i=0;i<L;i++)x[i]=u();for(int j=0;j<2;j++){I[j]=u();O[j]=pow(u(),1./(L-1));}
int st=-1;long run=0;for(long t=0;t<T;t++){int a;
if(!mode){int b=0;if(u()<p){for(int i=1;i<L;i++)if(x[i]>x[b])b=i;}else b=u()*L;x[b]=b?u():pow(u(),e1);a=b==0;}
else{int w[2];for(int j=0;j<2;j++)w[j]=u()<p?I[j]>O[j]:u()*L<1;a=w[0]&&w[1];for(int j=0;j<2;j++){if(a)I[j]=pow(u(),e1);else O[j]=pow(u(),1./(L-1));}}
if(a==st)run++;else{if(st>=0&&t>1000000&&run<4000)h[st][run]++;st=a;run=1;}}
for(int k=0;k<2;k++){double n=0;for(int i=0;i<4000;i++)n+=h[k][i];printf("%s ",k?"ACT ":"REST");double pr=0;for(int j=0;j<9;j++){double w=0;int a=1<<j;for(int i=a;i<2*a;i++)w+=h[k][i];if(w<20)break;w/=n*a;if(j)printf("%.2f ",log2(pr/w));pr=w;}printf(" P1=%.2f\n",h[k][1]/n);}}
