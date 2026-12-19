// PRE 2006 Sec VII: L recurrent task categories, nA of them effortful; execute highest priority w.p. p, random otherwise; redraw priority of executed task
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static unsigned long s=88172645463325252UL;static double u(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*0x1p-53;}
int main(int c,char**v){int L=atoi(v[1]),nA=atoi(v[2]);double p=atof(v[3]);long T=200000000;double x[64];for(int i=0;i<L;i++)x[i]=u();
static double h[2][2000];int st=-1;long run=0;
for(long t=0;t<T;t++){int b=0;if(u()<p){for(int i=1;i<L;i++)if(x[i]>x[b])b=i;}else b=u()*L;x[b]=u();int a=b<nA;if(a==st)run++;else{if(st>=0&&t>1000000&&run<2000)h[st][run]++;st=a;run=1;}}
for(int k=0;k<2;k++){double n=0;for(int i=0;i<2000;i++)n+=h[k][i];printf("%s ",k?"ACT ":"REST");
int e[]={1,2,4,8,16,32,64,128,256,512};double pr=0;for(int j=0;j<9;j++){double w=0;for(int i=e[j];i<e[j+1];i++)w+=h[k][i];w/=n*(e[j+1]-e[j]);if(j&&w>0)printf("%.2f ",log2(pr/w));pr=w;}printf(" P1=%.2f\n",h[k][1]/n);}}
