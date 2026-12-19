/* queue with imperfections. args: M L p sigma(levels) w(relax prob/cycle/particle) T seed
   removal: prob 1-p random, else argmax(z+sigma*gauss). relaxation: hop to nearest empty level below.
   prints "tau count" of completed occupation times; stderr: mean, P1 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static unsigned long long s;
static double u(){s^=s<<13;s^=s>>7;s^=s<<17;return ((s>>11)+.5)/9007199254740992.0;}
static double g(){return sqrt(-2*log(u()))*cos(6.283185307179586*u());}
static int o[100000],pos[1000];static long born[100000],h[1000001];
int main(int c,char**v){int M=atoi(v[1]),L=atoi(v[2]);double p=atof(v[3]),sg=atof(v[4]),w=atof(v[5]);long T=atol(v[6]);
s=88172645463325252ULL+7919*atol(v[7]);for(int i=0;i<100;i++)u();
for(int i=0;i<L-1;i++){pos[i]=i;o[i]=1;}
for(long t=0;t<T;t++){int y;do y=u()*M;while(o[y]);o[y]=1;born[y]=t;pos[L-1]=y;int r=0;
 if(u()<p){double b=-1e300;for(int i=0;i<L;i++){double e=pos[i]+(sg>0?sg*g():0);if(e>b){b=e;r=i;}}}else r=u()*L;
 int z=pos[r];o[z]=0;long d=t-born[z]+1;if(t>T/10)h[d>1000000?1000000:d]++;pos[r]=pos[L-1];
 if(w>0)for(int i=0;i<L-1;i++)if(u()<w){int q=pos[i]-1;while(q>=0&&o[q])q--;if(q>=0){d=t-born[pos[i]]+1;if(t>T/10)h[d>1000000?1000000:d]++;o[pos[i]]=0;o[q]=1;born[q]=t+1;pos[i]=q;}}
}
for(int i=1;i<=1000000;i++)if(h[i])printf("%d %ld\n",i,h[i]);}
