/* Independent thermal escape with fixed L and instantaneous random reloading, seen in escape events.
   args M L W/kT T mode(0 hist of tau; 1 occupation) ; jump chain: atom j leaves with prob lambda_j/sum. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static unsigned long long s=88172645463325252ULL;static double u(){s^=s<<13;s^=s>>7;s^=s<<17;return ((s>>11)+.5)/9007199254740992.0;}
static int o[5000],pos[5000];static long born[5000],h[2000001];static double lam[5000],occ[5000];
int main(int c,char**v){int M=atoi(v[1]),L=atoi(v[2]);double W=atof(v[3]);long T=atol(v[4]);int mode=atoi(v[5]);
for(int j=0;j<M;j++)lam[j]=exp(-W*(1-(double)j/(M-1)));
for(int i=0;i<L-1;i++){pos[i]=i;o[i]=1;}
long top=0;double tt=0;
for(long t=0;t<T;t++){int y;do y=u()*M;while(o[y]);o[y]=1;born[y]=t;pos[L-1]=y;double S=0;int mx=0;for(int i=0;i<L;i++){S+=lam[pos[i]];if(pos[i]>pos[mx])mx=i;}
 if(mode==1&&t>T/5){double dt=1/S;tt+=dt;for(int i=0;i<L;i++)occ[pos[i]]+=dt;}
 double r=u()*S;int k=0;for(;k<L-1;k++){r-=lam[pos[k]];if(r<0)break;}
 if(t>T/5&&k==mx)top++;
 int z=pos[k];o[z]=0;if(t>T/5){long w=t-born[z]+1;h[w>2000000?2000000:w]++;}pos[k]=pos[L-1];}
fprintf(stderr,"top-first fraction %.4f\n",top/(0.8*T));
if(mode==1)for(int j=0;j<M;j++)printf("%d %.6f\n",j+1,occ[j]/tt);else for(int i=1;i<=2000000;i++)if(h[i])printf("%d %ld\n",i,h[i]);}
