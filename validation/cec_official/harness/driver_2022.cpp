#include <cstdio>
#include <cstdlib>
void cec22_test_func(double *, double *, int, int, int);
double *OShift,*M,*y,*z,*x_bound;
int ini_flag=0,n_flag,func_flag,*SS;
int main(int argc, char **argv){
  int fn=atoi(argv[1]), nx=atoi(argv[2]); double *x=(double*)malloc(nx*sizeof(double)); double f;
  while(1){ for(int i=0;i<nx;i++) if(scanf("%lf",&x[i])!=1) return 0;
    cec22_test_func(x,&f,nx,1,fn); printf("VAL %.20e\n",f);} }
