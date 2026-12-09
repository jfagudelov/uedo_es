# include <stdio.h>
# include <stdlib.h>
# include "global.h"
# include "sub.h"
# include "rand.h"
int main (int argc, char**argv)
{
    int i, comp; long double *x; long double f;
    nfunc = atoi(argv[1]); nreal = atoi(argv[2]); comp = atoi(argv[3]);
    allocate_memory(); initialize();
#if defined(f15)||defined(f16)||defined(f17)||defined(f18)||defined(f19)||defined(f20)||defined(f21)||defined(f22)||defined(f23)||defined(f24)||defined(f25)
    calc_benchmark_norm();
#endif
    x = (long double *)malloc(nreal*sizeof(long double));
    while (1) {
        for (i=0; i<nreal; i++) if (scanf("%Lf",&x[i])!=1) { return 0; }
        f = calc_benchmark_func(x);
        printf("VAL %1.20Le\n",f);
    }
}
