# ifndef _RAND_H
# define _RAND_H
# include "global.h"
int rndcalcflag;
long double rndx1, rndx2;
void randomize();
long double randomperc();
int rnd (int low, int high);
long double rndreal (long double low, long double high);
void initrandomnormaldeviate();
long double noise (long double mu, long double sigma);
long double randomnormaldeviate();
# endif
