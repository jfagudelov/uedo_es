# include "global.h"
# include "rand.h"
/* no noise: randomnormaldeviate = 0, to compare the deterministic part */
void randomize() {}
long double randomperc() { return 0.5; }
int rnd (int low, int high) { return low; }
long double rndreal (long double low, long double high) { return low; }
void initrandomnormaldeviate() {}
long double noise (long double mu, long double sigma) { return mu; }
long double randomnormaldeviate() { return 0.0; }
