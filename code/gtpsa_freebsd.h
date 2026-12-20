/*
 o-----------------------------------------------------------------------------o
 |
 | Long double complex functions for <tgmath.h> on FreeBSD (GTPSA.jl, not part
 | of MAD-NG)
 |
 | The type-generic functions of gcc's <tgmath.h> need the declarations of the
 | float, double and long double functions. FreeBSD's libm does not have some
 | of the long double complex ones (e.g. ccosl). This library never calls them,
 | so declaring them is enough. Included before every file (see CMakeLists.txt).
 |
 o-----------------------------------------------------------------------------o
*/

#ifndef GTPSA_FREEBSD_H
#define GTPSA_FREEBSD_H

long double _Complex cacosl  (long double _Complex);
long double _Complex casinl  (long double _Complex);
long double _Complex catanl  (long double _Complex);
long double _Complex cacoshl (long double _Complex);
long double _Complex casinhl (long double _Complex);
long double _Complex catanhl (long double _Complex);
long double _Complex ccosl   (long double _Complex);
long double _Complex csinl   (long double _Complex);
long double _Complex ctanl   (long double _Complex);
long double _Complex ccoshl  (long double _Complex);
long double _Complex csinhl  (long double _Complex);
long double _Complex ctanhl  (long double _Complex);
long double _Complex cexpl   (long double _Complex);
long double _Complex clogl   (long double _Complex);
long double _Complex cpowl   (long double _Complex, long double _Complex);

#endif
