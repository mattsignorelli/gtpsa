/*
 o-----------------------------------------------------------------------------o
 |
 | Logging module implementation
 |
 | Methodical Accelerator Design - Copyright (c) 2016+
 | Support: http://cern.ch/mad  - mad at cern.ch
 | Authors: L. Deniau, laurent.deniau at cern.ch
 | Contrib: -
 |
 o-----------------------------------------------------------------------------o
 | You can redistribute this file and/or modify it under the terms of the GNU
 | General Public License GPLv3 (or later), as published by the Free Software
 | Foundation. This file is distributed in the hope that it will be useful, but
 | WITHOUT ANY WARRANTY OF ANY KIND. See http://gnu.org/licenses for details.
 o-----------------------------------------------------------------------------o

  WARNING: this file is not part of MAD, it must be used only for standalone
           library build.

*/

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include "mad_log.h"
#include "mad_mem.h"
#include <string.h>
#include <stddef.h>
#include "mad_tpsa_impl.h"
#include "mad_ctpsa.h"
#ifdef _OPENMP
#include <omp.h>
#endif

int mad_warn_count     = 0;
int mad_trace_level    = 0;
int mad_trace_location = 0;

// GTPSA.jl: if set, mad_error passes the message to this handler instead of exiting. The handler
// must not return: GTPSA.jl throws a Julia exception, which unwinds the C frames (as lua_error
// does in MAD-NG's mad_error). Not used inside OpenMP parallel regions (other threads).
void (*mad_error_handler)(str_t msg) = NULL;

// Registry of the transient allocations of this thread (see mad_mem.h). A library call cannot
// be interrupted by another one on the same thread, so when mad_error is called, all the
// registered allocations of the thread belong to the failing call.
static _Thread_local struct { void **p; int n, cap; } tmp_reg;

void* mad_tmp_track (void *p)
{
  if (tmp_reg.n == tmp_reg.cap) {
    int cap = tmp_reg.cap ? 2*tmp_reg.cap : 64;
    void **q = realloc(tmp_reg.p, cap * sizeof *q);
    if (!q) return p; // not registered: leaks only if an error occurs
    tmp_reg.p = q, tmp_reg.cap = cap;
  }
  tmp_reg.p[tmp_reg.n++] = p;
  return p;
}

void mad_tmp_untrack (const void *p)
{
  for (int i = tmp_reg.n-1; i >= 0; --i)
    if (tmp_reg.p[i] == p) { tmp_reg.p[i] = tmp_reg.p[--tmp_reg.n]; return; }
}

// Per-thread cache of the temporaries (GET_TMPX/REL_TMPX, mad_desc_impl.h): for each
// descriptor, full-order TPSs reused as in MAD-NG's DESC_USE_TMP = 1, but per thread (thread-
// local storage instead of omp_get_thread_num()), growing as needed, released in any order.
// At an error, the temporaries of the thread are all free again (nothing to free).
struct tmps { const desc_t *d; ssz_t nc; int n, cap; void **t; };
struct tmpcache { int n, cap, last; struct tmps *s; };
static _Thread_local struct tmpcache tmp_r, tmp_c;

static struct tmps*
tmps_of (struct tmpcache *c, const desc_t *d)
{
  if (c->last < c->n && c->s[c->last].d == d && c->s[c->last].nc == d->nc)
    return c->s + c->last;
  int i = 0;
  while (i < c->n && c->s[i].d != d) ++i;
  if (i == c->n) {
    if (c->n == c->cap) {
      int cap = c->cap ? 2*c->cap : 4;
      struct tmps *s = realloc(c->s, cap * sizeof *s); assert(s);
      c->s = s, c->cap = cap;
    }
    c->s[c->n++] = (struct tmps){ d, d->nc, 0, 0, NULL };
  } else if (c->s[i].nc != d->nc) { // a new descriptor at the address of a deleted one
    struct tmps *s = c->s + i;
    for (int j = 0; j < s->cap; ++j) mad_free(s->t[j]);
    s->nc = d->nc, s->n = s->cap = 0;
  }
  c->last = i;
  return c->s + i;
}

static void*
tmp_get (struct tmpcache *c, const desc_t *d, int cpx)
{
  struct tmps *s = tmps_of(c, d);
  if (s->n == s->cap) {
    void **t = realloc(s->t, (s->cap+1) * sizeof *t); assert(t);
    s->t = t;
    void *p = cpx ? (void*)mad_ctpsa_newd(d, d->mo) : (void*)mad_tpsa_newd(d, d->mo);
    mad_tmp_untrack(p);  // cached, not a transient allocation
    s->t[s->cap++] = p;
  }
  return s->t[s->n++];
}

static void
tmp_rel (struct tmpcache *c, void *t)
{
  struct tmps *s = tmps_of(c, ((tpsa_t*)t)->d);
  int j = s->n-1;
  while (j >= 0 && s->t[j] != t) --j;
  assert(j >= 0);
  s->t[j] = s->t[s->n-1], s->t[--s->n] = t;
}

static inline void*
tmp_init (void *r, const void *t, size_t numsz)
{
  tpsa_t *p = r; const tpsa_t *q = t;  // (same header for tpsa_t and ctpsa_t)
  p->mo = q->mo, p->lo = 1, p->hi = 0;
  memset((char*)p + offsetof(tpsa_t, coef), 0, numsz);
  return r;
}

tpsa_t*  mad_tpsa_tmpget  (const void *t)
{ return tmp_init(tmp_get(&tmp_r, ((const tpsa_t*)t)->d, 0), t, sizeof(num_t)); }
ctpsa_t* mad_ctpsa_tmpget (const void *t)
{ return tmp_init(tmp_get(&tmp_c, ((const tpsa_t*)t)->d, 1), t, sizeof(cpx_t)); }
void mad_tpsa_tmprel  (tpsa_t  *t) { tmp_rel(&tmp_r, t); }
void mad_ctpsa_tmprel (ctpsa_t *t) { tmp_rel(&tmp_c, t); }

void mad_tmp_release (void)
{
  while (tmp_reg.n > 0) mad_free(tmp_reg.p[--tmp_reg.n]);
  for (int i = 0; i < tmp_r.n; ++i) tmp_r.s[i].n = 0;
  for (int i = 0; i < tmp_c.n; ++i) tmp_c.s[i].n = 0;
}

LUALIB_API void (mad_error) (str_t fn, str_t fmt, ...)
{
  va_list va;
#ifdef _OPENMP
  if (mad_error_handler && !omp_in_parallel()) {
#else
  if (mad_error_handler) {
#endif
    char msg[1024];
    int n = fn ? snprintf(msg, sizeof msg, "%s: ", fn) : 0;
    if (n < 0 || n >= (int)sizeof msg) n = 0;
    va_start(va, fmt);
    vsnprintf(msg+n, sizeof msg - n, fmt, va);
    va_end(va);
    mad_tmp_release();
    mad_error_handler(msg);
  }
  va_start(va, fmt);
  fflush(stdout);
  fprintf(stderr, fn ? "error: %s: " : "error: ", fn);
  vfprintf(stderr, fmt, va);
  va_end(va);
  fputc('\n', stderr);
  exit(EXIT_FAILURE); /* never reached */
}

LUALIB_API void (mad_warn) (str_t fn, str_t fmt, ...)
{
  ++mad_warn_count;
  va_list va;
  va_start(va, fmt);
  fflush(stdout);
  fprintf(stderr, fn ? "warning: %s: " : "warning: ", fn);
  vfprintf(stderr, fmt, va);
  va_end(va);
  fputc('\n', stderr);
}

LUALIB_API void (mad_trace) (int lvl, str_t fn, str_t fmt, ...)
{
  if (mad_trace_level < lvl) return;
  va_list va;
  va_start(va, fmt);
  fflush(stdout);
  if (fn) fprintf(stderr, "%s", fn);
  vfprintf(stderr, fmt, va);
  va_end(va);
  fputc('\n', stderr);
}
