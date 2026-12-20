/*
 o-----------------------------------------------------------------------------o
 |
 | LAPACK with 64-bit integers for mad_mat.c (GTPSA.jl, not part of MAD-NG)
 |
 | mad_mat.c calls LAPACK with 32-bit integers. On 64-bit platforms, Julia only
 | provides the functions with 64-bit integers (suffix 64_) in
 | libblastrampoline: the others print an error and return. The functions here
 | replace those that the TPSA functions use: gesv and gelsy (inverse of maps)
 | and gelsd (division by cancellation). They are not exported.
 |
 o-----------------------------------------------------------------------------o
*/

#include <stdint.h>

#include "mad_log.h"
#include "mad_mem.h"

typedef int64_t i64_t;

// On 32-bit platforms Julia provides the functions with 32-bit integers
#if INTPTR_MAX > INT32_MAX

// -- libblastrampoline --------------------------------------------------------o

void dgesv_64_  (const i64_t *n, const i64_t *nrhs, num_t *A, const i64_t *lda,
                 i64_t *ipiv, num_t *B, const i64_t *ldb, i64_t *info);
void dgelsy_64_ (const i64_t *m, const i64_t *n, const i64_t *nrhs,
                 num_t *A, const i64_t *lda, num_t *B, const i64_t *ldb,
                 i64_t *jpvt, const num_t *rcond, i64_t *rank,
                 num_t *work, const i64_t *lwork, i64_t *info);
void dgelsd_64_ (const i64_t *m, const i64_t *n, const i64_t *nrhs,
                 num_t *A, const i64_t *lda, num_t *B, const i64_t *ldb,
                 num_t *S, const num_t *rcond, i64_t *rank,
                 num_t *work, const i64_t *lwork, i64_t *iwork, i64_t *info);

void zgesv_64_  (const i64_t *n, const i64_t *nrhs, cpx_t *A, const i64_t *lda,
                 i64_t *ipiv, cpx_t *B, const i64_t *ldb, i64_t *info);
void zgelsy_64_ (const i64_t *m, const i64_t *n, const i64_t *nrhs,
                 cpx_t *A, const i64_t *lda, cpx_t *B, const i64_t *ldb,
                 i64_t *jpvt, const num_t *rcond, i64_t *rank,
                 cpx_t *work, const i64_t *lwork, num_t *rwork, i64_t *info);
void zgelsd_64_ (const i64_t *m, const i64_t *n, const i64_t *nrhs,
                 cpx_t *A, const i64_t *lda, cpx_t *B, const i64_t *ldb,
                 num_t *S, const num_t *rcond, i64_t *rank,
                 cpx_t *work, const i64_t *lwork, num_t *rwork, i64_t *iwork, i64_t *info);

// -- functions of mad_mat.c (same arguments) ---------------------------------o

#pragma GCC visibility push(hidden)

void dgesv_ (const int *n, const int *nrhs, num_t *A, const int *lda,
             int *ipiv, num_t *B, const int *ldb, int *info);
void dgesv_ (const int *n, const int *nrhs, num_t *A, const int *lda,
             int *ipiv, num_t *B, const int *ldb, int *info)
{
  const i64_t n_=*n, nrhs_=*nrhs, lda_=*lda, ldb_=*ldb;
  i64_t info_=0;
  mad_alloc_tmp(i64_t, ipiv_, n_);
  dgesv_64_(&n_, &nrhs_, A, &lda_, ipiv_, B, &ldb_, &info_);
  for (i64_t i=0; i < n_; i++) ipiv[i] = ipiv_[i];
  mad_free_tmp(ipiv_);
  *info = info_;
}

void dgelsy_ (const int *m, const int *n, const int *nrhs,
              num_t *A, const int *lda, num_t *B, const int *ldb,
              int *jpvt, const num_t *rcond, int *rank,
              num_t *work, const int *lwork, int *info);
void dgelsy_ (const int *m, const int *n, const int *nrhs,
              num_t *A, const int *lda, num_t *B, const int *ldb,
              int *jpvt, const num_t *rcond, int *rank,
              num_t *work, const int *lwork, int *info)
{
  const i64_t m_=*m, n_=*n, nrhs_=*nrhs, lda_=*lda, ldb_=*ldb, lwork_=*lwork;
  i64_t rank_=0, info_=0;
  mad_alloc_tmp(i64_t, jpvt_, n_);
  for (i64_t i=0; i < n_; i++) jpvt_[i] = jpvt[i];
  dgelsy_64_(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, jpvt_, rcond, &rank_,
             work, &lwork_, &info_);
  for (i64_t i=0; i < n_; i++) jpvt[i] = jpvt_[i];
  mad_free_tmp(jpvt_);
  *rank = rank_, *info = info_;
}

void dgelsd_ (const int *m, const int *n, const int *nrhs,
              num_t *A, const int *lda, num_t *B, const int *ldb,
              num_t *S, const num_t *rcond, int *rank,
              num_t *work, int *lwork, int *iwork, int *info);
void dgelsd_ (const int *m, const int *n, const int *nrhs,
              num_t *A, const int *lda, num_t *B, const int *ldb,
              num_t *S, const num_t *rcond, int *rank,
              num_t *work, int *lwork, int *iwork, int *info)
{
  const i64_t m_=*m, n_=*n, nrhs_=*nrhs, lda_=*lda, ldb_=*ldb, lwork_=*lwork, query=-1;
  i64_t rank_=0, info_=0, isz=0; // isz: size of iwork (not an argument)
  num_t sz=0;
  dgelsd_64_(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, S, rcond, &rank_,
             &sz, &query, &isz, &info_);
  if (*lwork == -1) { *work = sz; *iwork = isz; *info = info_; return; }
  if (info_) { *info = info_; return; }
  mad_alloc_tmp(i64_t, iwork_, isz);
  dgelsd_64_(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, S, rcond, &rank_,
             work, &lwork_, iwork_, &info_);
  mad_free_tmp(iwork_);
  *rank = rank_, *info = info_;
}

void zgesv_ (const int *n, const int *nrhs, cpx_t *A, const int *lda,
             int *ipiv, cpx_t *B, const int *ldb, int *info);
void zgesv_ (const int *n, const int *nrhs, cpx_t *A, const int *lda,
             int *ipiv, cpx_t *B, const int *ldb, int *info)
{
  const i64_t n_=*n, nrhs_=*nrhs, lda_=*lda, ldb_=*ldb;
  i64_t info_=0;
  mad_alloc_tmp(i64_t, ipiv_, n_);
  zgesv_64_(&n_, &nrhs_, A, &lda_, ipiv_, B, &ldb_, &info_);
  for (i64_t i=0; i < n_; i++) ipiv[i] = ipiv_[i];
  mad_free_tmp(ipiv_);
  *info = info_;
}

void zgelsy_ (const int *m, const int *n, const int *nrhs,
              cpx_t *A, const int *lda, cpx_t *B, const int *ldb,
              int *jpvt, const num_t *rcond, int *rank,
              cpx_t *work, const int *lwork, num_t *rwork, int *info);
void zgelsy_ (const int *m, const int *n, const int *nrhs,
              cpx_t *A, const int *lda, cpx_t *B, const int *ldb,
              int *jpvt, const num_t *rcond, int *rank,
              cpx_t *work, const int *lwork, num_t *rwork, int *info)
{
  const i64_t m_=*m, n_=*n, nrhs_=*nrhs, lda_=*lda, ldb_=*ldb, lwork_=*lwork;
  i64_t rank_=0, info_=0;
  mad_alloc_tmp(i64_t, jpvt_, n_);
  for (i64_t i=0; i < n_; i++) jpvt_[i] = jpvt[i];
  zgelsy_64_(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, jpvt_, rcond, &rank_,
             work, &lwork_, rwork, &info_);
  for (i64_t i=0; i < n_; i++) jpvt[i] = jpvt_[i];
  mad_free_tmp(jpvt_);
  *rank = rank_, *info = info_;
}

void zgelsd_ (const int *m, const int *n, const int *nrhs,
              cpx_t *A, const int *lda, cpx_t *B, const int *ldb,
              num_t *S, const num_t *rcond, int *rank,
              cpx_t *work, int *lwork, num_t *rwork, int *iwork, int *info);
void zgelsd_ (const int *m, const int *n, const int *nrhs,
              cpx_t *A, const int *lda, cpx_t *B, const int *ldb,
              num_t *S, const num_t *rcond, int *rank,
              cpx_t *work, int *lwork, num_t *rwork, int *iwork, int *info)
{
  const i64_t m_=*m, n_=*n, nrhs_=*nrhs, lda_=*lda, ldb_=*ldb, lwork_=*lwork, query=-1;
  i64_t rank_=0, info_=0, isz=0; // isz: size of iwork (not an argument)
  cpx_t sz=0;
  num_t rsz=0;
  zgelsd_64_(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, S, rcond, &rank_,
             &sz, &query, &rsz, &isz, &info_);
  if (*lwork == -1) { *work = sz; *rwork = rsz; *iwork = isz; *info = info_; return; }
  if (info_) { *info = info_; return; }
  mad_alloc_tmp(i64_t, iwork_, isz);
  zgelsd_64_(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, S, rcond, &rank_,
             work, &lwork_, rwork, iwork_, &info_);
  mad_free_tmp(iwork_);
  *rank = rank_, *info = info_;
}

#pragma GCC visibility pop

#endif
