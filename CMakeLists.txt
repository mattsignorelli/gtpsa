cmake_minimum_required(VERSION 3.13.2)
set (CMAKE_C_COMPILER "gcc")
project(gtpsa)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -std=c11 -W -Wall -Wextra -pedantic \
-O3 -ftree-vectorize -fPIC \
-Waggregate-return -Wcast-align -Wdisabled-optimization \
-Wpointer-arith -Wsign-compare -Wwrite-strings -Wbad-function-cast -Wmissing-prototypes \
-Wnested-externs -Wstrict-prototypes -Wunreachable-code -Wno-vla-parameter \
-fno-math-errno -fno-builtin-cproj -fopenmp")

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

add_library(gtpsa SHARED
  code/mad_bit.c
  code/mad_cst.c
  code/mad_ctpsa.c
  code/mad_ctpsa_comp.c
  code/mad_ctpsa_conv.c
  code/mad_ctpsa_div.c
  code/mad_ctpsa_fun.c
  code/mad_ctpsa_io.c
  code/mad_ctpsa_minv.c
  code/mad_ctpsa_mops.c
  code/mad_ctpsa_ops.c
  code/mad_desc.c
  code/mad_erfw.c
  code/mad_log.c
  code/mad_mat.c
  code/mad_mem.c
  code/mad_mfun.c
  code/mad_mono.c
  code/mad_num.c
  code/mad_poly.c
  code/mad_rad.c
  code/mad_str.c
  code/mad_tpsa.c
  code/mad_tpsa_comp.c
  code/mad_tpsa_div.c
  code/mad_tpsa_fun.c
  code/mad_tpsa_io.c
  code/mad_tpsa_minv.c
  code/mad_tpsa_mops.c
  code/mad_tpsa_ops.c
  code/mad_vec.c
)

if (UNIX)
  target_link_libraries(gtpsa PRIVATE m)
endif()

# Declarations missing in FreeBSD's <complex.h>
if (CMAKE_SYSTEM_NAME STREQUAL "FreeBSD")
  target_compile_options(gtpsa PRIVATE -include ${CMAKE_CURRENT_SOURCE_DIR}/code/gtpsa_freebsd.h)
endif()

# LAPACK: libblastrampoline (for Julia) or any library with 32-bit integers
option(GTPSA_LBT "Link to Julia's libblastrampoline" OFF)
if (GTPSA_LBT)
  find_library(LBT NAMES blastrampoline blastrampoline-5 REQUIRED)
  target_sources(gtpsa PRIVATE code/gtpsa_lapack64.c)
  target_link_libraries(gtpsa PUBLIC ${LBT})
else()
  find_package(LAPACK REQUIRED)
  target_link_libraries(gtpsa PUBLIC ${LAPACK_LIBRARIES})
endif()

install(TARGETS gtpsa LIBRARY DESTINATION lib)
