// Xenithium · the QSA indexer score of a prompt batch with the keys as the DPAS B operand (qsa_score_kt.cpp).
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// score[r][b] of `rows` rows of one segment (positions from the slice records rec / rstride, seg_rows 0) over blocks
// [0, min((pos + rows) / 4, blk_bound) rounded up to 16): the same bits as qsa.cpp's score / score_quad for every
// block below the row's own (pos + 1) / 4; blocks past it in the row's last 16-block tile get scores the select never reads.
// pmax (optional): pmax[r][p] = the largest key of row r's page p (blocks 16 p .. 16 p + 15) as stored,
// rows qsa_score_kt_pstride(stride) apart, written 8 pages at a time (entries past the row's blocks hold any value).
sycl::event qsa_score_kt(sycl::queue &q, int rows, const QsaCache &c, const int32_t *rec, int rstride, const qsa_bf16 *iq, uint32_t *score,
                         int stride, int blk_bound, uint32_t *pmax = nullptr);
inline int qsa_score_kt_pstride(int stride) { return (stride / kQsaPageBlocks + 7) / 8 * 8; }

}  // namespace xenithium::kernels
