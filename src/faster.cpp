#include <Rcpp.h>
#include <vector>
#include "Seurat_types.hpp"

using namespace Rcpp;


class Vst {
public:
  Vst(int feat_num, int cell_num, int capacity)
    : feat_num(feat_num), cell_num(cell_num), p(feat_num + 1, 0), x(capacity),
      m(no_init(feat_num)), v(no_init(feat_num)) {
  }

  int feat_num;
  int cell_num;

  std::vector<int> p;
  std::vector<double> x;

  DoubleVector m;
  DoubleVector v;
};

void csc_to_csr(
    const int* i,
    const int* p,
    const double* x,
    Vst& vst
) {
  const int nnz = p[vst.cell_num];

  for (int k = 0; k < nnz; k++) {
    vst.p[i[k]]++;
  }

  for (int r = 0; r < vst.feat_num; r++) {
    vst.p[r+1] += vst.p[r];
  }

  for (int c = 0; c < vst.cell_num; c++) {
    const int l = p[c];
    const int h = p[c+1];
    for (int k = l; k < h; ++k) {
      const int r = i[k];
      const int d = --vst.p[r];
      vst.x[d] = x[k];
    }
  }
}

// [[Rcpp::export]]
XPtr<Vst> vst_from_matrix(IntegerVector dim, IntegerVector i, IntegerVector p, NumericVector x) {
  Vst* out = new Vst{dim[0], dim[1], p[dim[1]]};
  csc_to_csr(i.begin(), p.begin(), x.begin(), *out);
  return XPtr<Vst>{out, true};
}

// [[Rcpp::export]]
IntegerVector vst_p(XPtr<Vst> vst) {
  return {vst->p.begin(), vst->p.end()};
}

// [[Rcpp::export]]
DoubleVector vst_x(XPtr<Vst> vst) {
  return {vst->x.begin(), vst->x.end()};
}

// [[Rcpp::export]]
void vst_compute_mean_var(XPtr<Vst> vst) {
  for (int r = 0; r < vst->feat_num; r++) {
    const int l = vst->p[r];
    const int h = vst->p[r+1];
    double acc = 0;
    for (int k = l; k < h; k++) {
      acc += vst->x[k];
    }
    vst->m[r] = acc / vst->cell_num;

    acc = 0;
    int n = vst->cell_num;
    for (int k = l; k < h; k++) {
      acc += pow(vst->x[k] - vst->m[r], 2);
      n--;
    }
    acc += pow(vst->m[r], 2) * n;
    vst->v[r] = acc / (vst->cell_num - 1);
  }
}

// [[Rcpp::export]]
DoubleVector vst_mean(XPtr<Vst> vst) {
  return vst->m;
}

// [[Rcpp::export]]
DoubleVector vst_var(XPtr<Vst> vst) {
  return vst->v;
}

// [[Rcpp::export]]
DoubleVector vst_compute_var_std(XPtr<Vst> vst) {
  const double vmax = sqrt(vst->cell_num);
  DoubleVector out(no_init(vst->feat_num));

  #pragma omp parallel for schedule(static, 1024)
  for (int r = 0; r < vst->feat_num; r++) {
    if (vst->v[r] == 0) {
      out[r] = 0;
      continue;
    }

    const int l = vst->p[r];
    const int h = vst->p[r+1];
    const double sd = sqrt(vst->v[r]);
    double acc = 0;
    int n = vst->cell_num;
    for (int k = l; k < h; k++) {
      double v = (vst->x[k] - vst->m[r]) / sd;
      acc += pow(std::min(vmax, v), 2);
      n--;
    }
    acc += pow(vst->m[r] / sd, 2) * n;
    out[r] = acc / (vst->cell_num - 1);
  }

  return out;
}

// DoubleVector vst_compute_var_std(XPtr<Vst> vst) {
//   const double vmax = sqrt(vst->cell_num);
//   DoubleVector out(no_init(vst->feat_num));
//
//   for (int r = 0; r < vst->feat_num; r++) {
//     if (vst->v[r] == 0) {
//       out[r] = 0;
//       continue;
//     }
//
//     const int l = vst->p[r];
//     const int h = vst->p[r + 1];
//     const double sd = sqrt(vst->v[r]);
//     double acc = 0;
//     int n = vst->cell_num;
//     int k = l;
//
//     for (; k + 3 < h; k += 4) {
//       double v1 = (vst->x[k] - vst->m[r]) / sd;
//       v1 = pow(std::min(vmax, v1), 2);
//       double v2 = (vst->x[k + 1] - vst->m[r]) / sd;
//       v2 = pow(std::min(vmax, v2), 2);
//       double v3 = (vst->x[k + 2] - vst->m[r]) / sd;
//       v3 = pow(std::min(vmax, v3), 2);
//       double v4 = (vst->x[k + 3] - vst->m[r]) / sd;
//       v4 = pow(std::min(vmax, v4), 2);
//       acc += v1 + v2 + v3 + v4;
//       n -= 4;
//     }
//
//     for (; k < h; ++k) {
//       double v = (vst->x[k] - vst->m[r]) / sd;
//       acc += pow(std::min(vmax, v), 2);
//       n--;
//     }
//
//     acc += pow(vst->m[r] / sd, 2) * n;
//     out[r] = acc / (vst->cell_num - 1);
//   }
//
//   return out;
// }
