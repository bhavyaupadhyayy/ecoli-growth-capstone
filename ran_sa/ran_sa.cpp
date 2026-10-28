// Standalone C++ port of Ran Wei's simulated annealing (checked against Obj1/Train_SA_C.cpp, GetpBad.cpp, Getweight.cpp, Main_new_C_par.R) (Obj1 folder: Train_SA_C.cpp, GetpBad.cpp, Getweight.cpp),
// written so it runs without R. Same model, objective, moves, temperature warm-up and two-cycle schedule.
//   prediction_i = sum_k (G X)_ki * (E Y)_ki / 1500
//   objective    = exp( mean_i  w_i * log( min(max(pred,gr)/min(pred,gr), 100) ) )   (w = Ran's rarity weights)
// Usage: ran_sa <fold.bin> <traits> <iter_per_cycle> <seed> <out_prefix> [status_every] [checkpoint_every]
// Writes: <out>_log.txt (progress), <out>_pred.csv (train + test predictions; rewritten at every checkpoint),
//         <out>_temps.txt (warm-up temperatures). Safe to stop at any time: the last checkpoint is kept.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <string>
#include <fstream>
#include <chrono>
using namespace std;
typedef vector<double> V;
static mt19937_64 rng;
static double runif(double a, double b) { return uniform_real_distribution<double>(a, b)(rng); }
static double rnorm() { return normal_distribution<double>(0.0, 1.0)(rng); }

struct Data { int p, q, ntr, nva; V Xtr, Ytr, gtr, Xva, Yva, gva; vector<int> idtr, idva; };  // X: p x n (row-major by feature)
static Data load(const char* f) {
  Data d; FILE* fp = fopen(f, "rb"); if (!fp) { perror("open"); exit(1); }
  int h[4]; if (fread(h, sizeof(int), 4, fp) != 4) exit(2); d.p = h[0]; d.q = h[1]; d.ntr = h[2]; d.nva = h[3];
  auto rd = [&](V& v, size_t n) { v.resize(n); if (fread(v.data(), sizeof(double), n, fp) != n) exit(3); };
  auto ri = [&](vector<int>& v, size_t n) { v.resize(n); if (fread(v.data(), sizeof(int), n, fp) != n) exit(3); };
  rd(d.Xtr, (size_t)d.p * d.ntr); rd(d.Ytr, (size_t)d.q * d.ntr); rd(d.gtr, d.ntr);
  rd(d.Xva, (size_t)d.p * d.nva); rd(d.Yva, (size_t)d.q * d.nva); rd(d.gva, d.nva); ri(d.idtr, d.ntr); ri(d.idva, d.nva);
  fclose(fp); return d;
}
// Ran's Getweight.cpp (rarity weights x 20)
static V getweight(const V& gr) {
  V s = gr; sort(s.begin(), s.end()); V u; vector<double> cnt;
  for (double x : s) { if (u.empty() || x != u.back()) { u.push_back(x); cnt.push_back(1); } else cnt.back()++; }
  V w(gr.size()); int L = u.size();
  for (size_t i = 0; i < gr.size(); i++) {
    int pos = lower_bound(u.begin(), u.end(), gr[i]) - u.begin(); double wt;
    if (L == 1) wt = 1.0 / 20;  // guard: a single distinct value (not in Ran's code)
    else if (pos == 0) wt = (u[1] - u[0]) / (cnt[0] + cnt[1] - 1);
    else if (pos == L - 1) wt = (u[L - 1] - u[L - 2]) / (cnt[L - 1] + cnt[L - 2] - 1);
    else wt = (u[pos + 1] - u[pos - 1]) / (cnt[pos + 1] + cnt[pos] + cnt[pos - 1] - 1);
    w[i] = (float)wt * 20;
  }
  return w;
}
struct State {
  int K, p, q, n; V G, E, TG, TE;  // G: K x p, E: K x q, TG/TE: K x n
  void init_T(const V& X, const V& Y) {
    TG.assign((size_t)K * n, 0); TE.assign((size_t)K * n, 0);
    for (int k = 0; k < K; k++) {
      for (int j = 0; j < p; j++) { double g = G[(size_t)k * p + j]; if (g == 0) continue; const double* x = &X[(size_t)j * n]; double* t = &TG[(size_t)k * n]; for (int i = 0; i < n; i++) t[i] += g * x[i]; }
      for (int j = 0; j < q; j++) { double e = E[(size_t)k * q + j]; if (e == 0) continue; const double* y = &Y[(size_t)j * n]; double* t = &TE[(size_t)k * n]; for (int i = 0; i < n; i++) t[i] += e * y[i]; }
    }
  }
};
static double objective(const State& s, const V& gr, const V& w, V& pred) {
  double diff = 0; const double MAXR = 100;
  for (int i = 0; i < s.n; i++) {
    double a = 0; for (int k = 0; k < s.K; k++) a += s.TG[(size_t)k * s.n + i] * s.TE[(size_t)k * s.n + i];
    a /= 1500; pred[i] = a;
    double r = max(a, gr[i]) / min(a, gr[i]); if (r > MAXR || r < 0 || std::isnan(r)) r = MAXR;
    diff += w[i] * log(r);
  }
  return exp(diff / s.n);
}
static vector<double> predict(const V& G, const V& E, int K, int p, int q, const V& X, const V& Y, int n) {
  vector<double> out(n, 0);
  for (int k = 0; k < K; k++) {
    V tg(n, 0), te(n, 0);
    for (int j = 0; j < p; j++) { double g = G[(size_t)k * p + j]; if (g == 0) continue; for (int i = 0; i < n; i++) tg[i] += g * X[(size_t)j * n + i]; }
    for (int j = 0; j < q; j++) { double e = E[(size_t)k * q + j]; if (e == 0) continue; for (int i = 0; i < n; i++) te[i] += e * Y[(size_t)j * n + i]; }
    for (int i = 0; i < n; i++) out[i] += tg[i] * te[i] / 1500;
  }
  return out;
}
// One SA move shared by GetpBad and Train. Returns true if accepted.
struct Mover {
  State& s; const V& X; const V& Y; const V& gr; const V& w; int nexp; long freedomusing; V pred;
  Mover(State& s_, const V& X_, const V& Y_, const V& gr_, const V& w_) : s(s_), X(X_), Y(Y_), gr(gr_), w(w_), nexp(gr_.size()), pred(gr_.size()) {
    freedomusing = (long)s.K * (s.p + s.q);  // as in Ran's code: reset to traits*(genes+envi) at the start of every call
  }
  double step(double& obj, double T, double pBad, double& pAcc_out) {
    double part = (double)s.p / (s.p + s.q); int row = (int)floor(runif(0, s.K)); bool isG = runif(0, 1) <= part;
    int col = isG ? (int)floor(runif(0, s.p)) : (int)floor(runif(0, s.q));
    V& M = isG ? s.G : s.E; int ncol = isG ? s.p : s.q; V& T_ = isG ? s.TG : s.TE; const V& D = isG ? X : Y;
    double& m = M[(size_t)row * ncol + col]; double old = m; char freedom = 'N';
    double ratio = (double)nexp / (double)max(1L, freedomusing);
    if (runif(0, 1) <= ratio) { double delta = runif(-pBad / 10, pBad / 10); if (m == 0) freedom = '+'; m += delta; }
    else { if (m != 0) { freedom = '-'; m = 0; } }
    double change = m - old; double* t = &T_[(size_t)row * s.n]; const double* dx = &D[(size_t)col * s.n];
    if (change != 0) for (int i = 0; i < s.n; i++) t[i] += change * dx[i];
    double onew = objective(s, gr, w, pred);
    double pAcc = exp((obj - onew) / T); pAcc_out = pAcc;
    if (runif(0, 1) < pAcc) { obj = onew; if (freedom == '-') freedomusing--; if (freedom == '+') freedomusing++; return true; }
    if (change != 0) { m = old; for (int i = 0; i < s.n; i++) t[i] -= change * dx[i]; }
    return false;
  }
};
// Ran's GetpBad.cpp: run 500k moves at a fixed temperature (mutating G and E, as the Rcpp original does), return mean pAcc of rejected moves
static double getpbad(State& s, const V& X, const V& Y, const V& gr, const V& w, double T) {
  Mover mv(s, X, Y, gr, w); double obj = 1e30, pBad = 1, sum = 0; long bad = 0, N = 500000; double pAcc;
  for (long it = 0; it < N; it++) { if (!mv.step(obj, T, pBad, pAcc)) { sum += pAcc; bad++; pBad = sum / bad; } }
  return bad == 0 ? 1.0 : pBad;
}
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: ran_sa fold.bin traits iter_per_cycle seed out_prefix [status_every] [checkpoint_every]\n"); return 1; }
  Data d = load(argv[1]); int K = atoi(argv[2]); long Iter = atol(argv[3]); rng.seed(atol(argv[4])); string out = argv[5];
  long status_every = argc > 6 ? atol(argv[6]) : 500000; long ckpt_every = argc > 7 ? atol(argv[7]) : 5000000;
  V w = getweight(d.gtr);
  State s; s.K = K; s.p = d.p; s.q = d.q; s.n = d.ntr; s.G.resize((size_t)K * d.p); s.E.resize((size_t)K * d.q);
  for (auto& g : s.G) g = rnorm(); for (auto& e : s.E) e = rnorm(); s.init_T(d.Xtr, d.Ytr);
  FILE* lg = fopen((out + "_log.txt").c_str(), "w");
  auto t0 = chrono::steady_clock::now();
  // Temperature warm-up (Main_new_C_par.R)
  double th = 0.98, Ti = 1; while (getpbad(s, d.Xtr, d.Ytr, d.gtr, w, Ti) < th) Ti *= 10; Ti /= 2; while (getpbad(s, d.Xtr, d.Ytr, d.gtr, w, Ti) > th) Ti /= 2;
  double Tf = Ti / 10; th = 1e-6; while (getpbad(s, d.Xtr, d.Ytr, d.gtr, w, Tf) > th) Tf /= 10; Tf *= 2; while (getpbad(s, d.Xtr, d.Ytr, d.gtr, w, Tf) < th) Tf *= 2;
  { FILE* tf = fopen((out + "_temps.txt").c_str(), "w"); fprintf(tf, "Tinit %g\nTfinal %g\n", Ti, Tf); fclose(tf); }
  fprintf(lg, "warm-up done: Tinit %g Tfinal %g (%.0f s)\n", Ti, Tf, chrono::duration<double>(chrono::steady_clock::now() - t0).count()); fflush(lg);
  auto dump = [&](const char* tag) {
    V ptr = predict(s.G, s.E, K, d.p, d.q, d.Xtr, d.Ytr, d.ntr), pva = predict(s.G, s.E, K, d.p, d.q, d.Xva, d.Yva, d.nva);
    ofstream f(out + "_pred.csv"); f << "row,set,actual,predicted,stage\n";
    for (int i = 0; i < d.ntr; i++) f << d.idtr[i] << ",train," << d.gtr[i] << "," << ptr[i] << "," << tag << "\n";
    for (int i = 0; i < d.nva; i++) f << d.idva[i] << ",test," << d.gva[i] << "," << pva[i] << "," << tag << "\n";
  };
  // Train_SA_C: cycle 1 (Iter moves), then cycle 2 restarting the schedule from the current G and E; returns current G, E
  double lambda = -log(Tf / Ti); long total = 0;
  for (int cycle = 1; cycle <= 2; cycle++) {
    Mover mv(s, d.Xtr, d.Ytr, d.gtr, w); double obj = 1e30; vector<double> circ(1000, 1.0); double sumc = 1000, pBad = 1; long ic = 0;
    for (long it = 0; it < Iter; it++) {
      double T = Ti * exp(-lambda * ((double)it / Iter)); double pAcc;
      if (!mv.step(obj, T, pBad, pAcc)) { ic++; sumc -= circ[ic % 1000]; circ[ic % 1000] = pAcc; sumc += pAcc;
        if (ic % 1000 == 0) { sumc = 0; for (double c : circ) sumc += c; }   // exact re-sum (Ran recomputes sum(circBuf) every time)
        pBad = max(0.0, sumc / 1000); }
      total++;
      if ((it + 1) % status_every == 0) { fprintf(lg, "cycle %d iter %ld T %.3g obj %.5f pBad %.3g nonzero %ld elapsed %.0fs\n", cycle, it + 1, T, obj, pBad, mv.freedomusing,
                                           chrono::duration<double>(chrono::steady_clock::now() - t0).count()); fflush(lg); }
      if ((it + 1) % ckpt_every == 0) dump("checkpoint");
      if (cycle == 2 && it == Iter - 2) break;  // Ran's code returns at SA_iter == Iter - 1 in cycle 2
    }
  }
  dump("final");
  fprintf(lg, "done: %ld moves, %.0f s\n", total, chrono::duration<double>(chrono::steady_clock::now() - t0).count()); fclose(lg);
  return 0;
}
