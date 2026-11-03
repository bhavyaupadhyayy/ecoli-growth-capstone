#include <fstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <RcppArmadillo.h>
#include <RcppEigen.h>
#include <Rcpp.h>
#include <string>

using namespace std;
using namespace Rcpp;
using namespace RcppEigen;

static NumericVector copyMatrixRow(const NumericMatrix& M, int row) {
    NumericVector out(M.ncol());
    for (int col = 0; col < M.ncol(); ++col) {
        out[col] = M(row, col);
    }
    return out;
}


// -----------------------------------------------------------------------------
// Robust version of Ran Wei's Obj1 Train_SA_C.cpp
//
// Methodology intentionally preserved:
//   * same bilinear prediction: (G %*% X) * (E %*% Y), summed / 1500
//   * same weighted multiplicative-error objective
//   * same simulated-annealing proposal mechanism
//   * same temperature schedule
//   * same obj_best stopping target
//   * same cycle / round retry structure
//
// Robustness fixes only:
//   1. best_global is initialized before indexing.
//   2. pearson is computed safely for reporting instead of remaining uninitialized.
//   3. zero / non-finite growth-rate ratios are capped at MAX_RATIO.
//   4. NaN/Inf candidate objectives are rejected instead of returning an empty list.
//   5. acceptance probability is evaluated stably.
//   6. the requested Iter limit is checked directly rather than only every 500k.
//   7. every exit path returns the same 5-element list expected by Main_new_C_par.R.
// -----------------------------------------------------------------------------

// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::depends(RcppArmadillo)]]

NumericMatrix MatrixMul(NumericMatrix x, NumericMatrix y);
NumericMatrix MatrixMul_schur(NumericMatrix x, NumericMatrix y);

static double safePearson(const NumericVector& x, const NumericVector& y) {
    if (x.size() != y.size() || x.size() < 2) return NA_REAL;

    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    const double n = static_cast<double>(x.size());

    for (R_xlen_t k = 0; k < x.size(); ++k) {
        if (!R_finite(x[k]) || !R_finite(y[k])) return NA_REAL;
        sx += x[k];
        sy += y[k];
        sxx += x[k] * x[k];
        syy += y[k] * y[k];
        sxy += x[k] * y[k];
    }

    double dx = n * sxx - sx * sx;
    double dy = n * syy - sy * sy;
    if (dx <= 0.0 || dy <= 0.0) return NA_REAL;

    double r = (n * sxy - sx * sy) / std::sqrt(dx * dy);
    return R_finite(r) ? r : NA_REAL;
}

static NumericVector predictGrowth(
    const NumericMatrix& G,
    const NumericMatrix& E,
    const NumericMatrix& X,
    const NumericMatrix& Y
) {
    NumericMatrix predMat =
        MatrixMul_schur(MatrixMul(clone(G), clone(X)),
                        MatrixMul(clone(E), clone(Y))) / 1500.0;

    NumericVector pred(predMat.ncol());
    for (int col = 0; col < predMat.ncol(); ++col) {
        pred[col] = sum(predMat(_, col));
    }
    return pred;
}

static List safeResult(
    const NumericMatrix& G,
    const NumericMatrix& E,
    const NumericVector& pred,
    int iter,
    double diff
) {
    return List::create(clone(G), clone(E), clone(pred), iter, diff);
}

// [[Rcpp::export]]
List Train_SA_C(
    NumericMatrix G,
    NumericMatrix E,
    NumericMatrix X_tr,
    NumericMatrix Y_tr,
    NumericVector GR_tr,
    NumericMatrix X_va,
    NumericMatrix Y_va,
    NumericVector GR_va,
    int num_cycle,
    int num_round,
    int i,
    NumericVector T_range,
    NumericVector GR_tr_weights
) {
    cout << "Firstone: " << R::runif(0, 1) << endl;

    Environment global = Environment::global_env();

    double SA_numIters = as<double>(global["Iter"]);
    double obj_best = as<double>(global["obj_best"]);

    if (!R_finite(SA_numIters) || SA_numIters < 1.0) {
        stop("Iter must be a positive finite number.");
    }
    if (T_range.size() < 2 ||
        !R_finite(T_range[0]) || !R_finite(T_range[1]) ||
        T_range[0] <= 0.0 || T_range[1] <= 0.0) {
        stop("T_range must contain two positive finite temperatures.");
    }
    if (GR_tr_weights.size() != GR_tr.size()) {
        stop("GR_tr_weights and GR_tr must have the same length.");
    }

    string filename_report = "run_report_" + to_string(i) + ".txt";
    string filename_result = "run_result_" + to_string(i) + ".txt";

    cout << "Cycle " << num_cycle << " Round " << num_round << endl;

    {
        ofstream outfile(filename_report, ios::out | ios::app);
        outfile << "Cycle " << num_cycle << " Round " << num_round << endl;
    }

    int num_exp = GR_tr.length();
    int traits = G.nrow();
    int genes = G.ncol();
    int envi = E.ncol();

    if (traits <= 0 || genes <= 0 || envi <= 0 || num_exp <= 0) {
        stop("G, E and training data must have positive dimensions.");
    }

    const int numCirc = 1000;
    NumericVector circBuf = rep(1.0, numCirc);
    double sumCirc = sum(circBuf);
    int iCirc = 0;

    double pBad = 1.0;
    const double MAX_RATIO = 100.0;

    double SA_Tinit = T_range[0];
    double SA_Tfinal = T_range[1];

    cout << "Reached T_range\n" << endl;
    cout << "Tinit is: " << SA_Tinit << " Tfinal is: " << SA_Tfinal << endl;

    int SA_iter = 0;
    double SA_T = SA_Tinit;

    double ratio_T = SA_Tfinal / SA_Tinit;
    if (!R_finite(ratio_T) || ratio_T <= 0.0) {
        stop("Invalid SA temperature ratio.");
    }

    double SA_lambda = -std::log(ratio_T);
    cout << "Start computing SA_lambda" << endl;
    cout << "SA_lambda is " << SA_lambda << endl;

    int success = 0;
    int failure = 0;

    NumericVector GR_guess_tr(GR_tr.length(), 0.0);
    NumericVector GR_guess_va(GR_va.length(), 0.0);

    cout << "Finished establishing GR_guess_tr" << endl;
    cout << "Dim of G: " << G.nrow() << " x " << G.ncol() << endl;
    cout << "Dim of E: " << E.nrow() << " x " << E.ncol() << endl;
    cout << "Dim of X_tr: " << X_tr.nrow() << " x " << X_tr.ncol() << endl;
    cout << "Dim of Y_tr: " << Y_tr.nrow() << " x " << Y_tr.ncol() << endl;

    NumericMatrix TG_tr = MatrixMul(G, X_tr);
    NumericMatrix TE_tr = MatrixMul(E, Y_tr);

    cout << "Finished establishing TG_tr and TE_tr!" << endl;

    float part = static_cast<float>(genes) /
                 static_cast<float>(genes + envi);

    NumericMatrix G_best = clone(G);
    NumericMatrix E_best = clone(E);

    NumericVector best = NumericVector::create(
        Named("iter") = 0,
        Named("obj") = R_PosInf,
        Named("rho") = NA_REAL,
        Named("GRdif") = R_PosInf
    );

    // Ran's original code declared this as an empty vector and then used [0].
    NumericVector best_global = NumericVector::create(
        R_PosInf, NA_REAL, R_PosInf
    );

    NumericVector temp_vector;

    char select = 'G';
    char coerce_to_zero = 'N';
    char deal_with_freedom = 'N';

    int whichRow = 0;
    int whichCol = 0;

    double delta = 0.0;
    double pearson = NA_REAL;
    double GR_mean_diff = 0.0;
    double obj_new = R_PosInf;
    double temp_value = 0.0;
    double temp_value_2 = MAX_RATIO;

    // Keep Ran's 500k status cadence for long runs, but allow short tests
    // to report at their own requested iteration limit.
    int status_freq = static_cast<int>(
        std::min(500000.0, std::max(1.0, SA_numIters))
    );

    int freedomavail = num_exp;
    int freedomusing = traits * (genes + envi);

    float freedomratio = 0.0f;
    float perturborzero = 0.0f;

    double obj = 1e30;

    cout << "Finished establishing best!" << endl;
    cout << "About to start!" << endl;

    while (SA_iter < SA_numIters) {
        float current = static_cast<float>(R::runif(0, 1));
        whichRow = static_cast<int>(std::floor(R::runif(0, traits)));

        if (current <= part) {
            select = 'G';
            whichCol = static_cast<int>(std::floor(R::runif(0, genes)));
        } else {
            select = 'E';
            whichCol = static_cast<int>(std::floor(R::runif(0, envi)));
        }

        perturborzero = static_cast<float>(R::runif(0, 1));

        if (freedomusing <= 0) freedomusing = 1;
        freedomratio = static_cast<float>(freedomavail) /
                       static_cast<float>(freedomusing);

        // Keep the probability in a valid range if numerical drift occurs.
        if (!R_finite(freedomratio)) freedomratio = 0.0f;
        freedomratio = std::max(0.0f, std::min(1.0f, freedomratio));

        deal_with_freedom = 'N';

        if (perturborzero <= freedomratio) {
            coerce_to_zero = 'N';
            delta = R::runif(-pBad / 10.0, pBad / 10.0);

            if (select == 'G') {
                if (G(whichRow, whichCol) == 0.0) {
                    deal_with_freedom = '+';
                }
                temp_value = G(whichRow, whichCol);
                temp_vector = copyMatrixRow(TG_tr, whichRow);
                G(whichRow, whichCol) += delta;
                TG_tr(whichRow, _) =
                    TG_tr(whichRow, _) + delta * X_tr(whichCol, _);
            } else {
                if (E(whichRow, whichCol) == 0.0) {
                    deal_with_freedom = '+';
                }
                temp_value = E(whichRow, whichCol);
                temp_vector = copyMatrixRow(TE_tr, whichRow);
                E(whichRow, whichCol) += delta;
                TE_tr(whichRow, _) =
                    TE_tr(whichRow, _) + delta * Y_tr(whichCol, _);
            }
        } else {
            coerce_to_zero = 'Y';

            if (select == 'G') {
                temp_vector = copyMatrixRow(TG_tr, whichRow);

                if (G(whichRow, whichCol) != 0.0) {
                    deal_with_freedom = '-';
                    temp_value = G(whichRow, whichCol);
                    G(whichRow, whichCol) = 0.0;
                    TG_tr(whichRow, _) =
                        TG_tr(whichRow, _) - temp_value * X_tr(whichCol, _);
                } else {
                    temp_value = 0.0;
                }
            } else {
                temp_vector = copyMatrixRow(TE_tr, whichRow);

                if (E(whichRow, whichCol) != 0.0) {
                    deal_with_freedom = '-';
                    temp_value = E(whichRow, whichCol);
                    E(whichRow, whichCol) = 0.0;
                    TE_tr(whichRow, _) =
                        TE_tr(whichRow, _) - temp_value * Y_tr(whichCol, _);
                } else {
                    temp_value = 0.0;
                }
            }
        }

        NumericMatrix product = MatrixMul_schur(TG_tr, TE_tr);
        GR_mean_diff = 0.0;
        bool candidate_finite = true;

        for (int k = 0; k < num_exp; ++k) {
            GR_guess_tr[k] = sum(product(_, k)) / 1500.0;

            double predicted = GR_guess_tr[k];
            double observed = GR_tr[k];

            // Ran's intended objective is a capped multiplicative ratio.
            // The original code could divide by zero or take log(NaN).
            if (!R_finite(predicted) || !R_finite(observed) ||
                predicted <= 0.0 || observed <= 0.0) {
                temp_value_2 = MAX_RATIO;
            } else {
                double larger = std::max(predicted, observed);
                double smaller = std::min(predicted, observed);
                temp_value_2 = larger / smaller;

                if (!R_finite(temp_value_2) ||
                    temp_value_2 > MAX_RATIO ||
                    temp_value_2 < 1.0) {
                    temp_value_2 = MAX_RATIO;
                }
            }

            double term = GR_tr_weights[k] * std::log(temp_value_2);
            if (!R_finite(term)) {
                candidate_finite = false;
                break;
            }

            GR_mean_diff += term;
        }

        // Pearson was uninitialized in Ran's file. It is diagnostic only:
        // it is NOT used in the active objective function.
        pearson = safePearson(GR_tr, GR_guess_tr);

        if (candidate_finite) {
            obj_new = std::exp(GR_mean_diff / static_cast<double>(num_exp));
        } else {
            obj_new = R_PosInf;
        }

        double SA_s = static_cast<double>(SA_iter) / SA_numIters;
        SA_T = SA_Tinit * std::exp(-SA_lambda * SA_s);

        // Numerical underflow protection only. This does not change the
        // schedule while SA_T is representable.
        if (!R_finite(SA_T) || SA_T <= 0.0) {
            SA_T = std::numeric_limits<double>::min();
        }

        ++SA_iter;

        double SA_pAcc = 0.0;

        if (R_finite(obj_new)) {
            double log_accept = (obj - obj_new) / SA_T;

            if (log_accept >= 0.0) {
                SA_pAcc = 1.0;
            } else if (log_accept < -745.0) {
                SA_pAcc = 0.0;
            } else {
                SA_pAcc = std::exp(log_accept);
            }
        }

        if (!R_finite(SA_pAcc) || SA_pAcc < 0.0) {
            SA_pAcc = 0.0;
        }
        if (SA_pAcc > 1.0) {
            SA_pAcc = 1.0;
        }

        double SA_r = R::runif(0, 1);

        if (SA_r < SA_pAcc) {
            if (obj > obj_new) {
                G_best = clone(G);
                E_best = clone(E);

                best["iter"] = SA_iter;
                best["obj"] = obj_new;
                best["rho"] = pearson;
                best["GRdif"] = GR_mean_diff;

                ++success;
            }

            obj = obj_new;

            if (deal_with_freedom == '-') {
                --freedomusing;
            } else if (deal_with_freedom == '+') {
                ++freedomusing;
            }
        } else {
            // Reject proposal and restore previous state.
            if (select == 'G') {
                G(whichRow, whichCol) = temp_value;
                TG_tr(whichRow, _) = temp_vector;
            } else {
                E(whichRow, whichCol) = temp_value;
                TE_tr(whichRow, _) = temp_vector;
            }

            ++iCirc;
            circBuf[iCirc % numCirc] = SA_pAcc;
            sumCirc = sum(circBuf);
            ++failure;

            pBad = sumCirc / static_cast<double>(numCirc);
            if (!R_finite(pBad) || pBad < 0.0) {
                pBad = 0.0;
            }
        }

        deal_with_freedom = 'N';

        if (SA_iter % status_freq == 0 || SA_iter == SA_numIters) {
            cout << "Iter " << SA_iter
                 << " pBad " << pBad
                 << " T " << SA_T
                 << " Obj " << obj
                 << " Rho " << pearson
                 << " GRdif " << GR_mean_diff
                 << " success " << success
                 << " failure " << failure
                 << " obj_new " << obj_new
                 << " SA_pAcc " << SA_pAcc
                 << " Delta " << delta
                 << " SA_r " << SA_r
                 << " freedomratio " << freedomratio
                 << " i: " << i
                 << endl;

            ofstream outfile(filename_report, ios::out | ios::app);
            outfile << "Iter " << SA_iter
                    << " pBad " << pBad
                    << " T " << SA_T
                    << " Obj " << obj
                    << " Rho " << pearson
                    << " GRdif " << GR_mean_diff
                    << " success " << success
                    << " failure " << failure
                    << " obj_new " << obj_new
                    << " SA_pAcc " << SA_pAcc
                    << " Delta " << delta
                    << " SA_r " << SA_r
                    << " freedomratio " << freedomratio
                    << endl;
        }

        // Preserve Ran's objective-based early stopping.
        if (obj < obj_best ||
            (num_cycle == 2 && SA_iter == static_cast<int>(SA_numIters) - 1)) {

            NumericVector GR_guess_va =
                predictGrowth(G_best, E_best, X_va, Y_va);

            // Return best-so-far model consistently. This is what Ran's
            // reporting code describes and prevents a rejected current
            // proposal from being returned accidentally.
            NumericVector GR_best_tr =
                predictGrowth(G_best, E_best, X_tr, Y_tr);

            cout << "Good enough\n";
            cout << "iter " << SA_iter
                 << " obj " << obj
                 << " rho " << pearson
                 << " GRdif " << GR_mean_diff << '\n';

            {
                ofstream outfile(filename_report, ios::out | ios::app);
                outfile << "Good enough\n";
                outfile << "iter " << best[0]
                        << " obj " << best[1]
                        << " rho " << best[2]
                        << " GRdif " << best[3] << endl;
                outfile << "Training:\nLab Growth Rates:\n"
                        << GR_tr << endl;
                outfile << "Dot Production Prediction of Lab Growth Rates:\n"
                        << GR_best_tr << endl;
                outfile << "Testing:\nLab Growth Rates:\n"
                        << GR_va << endl;
                outfile << "Dot Production Prediction of Lab Growth Rates:\n"
                        << GR_guess_va << endl;
            }

            {
                ofstream outfile_2(filename_result, ios::out | ios::app);
                outfile_2 << "G after training: " << G_best
                          << '\n'
                          << "E after training: " << E_best
                          << endl;
            }

            return safeResult(
                G_best, E_best, GR_best_tr,
                SA_iter, GR_mean_diff
            );
        }
    }

    // -------------------------------------------------------------------------
    // Iteration limit reached without meeting obj_best.
    // Ran's original retry structure is retained, but unsafe vector indexing
    // has been removed.
    // -------------------------------------------------------------------------

    cout << "Cannot move further" << endl;
    cout << best << endl;

    NumericVector pred_rate =
        predictGrowth(G_best, E_best, X_tr, Y_tr);

    NumericVector pred_rate_va =
        predictGrowth(G_best, E_best, X_va, Y_va);

    // best_global is now valid before [0] is accessed.
    if (R_finite(best[1]) && best[1] < best_global[0]) {
        best_global = NumericVector::create(
            best[1], best[2], best[3]
        );
        global["best_global"] = best_global;
        cout << "best vector " << best_global << endl;
    }

    {
        ofstream outfile(filename_report, ios::out | ios::app);
        outfile << "Cannot move further" << endl;
        outfile << "iter " << best[0]
                << " obj " << best[1]
                << " rho " << best[2]
                << " GRdif " << best[3] << endl;
        outfile << "Training:\nLab Growth Rates:\n"
                << GR_tr << endl;
        outfile << "Dot Production Prediction of Lab Growth Rates:\n"
                << pred_rate << endl;
        outfile << "Testing:\nLab Growth Rates:\n"
                << GR_va << endl;
        outfile << "Dot Production Prediction of Lab Growth Rates:\n"
                << pred_rate_va << endl;

        if (R_finite(best_global[0])) {
            outfile << "Best performance so far:\n"
                    << "Obj: " << best_global[0]
                    << " Rho: " << best_global[1]
                    << " Diff: " << best_global[2]
                    << endl;
        }
    }

    {
        ofstream outfile_2(filename_result, ios::out | ios::app);
        outfile_2 << "G after training: " << G_best
                  << '\n'
                  << "E after training: " << E_best
                  << endl;
    }

    ++num_cycle;

    if (num_cycle > 3) {
        num_cycle = 1;
        ++num_round;

        if (num_round > 3) {
            cout << "Cannot get a good solution. Raise the goal of obj by 100%"
                 << endl;

            obj_best = obj_best * 2.0;
            global["obj_best"] = obj_best;  // persist intended change
            num_round = 1;

            cout << "Now the goal of obj is: " << obj_best
                 << " Round " << num_round
                 << " Cycle " << num_cycle
                 << endl;

            ofstream outfile(filename_report, ios::out | ios::app);
            outfile << "Cannot get a good solution. Raise the goal of obj by 100%\n";
            outfile << "Now the goal of obj is: " << obj_best
                    << " Round " << num_round
                    << " Cycle " << num_cycle
                    << endl;
        }

        cout << "G, E redefined. Anneal again with new G and E as input"
             << endl;

        {
            ofstream outfile(filename_report, ios::out | ios::app);
            outfile << "G, E redefined. Anneal again with new G and E as input"
                    << endl;
        }

        NumericVector G_initial = rnorm(traits * genes);
        G_initial.attr("dim") = Dimension(traits, genes);

        NumericVector E_initial = rnorm(traits * envi);
        E_initial.attr("dim") = Dimension(traits, envi);

        NumericMatrix G_restart = as<NumericMatrix>(G_initial);
        NumericMatrix E_restart = as<NumericMatrix>(E_initial);

        {
            ofstream outfile_2(filename_result, ios::out | ios::app);
            outfile_2 << "Initial G: " << G_restart
                      << '\n'
                      << "Initial E: " << E_restart
                      << endl;
        }

        return Train_SA_C(
            G_restart, E_restart,
            X_tr, Y_tr, GR_tr,
            X_va, Y_va, GR_va,
            num_cycle, num_round, i,
            T_range, GR_tr_weights
        );
    }

    cout << "Anneal again with the best G and E so far as input"
         << endl;

    {
        ofstream outfile(filename_report, ios::out | ios::app);
        outfile << "Anneal again with the best G and E so far as input"
                << endl;
    }

    return Train_SA_C(
        G_best, E_best,
        X_tr, Y_tr, GR_tr,
        X_va, Y_va, GR_va,
        num_cycle, num_round, i,
        T_range, GR_tr_weights
    );
}

NumericMatrix MatrixMul(NumericMatrix x, NumericMatrix y) {
    Eigen::Map<Eigen::MatrixXd> X =
        as<Eigen::Map<Eigen::MatrixXd> >(x);
    Eigen::Map<Eigen::MatrixXd> Y =
        as<Eigen::Map<Eigen::MatrixXd> >(y);
    Eigen::MatrixXd Z = X * Y;
    return wrap(Z);
}

NumericMatrix MatrixMul_schur(NumericMatrix x, NumericMatrix y) {
    arma::mat X = as<arma::mat>(x);
    arma::mat Y = as<arma::mat>(y);
    arma::mat Z = X % Y;
    return Rcpp::NumericMatrix(wrap(Z));
}
