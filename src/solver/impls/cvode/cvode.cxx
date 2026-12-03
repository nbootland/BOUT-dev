/**************************************************************************
 * Interface to SUNDIALS CVODE
 *
 *
 **************************************************************************
 * Copyright 2010-2026 BOUT++ contributors
 *
 * Contact: Ben Dudson, dudson2@llnl.gov
 *
 * This file is part of BOUT++.
 *
 * BOUT++ is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * BOUT++ is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with BOUT++.  If not, see <http://www.gnu.org/licenses/>.
 *
 **************************************************************************/

#include "bout/build_defines.hxx"
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "cvode.hxx"

#if BOUT_HAS_CVODE

#include "../../sundials_nvector_interface.hxx"

#include "bout/bout_enum_class.hxx"
#include "bout/bout_types.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/build_config.hxx"
#include "bout/field2d.hxx"
#include "bout/field3d.hxx"
#include "bout/globals.hxx"
#include "bout/mesh.hxx"
#include "bout/mpi_wrapper.hxx"
#include "bout/msg_stack.hxx"
#include "bout/options.hxx"
#include "bout/output.hxx"
#include "bout/petsc_preconditioner.hxx"
#include "bout/petsclib.hxx"
#include "bout/region.hxx"
#include "bout/solver.hxx"
#include "bout/sundials_backports.hxx"
#include "bout/unused.hxx"
#include "bout/utils.hxx"

#include "fmt/core.h"
#include "fmt/format.h"

#include <cvode/cvode.h>
#include <cvode/cvode_bbdpre.h>
#include <cvode/cvode_ls.h>

#include <sunlinsol/sunlinsol_spbcgs.h>
#include <sunlinsol/sunlinsol_spfgmr.h>
#include <sunlinsol/sunlinsol_sptfqmr.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

BOUT_ENUM_CLASS_NS(bout, positivity_constraint, none, positive, non_negative, negative,
                   non_positive);

BOUT_ENUM_CLASS_NS(bout, linear_solver, gmres, fgmres, tfqmr, bcgs);

// NOLINTBEGIN(readability-identifier-length)
namespace {
int cvode_linear_rhs(BoutReal t, N_Vector u, N_Vector du, void* user_data);
int cvode_nonlinear_rhs(BoutReal t, N_Vector u, N_Vector du, void* user_data);
int cvode_bbd_rhs(sunindextype Nlocal, BoutReal t, N_Vector u, N_Vector du,
                  void* user_data);

int cvode_pre(BoutReal t, N_Vector yy, N_Vector yp, N_Vector rvec, N_Vector zvec,
              BoutReal gamma, BoutReal delta, int lr, void* user_data);

int cvode_jac(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y, N_Vector fy,
              void* user_data, N_Vector tmp);
int cvode_jtimes_scaled(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y, N_Vector fy,
                        void* user_data, N_Vector tmp);

/// Saves the first N right-hand sides that CVODE passes to SPGMR. SUNDIALS
/// calls the solver through a function pointer with no user data, so the
/// state lives here; one CVODE solver per run.
///
/// Each record is 9 header values, then b, the error weights and the state y,
/// each in local row order:
///   t, gamma, tol, h, q, nsteps, nniters, nliters, nlocal,
///   b[nlocal], w[nlocal], y[nlocal]
/// tol is the delta SPGMR stops at: |w * P^-1 r|_2 < tol with left
/// preconditioning. y is the current Newton iterate. nliters counts the linear
/// iterations before this solve, so the next record's minus this one's is
/// this solve's count.
struct LinearRhsRecorder {
  int remaining{0};
  void* cvode_mem{nullptr};
  int (*solve)(SUNLinearSolver, SUNMatrix, N_Vector, N_Vector, sunrealtype){nullptr};
  std::FILE* file{nullptr};
  /// Per record: flag, residual norm, iterations, nlocal, then x[nlocal]
  std::FILE* xfile{nullptr};
};
LinearRhsRecorder linear_rhs_recorder;

void writeArray(std::FILE* file, N_Vector v, sunindextype n) {
  const sunrealtype* data = N_VGetArrayPointer(v);
  if (data == nullptr) {
    throw BoutException("solver:save_linear_rhs needs a vector with local data");
  }
  std::fwrite(data, sizeof(sunrealtype), n, file);
}

int recordingSolve(SUNLinearSolver S, SUNMatrix A, N_Vector x, N_Vector b,
                   sunrealtype tol) {
  auto& rec = linear_rhs_recorder;
  if (rec.remaining > 0) {
    sunrealtype t{0}, gamma{0}, h{0};
    int q{0};
    long nsteps{0}, nniters{0}, nliters{0};
    N_Vector y{nullptr};
    CVodeGetCurrentTime(rec.cvode_mem, &t);
    CVodeGetCurrentGamma(rec.cvode_mem, &gamma);
    CVodeGetCurrentStep(rec.cvode_mem, &h);
    CVodeGetCurrentOrder(rec.cvode_mem, &q);
    CVodeGetNumSteps(rec.cvode_mem, &nsteps);
    CVodeGetNumNonlinSolvIters(rec.cvode_mem, &nniters);
    CVodeGetNumLinIters(rec.cvode_mem, &nliters);
    CVodeGetCurrentState(rec.cvode_mem, &y);
    // CVODE sets the scaling vectors to its error weights before each solve
    N_Vector w = static_cast<SUNLinearSolverContent_SPGMR>(S->content)->s1;
    if (w == nullptr) {
      throw BoutException("solver:save_linear_rhs: SPGMR has no scaling vector");
    }
    const sunindextype n = N_VGetLocalLength(b);
    const sunrealtype header[9] = {t,
                                   gamma,
                                   tol,
                                   h,
                                   static_cast<sunrealtype>(q),
                                   static_cast<sunrealtype>(nsteps),
                                   static_cast<sunrealtype>(nniters),
                                   static_cast<sunrealtype>(nliters),
                                   static_cast<sunrealtype>(n)};
    std::fwrite(header, sizeof(sunrealtype), 9, rec.file);
    writeArray(rec.file, b, n);
    writeArray(rec.file, w, n);
    writeArray(rec.file, y, n);
    std::fflush(rec.file);
  }
  const bool recorded = rec.remaining > 0;
  const int flag = rec.solve(S, A, x, b, tol);
  if (recorded) {
    if (rec.xfile != nullptr) {
      const sunindextype n = N_VGetLocalLength(b);
      const sunrealtype h4[4] = {static_cast<sunrealtype>(flag), SUNLinSolResNorm(S),
                                 static_cast<sunrealtype>(SUNLinSolNumIters(S)),
                                 static_cast<sunrealtype>(n)};
      std::fwrite(h4, sizeof(sunrealtype), 4, rec.xfile);
      writeArray(rec.xfile, x, n);
      std::fflush(rec.xfile);
    }
    if (--rec.remaining == 0) {
      std::fclose(rec.file);
      rec.file = nullptr;
      if (rec.xfile != nullptr) {
        std::fclose(rec.xfile);
        rec.xfile = nullptr;
      }
    }
  }
  return flag;
}

/// One GMRES solve seen by controlSolve
struct LinearSolveInfo {
  sunrealtype h, gamma, tol, r0, rend;
  int iters;
  int flag;     ///< the solver's own flag
  bool failed;  ///< what CVODE was told (not converged)
};

/// State for the GMRES-aware step control. Like the recorder, SUNDIALS calls
/// the solve through a pointer with no user data; one CVODE solver per run.
struct LinearControl {
  void* cvode_mem{nullptr};
  int (*solve)(SUNLinearSolver, SUNMatrix, N_Vector, N_Vector, sunrealtype){nullptr};
  bool strict{false};
  sunrealtype accept{1.0};
  bool right{false}; ///< stop norm is |s1 r| (right or no preconditioning)
  std::vector<LinearSolveInfo> since_step;
  long rejected{0}, near_accepted{0};
};
LinearControl linear_control;

N_Vector scalingVector(SUNLinearSolver S) {
  switch (SUNLinSolGetID(S)) {
  case SUNLINEARSOLVER_SPGMR:
    return static_cast<SUNLinearSolverContent_SPGMR>(S->content)->s1;
  case SUNLINEARSOLVER_SPFGMR:
    return static_cast<SUNLinearSolverContent_SPFGMR>(S->content)->s1;
  default:
    return nullptr;
  }
}

int controlSolve(SUNLinearSolver S, SUNMatrix A, N_Vector x, N_Vector b,
                 sunrealtype tol) {
  auto& lc = linear_control;
  LinearSolveInfo info{};
  CVodeGetCurrentStep(lc.cvode_mem, &info.h);
  CVodeGetCurrentGamma(lc.cvode_mem, &info.gamma);
  info.tol = tol;
  // Initial residual in GMRES's stop norm (x0 = 0); only known without a left
  // preconditioner. Collective, as SPGMR's own norms.
  info.r0 = -1.0;
  if (lc.right) {
    N_Vector s1 = scalingVector(S);
    info.r0 = (s1 != nullptr) ? N_VWL2Norm(b, s1) : std::sqrt(N_VDotProd(b, b));
  }
  int flag = lc.solve(S, A, x, b, tol);
  info.flag = flag;
  info.iters = SUNLinSolNumIters(S);
  info.rend = SUNLinSolResNorm(S);
  if (flag == SUNLS_RES_REDUCED) {
    if (lc.accept > 1.0 and info.rend <= lc.accept * tol) {
      // Nearly converged: x was formed, accept it
      flag = SUN_SUCCESS;
      ++lc.near_accepted;
    } else if (lc.strict) {
      // CVODE would accept this on the first Newton iteration; refuse
      flag = SUNLS_CONV_FAIL;
      ++lc.rejected;
    }
  }
  info.failed = flag != SUN_SUCCESS and flag != SUNLS_RES_REDUCED;
  if (flag == SUNLS_RES_REDUCED) {
    // Not converged; CVODE accepts it only on the first Newton iteration
    info.failed = true;
  }
  lc.since_step.push_back(info);
  return flag;
}

/// Least-squares slope of log(iterations) on log(gamma) over recent converged
/// solves with at least 5 iterations; 1 if too few or too little spread.
struct IterFit {
  std::vector<std::pair<double, double>> pts; // (log gamma, log iters), ring
  std::size_t next{0};
  static constexpr std::size_t cap = 50;
  void add(double g, int k) {
    if (g <= 0 or k < 5) {
      return;
    }
    const std::pair<double, double> p{std::log(g), std::log(static_cast<double>(k))};
    if (pts.size() < cap) {
      pts.push_back(p);
    } else {
      pts[next] = p;
    }
    next = (next + 1) % cap;
  }
  double slope() const {
    if (pts.size() < 5) {
      return 1.0;
    }
    double mx = 0, my = 0;
    for (const auto& p : pts) {
      mx += p.first;
      my += p.second;
    }
    mx /= pts.size();
    my /= pts.size();
    double sxx = 0, sxy = 0;
    for (const auto& p : pts) {
      sxx += (p.first - mx) * (p.first - mx);
      sxy += (p.first - mx) * (p.second - my);
    }
    if (sxx / pts.size() < 0.01) { // gamma spread under ~10 %
      return 1.0;
    }
    return std::clamp(sxy / sxx, 0.5, 2.0);
  }
};
IterFit iter_fit;
} // namespace
// NOLINTEND(readability-identifier-length)

CvodeSolver::CvodeSolver(Options* opts)
    : Solver(opts), diagnose((*options)["diagnose"]
                                 .doc("Print solver diagnostic information?")
                                 .withDefault(false)),
      adams_moulton(
          (*options)["adams_moulton"]
              .doc("Use Adams Moulton implicit multistep. Otherwise BDF method.")
              .withDefault(false)),
      func_iter((*options)["func_iter"]
                    .doc("Use functional iteration instead of Newton")
                    .withDefault(adams_moulton)),
      max_order((*options)["cvode_max_order"]
                    .doc("Maximum order of method to use. <= 0 means default limit.")
                    .withDefault(-1)),
      stablimdet((*options)["cvode_stability_limit_detection"].withDefault(false)),
      abstol((*options)["atol"].doc("Absolute tolerance").withDefault(1.0e-12)),
      reltol((*options)["rtol"].doc("Relative tolerance").withDefault(1.0e-5)),
      use_vector_abstol((*options)["use_vector_abstol"]
                            .doc("Use separate absolute tolerance for each field")
                            .withDefault(false)),
      mxsteps((*options)["mxstep"]
                  .doc("Maximum number of internal steps between outputs.")
                  .withDefault(500)),
      max_timestep(
          (*options)["max_timestep"].doc("Maximum time step size").withDefault(0.0)),
      min_timestep(
          (*options)["min_timestep"].doc("Minimum time step size").withDefault(0.0)),
      start_timestep((*options)["start_timestep"]
                         .doc("Starting time step. = 0 then chosen by CVODE.")
                         .withDefault(0.0)),
      mxorder((*options)["mxorder"].doc("Maximum order").withDefault(-1)),
      max_nonlinear_iterations(
          (*options)["max_nonlinear_iterations"]
              .doc("Maximum number of nonlinear iterations allowed by CVODE before "
                   "reducing timestep.")
              .withDefault(3)),
      lsetup_frequency(
          (*options)["cvode_lsetup_frequency"]
              .doc("Linear solver setup frequency (CVodeSetLSetupFrequency). "
                   "0 uses the SUNDIALS default.")
              .withDefault(0)),
      jac_eval_frequency((*options)["cvode_jac_eval_frequency"]
                             .doc("Jacobian/preconditioner evaluation frequency "
                                  "(CVodeSetJacEvalFrequency). "
                                  "0 uses the SUNDIALS default.")
                             .withDefault(0)),
      apply_positivity_constraints(
          (*options)["apply_positivity_constraints"]
              .doc("Use CVODE function CVodeSetConstraints to constrain variables - the "
                   "constraint "
                   "to be applied is set by the positivity_constraint option in the "
                   "subsection for "
                   "each variable")
              .withDefault(false)),
      maxl((*options)["maxl"].doc("Maximum number of linear iterations").withDefault(5)),
      rightprec((*options)["rightprec"]
                    .doc("Use right preconditioner? Otherwise use left.")
                    .withDefault(false)),
      use_jacobian((*options)["use_jacobian"].withDefault(false)),
      precon_method(
          (*options)["cvode_precon_method"]
              .doc("Preconditioner to use with CVODE Newton iteration. "
                   "Choices: none (default), auto, user, petsc, bbd. "
                   "auto prefers user (if supplied), then petsc (if available), "
                   "then bbd.")
              .withDefault(CvodePreconMethod::none)),
      nvector_type((*options)["nvector"]
                       .doc("N_Vector backend to use: sundials or manyvector")
                       .withDefault(NVectorType::Sundials)),
      cvode_nonlinear_convergence_coef(
          (*options)["cvode_nonlinear_convergence_coef"]
              .doc("Safety factor used in the nonlinear convergence test")
              .withDefault(0.1)),
      cvode_linear_convergence_coef(
          (*options)["cvode_linear_convergence_coef"]
              .doc("Factor by which the Krylov linear solver’s convergence test constant "
                   "is reduced from the nonlinear solver test constant.")
              .withDefault(0.05)),
      save_jacobian((*options)["save_jacobian"]
                        .doc("Save PETSc Jacobian diagnostics to datadir")
                        .withDefault(false)),
      jacobian_export_kind((*options)["jacobian_export_kind"]
                               .doc("Which Jacobian to save for CVODE: system or rhs "
                                    "(scaled is not supported)")
                               .withDefault(bout::JacobianExportKind::system)),
      jacobian_export_trigger(
          (*options)["jacobian_export_trigger"]
              .doc("When to save CVODE Jacobians: output or linear_setup")
              .withDefault(bout::CvodeJacobianExportTrigger::linear_setup)),
      save_linear_rhs((*options)["save_linear_rhs"]
                          .doc("Save the right-hand side b, error weights and state "
                               "of the first N GMRES solves to datadir, one "
                               "linear_rhs.<rank>.bin per processor. 0 saves none.")
                          .withDefault(0)),
      precon_fresh_rhs(
          (*options)["cvode_precon_fresh_rhs"]
              .doc("Diagnostic: before each user preconditioner call, rerun the "
                   "rhs at CVODE's state, so the preconditioner does not use "
                   "coefficients from the last (perturbed) rhs call. Costs one "
                   "rhs per preconditioner call.")
              .withDefault(false)),
      step_trace((*options)["cvode_step_trace"]
                     .doc("Diagnostic: run CVODE one step at a time and write t, "
                          "step sizes, order, the counters and the weighted local "
                          "error estimate after each internal step to "
                          "step_trace.csv in datadir (rank 0)")
                     .withDefault(false)),
      linear_strict((*options)["cvode_linear_strict"]
                        .doc("Never accept an unconverged GMRES correction, on any "
                             "Newton iteration (CVODE accepts a reduced residual on "
                             "the first). The Newton solve fails instead.")
                        .withDefault(false)),
      linear_accept_factor(
          (*options)["cvode_linear_accept_factor"]
              .doc("Accept a GMRES solve whose final residual is within this "
                   "factor of its tolerance as converged; 1 accepts none")
              .withDefault(1.0)),
      linear_step_control(
          (*options)["cvode_linear_step_control"]
              .doc("Adaptive maximum step learned from GMRES: cut on a failed "
                   "solve by the residual reduction reached, hold when "
                   "iterations near the limit, relax otherwise")
              .withDefault(false)),
      lsc_hold((*options)["cvode_lsc_hold"]
                   .doc("Step control: hold the step limit when a step's largest "
                        "GMRES iteration count exceeds this fraction of the limit")
                   .withDefault(0.8)),
      lsc_relax((*options)["cvode_lsc_relax"]
                    .doc("Step control: growth of the step limit per quiet step")
                    .withDefault(1.3)),
      lsc_safety((*options)["cvode_lsc_safety"]
                     .doc("Step control: target fraction of the GMRES iteration "
                          "limit after a cut")
                     .withDefault(0.7)),
      lsc_wall_margin((*options)["cvode_lsc_wall_margin"]
                          .doc("Step control: the limit stays below this fraction of "
                               "the smallest recently failing step (the wall); 0 "
                               "turns the wall off")
                          .withDefault(0.85)),
      lsc_wall_relax((*options)["cvode_lsc_wall_relax"]
                         .doc("Step control: growth of the wall per step without a "
                              "failed solve")
                         .withDefault(1.01)),
      snapshot_after_t((*options)["cvode_snapshot_after_t"]
                           .doc("Diagnostic: from the first internal step past this "
                                "time, write ele, ewt, y and y' per rank to "
                                "snapshot.<rank>.bin; negative is off")
                           .withDefault(-1.0)),
      snapshot_steps((*options)["cvode_snapshot_steps"]
                         .doc("Diagnostic: number of steps to snapshot")
                         .withDefault(20)),
      lsc_enforce((*options)["cvode_lsc_enforce"]
                      .doc("Step control: while the step is above the limit, narrow "
                           "CVODE's fixed-step band so its next step change applies "
                           "the limit; false keeps the limit only on CVODE's own "
                           "step changes (Series 43 behaviour)")
                      .withDefault(true)),
      gmres_max_restarts((*options)["cvode_gmres_max_restarts"]
                             .doc("Restarts of SPGMR / SPFGMR; 0 (SUNDIALS' default) "
                                  "stops at maxl iterations")
                             .withDefault(0)),
      jtimes_sigma_factor(
          (*options)["cvode_jtimes_sigma_factor"]
              .doc("Diagnostic: CVODE's difference-quotient Jv with increment "
                   "sigma = factor / ||v||; 1 with cvode_jtimes_maxnorm = false "
                   "leaves CVODE's own product")
              .withDefault(1.0)),
      jtimes_maxnorm((*options)["cvode_jtimes_maxnorm"]
                         .doc("Diagnostic: size the Jv increment by the max-norm "
                              "of v*ewt instead of its WRMS norm")
                         .withDefault(false)),
      jtimes_check((*options)["cvode_jtimes_check"]
                       .doc("Diagnostic: every k-th Jv product, compare one-sided "
                            "differences at 10, 1, 0.1, 0.01 times the increment with "
                            "a central difference; write jtimes_check.csv. 0 is off")
                       .withDefault(0)),
      debug_checks((*options)["cvode_debug_checks"]
                       .doc("Diagnostic: 1 counts state write-backs in rhs and psolve "
                            "and tests the preconditioner's linearity; 2 also its "
                            "sensitivity to stale rhs fields (perturbs the run); "
                            "debug_checks.csv per output")
                       .withDefault(0)),
      petsc_check((*options)["cvode_petsc_check"]
                      .doc("With cvode_precon_method=petsc, print each "
                           "preconditioner setup to stderr, and compare each "
                           "coloured Jacobian with differences of the rhs")
                      .withDefault(false)),
      petsc_check_scale((*options)["cvode_petsc_check_scale"]
                            .doc("With cvode_petsc_check, scale the check's vectors "
                                 "v by this factor; 1 takes CVODE's weighted size 1")
                            .withDefault(1.0)),
      petsc_dense_probe(
          (*options)["cvode_petsc_dense_probe"]
              .doc("With cvode_precon_method=petsc, at the first fresh coloured "
                   "Jacobian, difference every column alone and save the responses "
                   "outside the colouring's pattern to dense_probe.<rank>.csv")
              .withDefault(false)),
      suncontext(createSUNContext(BoutComm::get())) {
  supports_constraints = false; // This solver doesn't have constraints
  canReset = true;

  if (step_trace or linear_step_control or snapshot_after_t >= 0) {
    monitor_timestep = true;
  }

  if ((*options)["use_precon"].isSet()) {
    throw BoutException("solver:use_precon is deprecated for CVODE and is now "
                        "ignored. To reproduce behaviour of use_precon=true, "
                        "set cvode_precon_method=user. This enables the Hermes-3 "
                        "physical preconditioners.\n");
  }

  // Add diagnostics to output
  // Needs to be in constructor not init() because init() is called after
  // Solver::outputVars()
  add_int_diagnostic(nsteps, "cvode_nsteps", "Cumulative number of internal steps");
  add_int_diagnostic(nfevals, "cvode_nfevals", "No. of calls to r.h.s.  function");
  add_int_diagnostic(nniters, "cvode_nniters", "No. of nonlinear solver iterations");
  add_int_diagnostic(npevals, "cvode_npevals", "No. of preconditioner solves");
  add_int_diagnostic(nliters, "cvode_nliters", "No. of linear iterations");
  add_BoutReal_diagnostic(last_step, "cvode_last_step",
                          "Step size used for the last step before each output");
  add_int_diagnostic(last_order, "cvode_last_order",
                     "Order used during the last step before each output");
  add_int_diagnostic(num_fails, "cvode_num_fails",
                     "No. of local error test failures that have occurred");
  add_int_diagnostic(nonlin_fails, "cvode_nonlin_fails",
                     "No. of nonlinear convergence failures");
  add_int_diagnostic(stab_lims, "cvode_stab_lims",
                     "No. of order reductions due to stability limit detection");
}

CvodeSolver::~CvodeSolver() {
  if (cvode_initialised) {
    N_VDestroy(uvec);
    CVodeFree(&cvode_mem);
    SUNLinSolFree(sun_solver);
    SUNNonlinSolFree(nonlinear_solver);
#if BOUT_HAS_PETSC
    if (petsc_ksp != nullptr) {
      KSPDestroy(&petsc_ksp);
    }
    if (petsc_r != nullptr) {
      VecDestroy(&petsc_r);
    }
    if (petsc_z != nullptr) {
      VecDestroy(&petsc_z);
    }
    if (petsc_x != nullptr) {
      VecDestroy(&petsc_x);
    }
    if (petsc_f != nullptr) {
      VecDestroy(&petsc_f);
    }
    if (petsc_jac_computed != nullptr) {
      MatDestroy(&petsc_jac_computed);
    }
    if (petsc_mf_matrix != nullptr) {
      MatDestroy(&petsc_mf_matrix);
    }
    if (petsc_jac_block != nullptr) {
      MatDestroy(&petsc_jac_block);
    }
    if (petsc_mf_weights != nullptr) {
      N_VDestroy(petsc_mf_weights);
    }
#endif
  }
}

#if BOUT_HAS_PETSC
void CvodeSolver::exportMatrixAndMetadata(bout::JacobianExportKind kind,

                                          Mat jacobian) {

  Solver::writeOnceJacobianMetadata("cvode");
  Solver::writeJacobianMatrix(kind, jacobian);
}

void CvodeSolver::saveDiagnosticJacobian(bout::JacobianExportKind kind, Vec x, BoutReal t,
                                         BoutReal gamma) {
  if (kind == bout::JacobianExportKind::scaled) {
    throw BoutException("solver:jacobian_export_kind=scaled is not supported for CVODE");
  }

  petsc_t = t;
  petsc_gamma = gamma;

  PetscPreconditioner diagnostic_preconditioner;
  Field3D index = globalIndex(0);
  BOUT_DO_PETSC(diagnostic_preconditioner.createJacobianPattern(
      index, *options, getLocalN(), n2Dvars(), n3Dvars(), BoutComm::get()));

  if (kind == bout::JacobianExportKind::rhs) {
    BOUT_DO_PETSC(diagnostic_preconditioner.updateColoring(
        CvodeSolver::petscFormRhsFunction, this));
  } else {
    BOUT_DO_PETSC(
        diagnostic_preconditioner.updateColoring(CvodeSolver::petscFormFunction, this));
  }

  Vec diagnostic_f{nullptr};
  BOUT_DO_PETSC(VecDuplicate(x, &diagnostic_f));
  if (kind == bout::JacobianExportKind::rhs) {
    BOUT_DO_PETSC(CvodeSolver::petscFormRhsFunction(nullptr, x, diagnostic_f, this));
  } else {
    BOUT_DO_PETSC(CvodeSolver::petscFormFunction(nullptr, x, diagnostic_f, this));
  }
  BOUT_DO_PETSC(MatFDColoringSetF(diagnostic_preconditioner.coloring(), diagnostic_f));

  Mat diagnostic_jacobian = diagnostic_preconditioner.jacobian();
  BOUT_DO_PETSC(MatZeroEntries(diagnostic_jacobian));
  BOUT_DO_PETSC(MatFDColoringApply(diagnostic_jacobian,
                                   diagnostic_preconditioner.coloring(), x, nullptr));
  BOUT_DO_PETSC(MatAssemblyBegin(diagnostic_jacobian, MAT_FINAL_ASSEMBLY));
  BOUT_DO_PETSC(MatAssemblyEnd(diagnostic_jacobian, MAT_FINAL_ASSEMBLY));
  exportMatrixAndMetadata(kind, diagnostic_jacobian);
  BOUT_DO_PETSC(VecDestroy(&diagnostic_f));
}

void CvodeSolver::maybeExportJacobian(Mat system_jacobian, Vec x, BoutReal t,
                                      BoutReal gamma) {
  if (!save_jacobian
      or jacobian_export_trigger != bout::CvodeJacobianExportTrigger::linear_setup) {
    return;
  }

  if (jacobian_export_kind == bout::JacobianExportKind::system) {
    exportMatrixAndMetadata(jacobian_export_kind, system_jacobian);
    return;
  }

  saveDiagnosticJacobian(jacobian_export_kind, x, t, gamma);
}

void CvodeSolver::maybeExportOutputJacobian(BoutReal t) {
  if (!save_jacobian
      or jacobian_export_trigger != bout::CvodeJacobianExportTrigger::output) {
    return;
  }

  Vec x{nullptr};
  BOUT_DO_PETSC(VecCreate(BoutComm::get(), &x));
  BOUT_DO_PETSC(VecSetSizes(x, getLocalN(), PETSC_DETERMINE));
  BOUT_DO_PETSC(VecSetType(x, VECMPI));
  BOUT_DO_PETSC(VecSetUp(x));

  BoutReal* xdata = nullptr;
  BOUT_DO_PETSC(VecGetArray(x, &xdata));
  save_vars(xdata);
  BOUT_DO_PETSC(VecRestoreArray(x, &xdata));

  saveDiagnosticJacobian(bout::JacobianExportKind::rhs, x, t, 0.0);
  BOUT_DO_PETSC(VecDestroy(&x));
}
#endif

/**************************************************************************
 * Initialise
 **************************************************************************/

int CvodeSolver::init() {
  const auto backend = nvector_backend();

  Solver::init();
  backend.ensure_manyvector_available();

  output_progress.write("Initialising SUNDIALS' CVODE solver\n");

  // Calculate number of variables (in generic_solver)
  const int local_N = getLocalN();

  // Get total problem size
  int neq{0};
  if (bout::globals::mpi->MPI_Allreduce(&local_N, &neq, 1, MPI_INT, MPI_SUM,
                                        BoutComm::get())
      != 0) {
    throw BoutException("Allreduce localN -> GlobalN failed!\n");
  }

  output_info.write("\t3d fields = {:d}, 2d fields = {:d} neq={:d}, local_N={:d}\n",
                    n3Dvars(), n2Dvars(), neq, local_N);
  output_info.write("\tUsing {} N_Vector backend\n", backend.backend_name());

  // Allocate memory
  uvec = backend.create_state_vector(local_N, neq);

  if (adams_moulton) {
    // By default use functional iteration for Adams-Moulton
    output_info.write("\tUsing Adams-Moulton implicit multistep method\n");
  } else {
    // Use Newton iteration for BDF
    output_info.write("\tUsing BDF method\n");
  }

  const auto lmm = adams_moulton ? CV_ADAMS : CV_BDF;

  cvode_mem = callWithSUNContext(CVodeCreate, suncontext, lmm);
  if (cvode_mem == nullptr) {
    throw BoutException("CVodeCreate failed\n");
  }

  // For callbacks, need pointer to solver object
  if (CVodeSetUserData(cvode_mem, this) != CV_SUCCESS) {
    throw BoutException("CVodeSetUserData failed\n");
  }

#if SUNDIALS_VERSION_MAJOR >= 6
  // Set the default RHS to linear, then pass nonlinear rhs to NL solver
  if (CVodeInit(cvode_mem, cvode_linear_rhs, simtime, uvec) != CV_SUCCESS) {
    throw BoutException("CVodeInit failed\n");
  }
#else
  if (CVodeInit(cvode_mem, cvode_nonlinear_rhs, simtime, uvec) != CV_SUCCESS) {
    throw BoutException("CVodeInit failed\n");
  }
#endif

  if (mxorder > 0) {
    output_warn << "WARNING: Option 'mxorder' is deprecated. Please use "
                   "'cvode_max_order' instead\n";
    if (CVodeSetMaxOrd(cvode_mem, mxorder) != CV_SUCCESS) {
      throw BoutException("CVodeSetMaxOrder failed\n");
    }
  }
  if (max_order > 0) {
    if (CVodeSetMaxOrd(cvode_mem, max_order) != CV_SUCCESS) {
      throw BoutException("CVodeSetMaxOrder failed\n");
    }
  }

  if (CVodeSetStabLimDet(cvode_mem, static_cast<int>(stablimdet)) != CV_SUCCESS) {
    throw BoutException("CVodeSetStabLimDet failed\n");
  }

  if (use_vector_abstol) {
    std::vector<BoutReal> f2dtols;
    f2dtols.reserve(f2d.size());
    std::transform(begin(f2d), end(f2d), std::back_inserter(f2dtols),
                   [this](const VarStr<Field2D>& f2) {
                     auto& f2_options = Options::root()[f2.name];
                     const auto wrong_name = f2_options.isSet("abstol");
                     if (wrong_name) {
                       output_warn << "WARNING: Option 'abstol' for field " << f2.name
                                   << " is deprecated. Please use 'atol' instead\n";
                     }
                     const std::string atol_name = wrong_name ? "abstol" : "atol";
                     return f2_options[atol_name].withDefault(abstol);
                   });

    std::vector<BoutReal> f3dtols;
    f3dtols.reserve(f3d.size());
    std::transform(begin(f3d), end(f3d), std::back_inserter(f3dtols),
                   [this](const VarStr<Field3D>& f3) {
                     return Options::root()[f3.name]["atol"].withDefault(abstol);
                   });

    N_Vector abstolvec =
        backend.clone_vector_like(uvec, "SUNDIALS memory allocation (abstol vector)");

    backend.fill_vector_values(abstolvec, f2dtols, f3dtols);

    if (CVodeSVtolerances(cvode_mem, reltol, abstolvec) != CV_SUCCESS) {
      throw BoutException("CVodeSVtolerances failed\n");
    }

    N_VDestroy(abstolvec);
  } else {
    if (CVodeSStolerances(cvode_mem, reltol, abstol) != CV_SUCCESS) {
      throw BoutException("CVodeSStolerances failed\n");
    }
  }

  if (CVodeSetMaxNumSteps(cvode_mem, mxsteps) != CV_SUCCESS) {
    throw BoutException("CVodeSetMaxNumSteps failed\n");
  }

  if (CVodeSetMaxStep(cvode_mem, max_timestep) != CV_SUCCESS) {
    throw BoutException("CVodeSetMaxStep failed\n");
  }

  if (CVodeSetMinStep(cvode_mem, min_timestep) != CV_SUCCESS) {
    throw BoutException("CVodeSetMinStep failed\n");
  }

  if (CVodeSetInitStep(cvode_mem, start_timestep) != CV_SUCCESS) {
    throw BoutException("CVodeSetInitStep failed\n");
  }

  if (CVodeSetMaxNonlinIters(cvode_mem, max_nonlinear_iterations) != CV_SUCCESS) {
    throw BoutException("CVodeSetMaxNonlinIters failed\n");
  }

#if SUNDIALS_VERSION_MAJOR >= 6
  if (CVodeSetLSetupFrequency(cvode_mem, lsetup_frequency) != CV_SUCCESS) {
    throw BoutException("CVodeSetLSetupFrequency failed\n");
  }
#endif

  if (apply_positivity_constraints) {
    auto f2d_constraints = create_constraints(f2d);
    auto f3d_constraints = create_constraints(f3d);

    N_Vector constraints_vec = backend.clone_vector_like(
        uvec, "SUNDIALS memory allocation (positivity constraints vector)");

    backend.fill_vector_values(constraints_vec, f2d_constraints, f3d_constraints);

    if (CVodeSetConstraints(cvode_mem, constraints_vec) != CV_SUCCESS) {
      throw BoutException("CVodeSetConstraints failed\n");
    }

    N_VDestroy(constraints_vec);
  }

  CvodePreconMethod selected_precon = precon_method;
  if (selected_precon == CvodePreconMethod::Auto) {
    if (hasPreconditioner()) {
      selected_precon = CvodePreconMethod::user;
    } else if (bout::build::has_petsc) {
      selected_precon = CvodePreconMethod::petsc;
    } else {
      selected_precon = CvodePreconMethod::bbd;
    }
  }

  if (save_jacobian) {
#if !BOUT_HAS_PETSC
    throw BoutException("solver:save_jacobian for CVODE requires PETSc support.");
#else
    if (jacobian_export_kind == bout::JacobianExportKind::scaled) {
      throw BoutException(
          "solver:jacobian_export_kind=scaled is not supported for CVODE because "
          "CVODE does not currently apply solver-coordinate scaling.");
    }
    if (jacobian_export_kind == bout::JacobianExportKind::system
        and jacobian_export_trigger != bout::CvodeJacobianExportTrigger::linear_setup) {
      throw BoutException("solver:jacobian_export_kind=system for CVODE requires "
                          "solver:jacobian_export_trigger=linear_setup.");
    }
    if (jacobian_export_trigger == bout::CvodeJacobianExportTrigger::output
        and jacobian_export_kind != bout::JacobianExportKind::rhs) {
      throw BoutException("solver:jacobian_export_trigger=output for CVODE currently "
                          "supports only solver:jacobian_export_kind=rhs.");
    }
    if (jacobian_export_trigger == bout::CvodeJacobianExportTrigger::linear_setup) {
      if (func_iter) {
        throw BoutException("solver:jacobian_export_trigger=linear_setup for CVODE "
                            "requires Newton iteration (set solver:func_iter=false).");
      }
      if (nvector_type == NVectorType::ManyVector) {
        throw BoutException("solver:jacobian_export_trigger=linear_setup for CVODE is "
                            "not supported with solver:nvector=manyvector.");
      }
      if (selected_precon != CvodePreconMethod::petsc) {
        throw BoutException("solver:jacobian_export_trigger=linear_setup for CVODE "
                            "currently requires solver:cvode_precon_method=petsc "
                            "(or auto resolving to petsc).");
      }
    }
    if (!petsc_lib) {
      petsc_lib = std::make_unique<PetscLib>();
    }
#endif
  }

  /// Newton method can include Preconditioners and Jacobian function
  if (func_iter) {
    output_info.write("\tUsing Functional iteration\n");
    nonlinear_solver = callWithSUNContext(SUNNonlinSol_FixedPoint, suncontext, uvec, 0);
    if (nonlinear_solver == nullptr) {
      throw BoutException("SUNNonlinSol_FixedPoint failed\n");
    }

    if (CVodeSetNonlinearSolver(cvode_mem, nonlinear_solver) != 0) {
      throw BoutException("CVodeSetNonlinearSolver failed\n");
    }
  } else {
    output_info.write("\tUsing Newton iteration\n");

    auto prectype = SUN_PREC_NONE;
    if (selected_precon != CvodePreconMethod::none) {
      if (rightprec) {
        prectype = SUN_PREC_RIGHT;
      } else {
        prectype = SUN_PREC_LEFT;
      }
    }

    switch ((*options)["linear_solver"]
                .doc("Set linear solver type. Default is gmres.")
                .withDefault(bout::linear_solver::gmres)) {
    case bout::linear_solver::gmres:
      sun_solver = callWithSUNContext(SUNLinSol_SPGMR, suncontext, uvec, prectype, maxl);
      break;
    case bout::linear_solver::fgmres:
      sun_solver = callWithSUNContext(SUNLinSol_SPFGMR, suncontext, uvec, prectype, maxl);
      break;
    case bout::linear_solver::tfqmr:
      sun_solver =
          callWithSUNContext(SUNLinSol_SPTFQMR, suncontext, uvec, prectype, maxl);
      break;
    case bout::linear_solver::bcgs:
      sun_solver = callWithSUNContext(SUNLinSol_SPBCGS, suncontext, uvec, prectype, maxl);
      break;
    };
    if (sun_solver == nullptr) {
      throw BoutException("Creating SUNDIALS linear solver failed\n");
    }
    if (CVodeSetLinearSolver(cvode_mem, sun_solver, nullptr) != CVLS_SUCCESS) {
      throw BoutException("CVodeSetLinearSolver failed\n");
    }

    if (save_linear_rhs > 0) {
      if (SUNLinSolGetID(sun_solver) != SUNLINEARSOLVER_SPGMR) {
        throw BoutException("solver:save_linear_rhs needs linear_solver = gmres");
      }
      if (nvector_type == NVectorType::ManyVector) {
        throw BoutException("solver:save_linear_rhs needs nvector = sundials");
      }
      const std::string datadir = Options::root()["datadir"];
      const std::string filename =
          fmt::format("{}/linear_rhs.{}.bin", datadir, BoutComm::rank());
      auto& rec = linear_rhs_recorder;
      rec.file = std::fopen(filename.c_str(), "wb");
      if (rec.file == nullptr) {
        throw BoutException("solver:save_linear_rhs could not open {}", filename);
      }
      rec.xfile = std::fopen(
          fmt::format("{}/linear_x.{}.bin", datadir, BoutComm::rank()).c_str(), "wb");
      rec.remaining = save_linear_rhs;
      rec.cvode_mem = cvode_mem;
      // Swap SPGMR's solve for one that saves b first
      rec.solve = sun_solver->ops->solve;
      sun_solver->ops->solve = recordingSolve;
      output_info.write("\tSaving the first {} linear right-hand sides to {}\n",
                        save_linear_rhs, filename);
    }

    if (gmres_max_restarts > 0) {
      SUNErrCode err = SUN_SUCCESS;
      if (SUNLinSolGetID(sun_solver) == SUNLINEARSOLVER_SPGMR) {
        err = SUNLinSol_SPGMRSetMaxRestarts(sun_solver, gmres_max_restarts);
      } else if (SUNLinSolGetID(sun_solver) == SUNLINEARSOLVER_SPFGMR) {
        err = SUNLinSol_SPFGMRSetMaxRestarts(sun_solver, gmres_max_restarts);
      } else {
        throw BoutException("solver:cvode_gmres_max_restarts needs gmres or fgmres");
      }
      if (err != SUN_SUCCESS) {
        throw BoutException("Setting GMRES restarts failed");
      }
      output_info.write("\tGMRES restarts: {}\n", gmres_max_restarts);
    }

    if (linear_strict or linear_accept_factor != 1.0 or linear_step_control) {
      const auto id = SUNLinSolGetID(sun_solver);
      if (id != SUNLINEARSOLVER_SPGMR and id != SUNLINEARSOLVER_SPFGMR) {
        throw BoutException("solver:cvode_linear_strict / accept_factor / "
                            "step_control need gmres or fgmres");
      }
      auto& lc = linear_control;
      lc.cvode_mem = cvode_mem;
      lc.strict = linear_strict;
      lc.accept = linear_accept_factor;
      lc.right = (prectype != SUN_PREC_LEFT) or id == SUNLINEARSOLVER_SPFGMR;
      // Wraps the recorder too, if that is on
      lc.solve = sun_solver->ops->solve;
      sun_solver->ops->solve = controlSolve;
      output_info.write("\tGMRES control: strict {}, accept factor {}, step control {} "
                        "(hold {}, relax {}, safety {}, wall margin {}, wall relax {})\n",
                        linear_strict, linear_accept_factor, linear_step_control,
                        lsc_hold, lsc_relax, lsc_safety, lsc_wall_margin,
                        lsc_wall_relax);
    }

#if SUNDIALS_VERSION_MAJOR >= 6
    if (CVodeSetJacEvalFrequency(cvode_mem, jac_eval_frequency) != CVLS_SUCCESS) {
      throw BoutException("CVodeSetJacEvalFrequency failed\n");
    }
#endif

    if (selected_precon == CvodePreconMethod::none) {
      output_info.write("\tNo preconditioning\n");

    } else if (selected_precon == CvodePreconMethod::user) {
      if (!hasPreconditioner()) {
        throw BoutException(
            "solver:cvode_precon_method=user requested, but no user preconditioner "
            "has been supplied.");
      }

      output_info.write("\tUsing user-supplied preconditioner\n");

      if (CVodeSetPreconditioner(cvode_mem, nullptr, cvode_pre) != CVLS_SUCCESS) {
        throw BoutException("CVodeSetPreconditioner failed\n");
      }
    } else if (selected_precon == CvodePreconMethod::petsc) {
#if !BOUT_HAS_PETSC
      throw BoutException(
          "solver:cvode_precon_method=petsc requested, but BOUT++ was not "
          "configured with PETSc.");
#else
      output_info.write("\tUsing PETSc coloring preconditioner\n");

      if (!petsc_lib) {
        petsc_lib = std::make_unique<PetscLib>();
      }

      petsc_global_N = neq;
      petsc_rhs_tmp.resize(local_N);

      if (petsc_ksp == nullptr) {
        PetscCall(KSPCreate(BoutComm::get(), &petsc_ksp));
        PetscCall(KSPSetType(petsc_ksp, KSPPREONLY));
        PetscCall(KSPSetOptionsPrefix(petsc_ksp, "cvode_petscpre_"));
        PetscCall(KSPSetFromOptions(petsc_ksp));

        // A PCSHELL, alone or in a PCCOMPOSITE, runs the user preconditioner,
        // e.g. pc_type = composite, pc_composite_pcs = bjacobi,shell
        PC pc = nullptr;
        PetscCall(KSPGetPC(petsc_ksp, &pc));
        int nshells = 0;
        PetscCall(attachUserShells(pc, nshells));
        if (nshells > 0) {
          if (!hasPreconditioner()) {
            throw BoutException(
                "solver:cvode_precon_method=petsc has a shell preconditioner, but "
                "no user preconditioner has been supplied.");
          }
          output_info.write("\tPETSc preconditioner runs the user preconditioner in "
                            "{:d} shell(s)\n",
                            nshells);

          // In a composite, a row the user preconditioner passes through unchanged
          // adds the raw residual as a correction; listing the fields it
          // preconditions makes the shell return zero on all other rows.
          const auto shell_fields =
              (*options)["cvode_petsc_shell_fields"]
                  .doc("Comma-separated evolved fields on which the user "
                       "preconditioner shell returns its result; it returns zero on "
                       "all others. Empty: all rows, as the user preconditioner "
                       "leaves them.")
                  .withDefault<std::string>("");
          if (!shell_fields.empty()) {
            makeShellMask(shell_fields, local_N);
            output_info.write("\tShell result kept only on fields: {:s}\n", shell_fields);
          }
        }

        // A multiplicative composite computes its leftover x - A B x with the
        // operator A; by default that is the coloured matrix
        petsc_mf_residual =
            (*options)["cvode_petsc_mf_residual"]
                .doc("With cvode_precon_method=petsc, give the top preconditioner "
                     "CVODE's matrix-free operator v - gamma (f(y + sigma v) - "
                     "f(y)) / sigma as its Amat, so a composite's leftover uses "
                     "it rather than the coloured matrix")
                .withDefault(false);
        if (petsc_mf_residual) {
          PetscCall(MatCreateShell(BoutComm::get(), local_N, local_N, petsc_global_N,
                                   petsc_global_N, this, &petsc_mf_matrix));
          PetscCall(MatShellSetOperation(
              petsc_mf_matrix, MATOP_MULT,
              reinterpret_cast<void (*)(void)>(CvodeSolver::petscMfResidualMult)));
          PetscCall(PCSetUseAmat(pc, PETSC_TRUE));
          output_info.write("\tPETSc preconditioner's Amat is CVODE's matrix-free "
                            "operator\n");
        }

        // Preconditioners built from the coloured matrix, such as block
        // Jacobi, can be kept to some fields: they are built from a copy whose
        // other rows and columns hold only a large diagonal, so they return
        // almost zero there. A composite's leftover then needs the unmasked
        // operator, its Amat.
        const auto block_fields =
            (*options)["cvode_petsc_block_fields"]
                .doc("Comma-separated evolved fields to which the preconditioners "
                     "built from the coloured matrix are kept; they return almost "
                     "zero on all others. Empty: all fields.")
                .withDefault<std::string>("");
        if (!block_fields.empty()) {
          const auto mask =
              makeFieldMask(block_fields, local_N, "cvode_petsc_block_fields");
          petsc_block_rows_out.clear();
          for (int i = 0; i < local_N; ++i) {
            if (mask[i] == 0.0) {
              petsc_block_rows_out.push_back(i);
            }
          }
          petsc_block_mask = true;
          PetscCall(PCSetUseAmat(pc, PETSC_TRUE));
          output_info.write("\tPreconditioners from the coloured matrix kept to "
                            "fields: {:s}\n",
                            block_fields);
        }
      }

      if (petsc_check or petsc_dense_probe) {
        makeCheckFieldMap(local_N);
      }
      if (petsc_check) {
        output_info.write("\tPETSc preconditioner setups traced on stderr\n");
      }

      if (petsc_x == nullptr) {
        PetscCall(VecCreateMPI(BoutComm::get(), local_N, petsc_global_N, &petsc_x));
        PetscCall(VecDuplicate(petsc_x, &petsc_f));
        PetscCall(VecCreateMPI(BoutComm::get(), local_N, petsc_global_N, &petsc_r));
        PetscCall(VecCreateMPI(BoutComm::get(), local_N, petsc_global_N, &petsc_z));
      }

      Field3D index = globalIndex(0);
      PetscCall(MatDestroy(&petsc_jac_computed));
      PetscCall(petsc_preconditioner.createJacobianPattern(
          index, *options, local_N, n2Dvars(), n3Dvars(), BoutComm::get()));
      PetscCall(
          petsc_preconditioner.updateColoring(CvodeSolver::petscFormFunction, this));
      PetscCall(MatFDColoringSetF(petsc_preconditioner.coloring(), petsc_f));

      if (CVodeSetPreconditioner(cvode_mem, petscPSetup, petscPSolve) != CVLS_SUCCESS) {
        throw BoutException("CVodeSetPreconditioner (PETSc coloring) failed\n");
      }
#endif // BOUT_HAS_PETSC

    } else if (selected_precon == CvodePreconMethod::bbd) {
      output_info.write("\tUsing BBD preconditioner\n");

      /// Get options
      // Compute band_width_default from actually added fields, to allow for multiple
      // Mesh objects
      //
      // Previous implementation was equivalent to:
      //   int MXSUB = mesh->xend - mesh->xstart + 1;
      //   int band_width_default = n3Dvars()*(MXSUB+2);
      const int band_width_default = std::accumulate(
          begin(f3d), end(f3d), 0, [](int a, const VarStr<Field3D>& fvar) {
            const Mesh* localmesh = fvar.var->getMesh();
            return a + localmesh->xend - localmesh->xstart + 3;
          });

      const auto mudq = (*options)["mudq"].withDefault(band_width_default);
      const auto mldq = (*options)["mldq"].withDefault(band_width_default);
      const auto mukeep = (*options)["mukeep"].withDefault(n3Dvars() + n2Dvars());
      const auto mlkeep = (*options)["mlkeep"].withDefault(n3Dvars() + n2Dvars());

      if (CVBBDPrecInit(cvode_mem, local_N, mudq, mldq, mukeep, mlkeep, 0.0,
                        cvode_bbd_rhs, nullptr)
          != CVLS_SUCCESS) {
        throw BoutException("CVBBDPrecInit failed\n");
      }
    }

    /// Set Jacobian-vector multiplication function
    if (use_jacobian and hasJacobian()) {
      output_info.write("\tUsing user-supplied Jacobian function\n");

      if (CVodeSetJacTimes(cvode_mem, nullptr, cvode_jac) != CVLS_SUCCESS) {
        throw BoutException("CVodeSetJacTimes failed\n");
      }
    } else if (jtimes_sigma_factor != 1.0 or jtimes_maxnorm or jtimes_check > 0) {
      output_info.write("\tUsing scaled difference quotient for Jacobian (factor {:e}, "
                        "maxnorm {})\n",
                        jtimes_sigma_factor, jtimes_maxnorm);
      jtimes_ewt = N_VClone(uvec);
      if (CVodeSetJacTimes(cvode_mem, nullptr, cvode_jtimes_scaled) != CVLS_SUCCESS) {
        throw BoutException("CVodeSetJacTimes failed\n");
      }
    } else {
      output_info.write("\tUsing difference quotient approximation for Jacobian\n");
    }
  }

#if SUNDIALS_VERSION_MAJOR >= 6
  // Set the RHS function to be used in the nonlinear solver
  CVodeSetNlsRhsFn(cvode_mem, cvode_nonlinear_rhs);
#endif

  // Set internal tolerance factors
  if (CVodeSetNonlinConvCoef(cvode_mem, cvode_nonlinear_convergence_coef) != CV_SUCCESS) {
    throw BoutException("CVodeSetNonlinConvCoef failed\n");
  }

  if (CVodeSetEpsLin(cvode_mem, cvode_linear_convergence_coef) != CV_SUCCESS) {
    throw BoutException("CVodeSetEpsLin failed\n");
  }

  cvode_initialised = true;

  return 0;
}

template <class FieldType>
std::vector<BoutReal>
CvodeSolver::create_constraints(const std::vector<VarStr<FieldType>>& fields) {

  std::vector<BoutReal> constraints;
  constraints.reserve(fields.size());
  std::transform(begin(fields), end(fields), std::back_inserter(constraints),
                 [](const VarStr<FieldType>& f) {
                   auto& f_options = Options::root()[f.name];
                   const auto value =
                       f_options["positivity_constraint"]
                           .doc(fmt::format("Constraint to apply to {} if "
                                            "solver:apply_positivity_constraint=true. "
                                            "Possible values are: none (default), "
                                            "positive, non_negative, negative, or "
                                            "non_positive.",
                                            f.name))
                           .withDefault(bout::positivity_constraint::none);
                   switch (value) {
                   case bout::positivity_constraint::none:
                     return 0.0;
                   case bout::positivity_constraint::positive:
                     return 2.0;
                   case bout::positivity_constraint::non_negative:
                     return 1.0;
                   case bout::positivity_constraint::negative:
                     return -2.0;
                   case bout::positivity_constraint::non_positive:
                     return -1.0;
                   default:
                     throw BoutException("Incorrect value for "
                                         "positivity_constraint");
                   }
                 });
  return constraints;
}

/**************************************************************************
 * Run - Advance time
 **************************************************************************/

int CvodeSolver::run() {

  if (!cvode_initialised) {
    throw BoutException("CvodeSolver not initialised\n");
  }

  for (int i = 1; i <= getNumberOutputSteps(); i++) {

    /// Run the solver for one output timestep
    simtime = run(simtime + getOutputTimestep());

    /// Check if the run succeeded
    if (simtime < 0.0) {
      // Step failed
      throw BoutException("SUNDIALS CVODE timestep failed\n");
    }

    // Get additional diagnostics
    long int temp_long_int;
    CVodeGetNumSteps(cvode_mem, &temp_long_int);
    nsteps = int(temp_long_int);
    CVodeGetNumRhsEvals(cvode_mem, &temp_long_int);
    nfevals = int(temp_long_int);
    CVodeGetNumNonlinSolvIters(cvode_mem, &temp_long_int);
    nniters = int(temp_long_int);
    CVodeGetNumPrecSolves(cvode_mem, &temp_long_int);
    npevals = int(temp_long_int);
    CVodeGetNumLinIters(cvode_mem, &temp_long_int);
    nliters = int(temp_long_int);

    // Last step size
    CVodeGetLastStep(cvode_mem, &last_step);

    // Order used in last step
    CVodeGetLastOrder(cvode_mem, &last_order);

    // Local error test failures
    CVodeGetNumErrTestFails(cvode_mem, &temp_long_int);
    num_fails = int(temp_long_int);

    // Number of nonlinear convergence failures
    CVodeGetNumNonlinSolvConvFails(cvode_mem, &temp_long_int);
    nonlin_fails = int(temp_long_int);

    // Stability limit order reductions
    CVodeGetNumStabLimOrderReds(cvode_mem, &temp_long_int);
    stab_lims = int(temp_long_int);

    if (diagnose) {
      // Print additional diagnostics
      output.write("\nCVODE: nsteps {:d}, nfevals {:d}, nniters {:d}, npevals {:d}, "
                   "nliters {:d}\n",
                   nsteps, nfevals, nniters, npevals, nliters);

      output.write("    -> Newton iterations per step: {:e}\n",
                   static_cast<BoutReal>(nniters) / static_cast<BoutReal>(nsteps));
      output.write("    -> Linear iterations per Newton iteration: {:e}\n",
                   static_cast<BoutReal>(nliters) / static_cast<BoutReal>(nniters));
      output.write("    -> Preconditioner evaluations per Newton: {:e}\n",
                   static_cast<BoutReal>(npevals) / static_cast<BoutReal>(nniters));

      output.write("    -> Last step size: {:e}, order: {:d}\n", last_step, last_order);

      output.write("    -> Local error fails: {:d}, nonlinear convergence fails: {:d}\n",
                   num_fails, nonlin_fails);

      output.write("    -> Stability limit order reductions: {:d}\n", stab_lims);

#if SUNDIALS_VERSION_AT_LEAST(6, 2, 0)
      if (petsc_check) {
        // Nonlinear convergence failures count every failed Newton solve,
        // retries after a fresh setup included; this counts the failed steps
        CVodeGetNumStepSolveFails(cvode_mem, &temp_long_int);
        output.write("    -> Failed steps (nonlinear solve): {:d}\n", temp_long_int);
      }
#endif
    }

    if (debug_checks > 0) {
      writeDebugRow(simtime);
    }

    /// Call the monitor function

    if (call_monitors(simtime, i, getNumberOutputSteps()) != 0) {
      // User signalled to quit
      break;
    }
  }

  return 0;
}

int CvodeSolver::jtimesScaled(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y,
                              N_Vector fy, N_Vector tmp) {
  CVodeGetErrWeights(cvode_mem, jtimes_ewt);
  BoutReal norm;
  if (jtimes_maxnorm) {
    N_VProd(v, jtimes_ewt, tmp);
    norm = N_VMaxNorm(tmp);
  } else {
    norm = N_VWrmsNorm(v, jtimes_ewt);
  }
  if (norm <= 0.0) {
    N_VConst(0.0, Jv);
    return 0;
  }
  BoutReal sig = jtimes_sigma_factor / norm;
  int retval = 1;
  for (int attempt = 0; attempt < 3 and retval > 0; attempt++) {
    N_VLinearSum(sig, v, 1.0, y, tmp);
    retval = cvode_linear_rhs(t, tmp, Jv, this);
    if (retval > 0) {
      sig *= 0.25;
    }
  }
  if (retval != 0) {
    return retval;
  }
  N_VLinearSum(1.0 / sig, Jv, -1.0 / sig, fy, Jv);
  if (jtimes_check > 0 and (++jtimes_count % jtimes_check) == 0) {
    jtimesCheck(v, Jv, t, y, fy, sig);
  }
  return 0;
}

int CvodeSolver::numFields() const { return n2Dvars() + n3Dvars(); }

std::string CvodeSolver::fieldName(int i) const {
  if (i < n2Dvars()) {
    return f2d[i].name;
  }
  return f3d[i - n2Dvars()].name;
}

void CvodeSolver::debugStateChange(N_Vector u, int kind) {
  // Called on every rank together; counts entries the write-back would change
  const auto backend = nvector_backend();
  if (dbg_tmp == nullptr) {
    dbg_tmp = N_VClone(u);
    dbg_field_entries.assign(numFields(), 0);
  }
  backend.copy_state_to_vector(dbg_tmp);
  const sunrealtype* a = N_VGetArrayPointer(u);
  const sunrealtype* b = N_VGetArrayPointer(dbg_tmp);
  const sunindextype n = N_VGetLocalLength(u);
  const int nf = numFields();
  long changed = 0;
  for (sunindextype i = 0; i < n; i++) {
    if (a[i] != b[i]) {
      changed++;
      dbg_field_entries[i % nf]++;
      const BoutReal dab = std::abs(b[i] - a[i]);
      dbg_absmax[kind] = std::max(dbg_absmax[kind], dab);
      dbg_relmax[kind] =
          std::max(dbg_relmax[kind], dab / std::max(std::abs(a[i]), 1e-300));
    }
  }
  dbg_calls[kind]++;
  dbg_entries[kind] += changed;
  if (changed > 0) {
    dbg_changed[kind]++;
  }
}

void CvodeSolver::writeDebugRow(BoutReal t) {
  long loc[9] = {dbg_calls[0], dbg_calls[1], dbg_calls[2], dbg_changed[0], dbg_changed[1],
                 dbg_changed[2], dbg_entries[0], dbg_entries[1], dbg_entries[2]};
  long glob[9];
  MPI_Allreduce(loc, glob, 9, MPI_LONG, MPI_SUM, BoutComm::get());
  BoutReal rl[6] = {dbg_relmax[0], dbg_relmax[1], dbg_relmax[2],
                    dbg_absmax[0], dbg_absmax[1], dbg_absmax[2]};
  BoutReal rg[6];
  MPI_Allreduce(rl, rg, 6, MPI_DOUBLE, MPI_MAX, BoutComm::get());
  std::vector<long> fglob(dbg_field_entries.size(), 0);
  if (!dbg_field_entries.empty()) {
    MPI_Allreduce(dbg_field_entries.data(), fglob.data(),
                  static_cast<int>(fglob.size()), MPI_LONG, MPI_SUM, BoutComm::get());
  }
  if (BoutComm::rank() != 0) {
    return;
  }
  if (!debug_file) {
    const std::string dir = Options::root()["datadir"].withDefault("data");
    debug_file = std::make_unique<std::ofstream>(dir + "/debug_checks.csv");
    *debug_file << "t,calls_nl,calls_lin,calls_pre,changed_nl,changed_lin,changed_pre,"
                   "entries_nl,entries_lin,entries_pre,ptests,lin_max,rep_max,stale_max,"
                   "stale_mean,relmax_nl,relmax_lin,relmax_pre,absmax_nl,absmax_lin,"
                   "absmax_pre,field_entries\n";
  }
  std::string fields;
  for (std::size_t i = 0; i < fglob.size(); i++) {
    fields += fmt::format("{}{}={}", i ? ";" : "", fieldName(static_cast<int>(i)), fglob[i]);
  }
  // ptests, lin_max, rep_max are rank 0's (each rank tests the same calls)
  *debug_file << fmt::format("{:.12e},{},{},{},{},{},{},{},{},{},{},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{}\n",
                             t, glob[0] / BoutComm::size(), glob[1] / BoutComm::size(),
                             glob[2] / BoutComm::size(), glob[3], glob[4], glob[5],
                             glob[6], glob[7], glob[8], dbg_ptests, dbg_lin_max,
                             dbg_rep_max, dbg_stale_max,
                             dbg_ptests ? dbg_stale_sum / dbg_ptests : 0.0, rg[0], rg[1],
                             rg[2], rg[3], rg[4], rg[5], fields);
  debug_file->flush();
}

void CvodeSolver::jtimesCheck(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y,
                              N_Vector fy, BoutReal sig) {
  if (jc_a == nullptr) {
    jc_a = N_VClone(y);
    jc_b = N_VClone(y);
    jc_ref = N_VClone(y);
    jc_work = N_VClone(y);
  }
  in_check = true;
  // Reference: central difference at sig/10
  const BoutReal sr = sig / 10;
  N_VLinearSum(sr, v, 1.0, y, jc_work);
  cvode_linear_rhs(t, jc_work, jc_a, this);
  N_VLinearSum(-sr, v, 1.0, y, jc_work);
  cvode_linear_rhs(t, jc_work, jc_b, this);
  N_VLinearSum(0.5 / sr, jc_a, -0.5 / sr, jc_b, jc_ref);
  const BoutReal refn = N_VWrmsNorm(jc_ref, jtimes_ewt);

  auto one_sided_err = [&](BoutReal s) {
    N_VLinearSum(s, v, 1.0, y, jc_work);
    cvode_linear_rhs(t, jc_work, jc_a, this);
    N_VLinearSum(1.0 / s, jc_a, -1.0 / s, fy, jc_a);
    N_VLinearSum(1.0, jc_a, -1.0, jc_ref, jc_a);
    return refn > 0 ? N_VWrmsNorm(jc_a, jtimes_ewt) / refn : 0.0;
  };
  const BoutReal e10 = one_sided_err(10 * sig);
  const BoutReal e01 = one_sided_err(sig / 10);
  const BoutReal e001 = one_sided_err(sig / 100);
  // The product CVODE got, at sig
  N_VLinearSum(1.0, Jv, -1.0, jc_ref, jc_a);
  const BoutReal e1 = refn > 0 ? N_VWrmsNorm(jc_a, jtimes_ewt) / refn : 0.0;
  in_check = false;

  // Per field share of the error at sig, the weighted move, zero crossings
  const sunrealtype* d = N_VGetArrayPointer(jc_a);
  const sunrealtype* w = N_VGetArrayPointer(jtimes_ewt);
  const sunrealtype* vv = N_VGetArrayPointer(v);
  const sunrealtype* yy = N_VGetArrayPointer(y);
  const sunindextype n = N_VGetLocalLength(y);
  const int nf = numFields();
  std::vector<double> fsq(nf, 0.0);
  double loc[2] = {0.0, 0.0}; // max weighted move, zero crossings
  for (sunindextype i = 0; i < n; i++) {
    fsq[i % nf] += SQ(d[i] * w[i]);
    loc[0] = std::max(loc[0], std::abs(sig * vv[i] * w[i]));
    if (yy[i] >= 0 and yy[i] + sig * vv[i] < 0) {
      loc[1] += 1;
    }
  }
  std::vector<double> fsqg(nf, 0.0);
  MPI_Allreduce(fsq.data(), fsqg.data(), nf, MPI_DOUBLE, MPI_SUM, BoutComm::get());
  double glob[2];
  MPI_Allreduce(&loc[0], &glob[0], 1, MPI_DOUBLE, MPI_MAX, BoutComm::get());
  MPI_Allreduce(&loc[1], &glob[1], 1, MPI_DOUBLE, MPI_SUM, BoutComm::get());

  if (BoutComm::rank() != 0) {
    return;
  }
  double tot = 0;
  int worst = 0;
  for (int i = 0; i < nf; i++) {
    tot += fsqg[i];
    if (fsqg[i] > fsqg[worst]) {
      worst = i;
    }
  }
  long nst = 0, nni = 0;
  BoutReal gamma = 0;
  CVodeGetNumSteps(cvode_mem, &nst);
  CVodeGetNumNonlinSolvIters(cvode_mem, &nni);
  CVodeGetCurrentGamma(cvode_mem, &gamma);
  if (!jcheck_file) {
    const std::string dir = Options::root()["datadir"].withDefault("data");
    jcheck_file = std::make_unique<std::ofstream>(dir + "/jtimes_check.csv");
    *jcheck_file << "t,nst,nni,gamma,sig,max_wmove,err_10s,err_s,err_s/10,err_s/100,"
                    "worst_field,worst_share,zero_crossings\n";
  }
  *jcheck_file << fmt::format("{:.12e},{},{},{:.6e},{:.6e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{},{:.3f},{}\n",
                              t, nst, nni, gamma, sig, glob[0], e10, e1, e01, e001,
                              fieldName(worst), tot > 0 ? fsqg[worst] / tot : 0.0,
                              static_cast<long>(glob[1]));
  jcheck_file->flush();
}

void CvodeSolver::writeStepTrace(BoutReal t) {
  // Collective: the weighted norm reduces over all ranks
  N_Vector ele = N_VClone(uvec);
  N_Vector ewt = N_VClone(uvec);
  CVodeGetEstLocalErrors(cvode_mem, ele);
  CVodeGetErrWeights(cvode_mem, ewt);
  const BoutReal ele_norm = N_VWrmsNorm(ele, ewt);
  // Which field carries the weighted local error: per-field sums of
  // (ele*ewt)^2 and the largest |ele*ewt|, reduced over ranks
  const int nf = numFields();
  std::vector<double> fsum(nf + 1, 0.0), gsum(nf + 1, 0.0);
  {
    const sunrealtype* e = N_VGetArrayPointer(ele);
    const sunrealtype* w = N_VGetArrayPointer(ewt);
    if (entry_map.empty()) {
      buildEntryMap();
    }
    if (e != nullptr and w != nullptr and nf > 0) {
      const sunindextype n = N_VGetLocalLength(ele);
      for (sunindextype i = 0; i < n; i++) {
        const double v = e[i] * w[i];
        fsum[entry_map[i].field] += v * v;
      }
    }
    bout::globals::mpi->MPI_Allreduce(fsum.data(), gsum.data(), nf, MPI_DOUBLE, MPI_SUM,
                                      BoutComm::get());
  }
  int top = 0;
  double total = 0;
  for (int i = 0; i < nf; i++) {
    total += gsum[i];
    if (gsum[i] > gsum[top]) {
      top = i;
    }
  }
  const std::string top_name = nf > 0 ? fieldName(top) : "";
  const double top_frac = total > 0 ? gsum[top] / total : 0.0;
  writeWorstCell(t, ele, ewt);
  N_VDestroy(ele);
  N_VDestroy(ewt);

  long int nst = 0, nfe = 0, netf = 0, ncfn = 0, nni = 0, nli = 0, npe = 0, nlcf = 0;
  int qlast = 0, qcur = 0;
  BoutReal hlast = 0, hcur = 0;
  CVodeGetNumSteps(cvode_mem, &nst);
  CVodeGetNumRhsEvals(cvode_mem, &nfe);
  CVodeGetNumErrTestFails(cvode_mem, &netf);
  CVodeGetNumNonlinSolvConvFails(cvode_mem, &ncfn);
  CVodeGetNumNonlinSolvIters(cvode_mem, &nni);
  CVodeGetNumLinIters(cvode_mem, &nli);
  CVodeGetNumPrecSolves(cvode_mem, &npe);
  CVodeGetNumLinConvFails(cvode_mem, &nlcf);
  CVodeGetLastOrder(cvode_mem, &qlast);
  CVodeGetCurrentOrder(cvode_mem, &qcur);
  CVodeGetLastStep(cvode_mem, &hlast);
  CVodeGetCurrentStep(cvode_mem, &hcur);

  if (BoutComm::rank() != 0) {
    return;
  }
  const bool lsc_cols = linear_control.solve != nullptr;
  if (!step_trace_file) {
    const std::string dir = Options::root()["datadir"].withDefault("data");
    step_trace_file = std::make_unique<std::ofstream>(dir + "/step_trace.csv");
    *step_trace_file << "t,h_used,h_next,q_used,q_next,nst,netf,ncfn,nni,nli,npe,nlcf,nfe,"
                        "ele_wrms,ele_top_field,ele_top_frac";
    if (lsc_cols) {
      *step_trace_file << ",h_lim,p,lin_solves,lin_maxit,lin_fails,lsc_action,"
                          "lin_rejected,lin_near_accepted,lin_worst_ratio,h_wall";
    }
    *step_trace_file << "\n";
  }
  *step_trace_file << fmt::format("{:.12e},{:.6e},{:.6e},{},{},{},{},{},{},{},{},{},{},{:.6e}",
                                  t, hlast, hcur, qlast, qcur, nst, netf, ncfn, nni,
                                  nli, npe, nlcf, nfe, ele_norm);
  *step_trace_file << fmt::format(",{},{:.3f}", top_name, top_frac);
  if (lsc_cols) {
    *step_trace_file << fmt::format(",{:.6e},{:.3f},{},{},{},{},{},{},{:.4e},{:.6e}", lsc_hlim,
                                    lsc_p, lsc_step_solves, lsc_step_maxit,
                                    lsc_step_fails, lsc_action, linear_control.rejected,
                                    linear_control.near_accepted, lsc_step_worst,
                                    lsc_wall);
  }
  *step_trace_file << "\n";
  step_trace_file->flush();
}

void CvodeSolver::buildEntryMap() {
  // Same order as Solver::loop_vars / loop_vars_op
  entry_map.clear();
  const Mesh* m = bout::globals::mesh;
  const int nz = m->LocalNz;
  const int n2 = n2Dvars();
  auto add = [&](const Ind2D& i2d, bool bndry) {
    const int gx = m->getGlobalXIndex(i2d.x());
    const int gy = m->getGlobalYIndex(i2d.y());
    for (int i = 0; i < n2; i++) {
      if (bndry and !f2d[i].evolve_bndry) {
        continue;
      }
      entry_map.push_back({i, gx, gy, 0});
    }
    for (int jz = 0; jz < nz; jz++) {
      for (int i = 0; i < n3Dvars(); i++) {
        if (bndry and !f3d[i].evolve_bndry) {
          continue;
        }
        entry_map.push_back({n2 + i, gx, gy, jz});
      }
    }
  };
  for (const auto& i2d : m->getRegion2D("RGN_BNDRY")) {
    add(i2d, true);
  }
  for (const auto& i2d : m->getRegion2D("RGN_NOBNDRY")) {
    add(i2d, false);
  }
  if (static_cast<sunindextype>(entry_map.size()) != N_VGetLocalLength(uvec)) {
    throw BoutException("cvode entry map: {} entries for a local length {}",
                        entry_map.size(), N_VGetLocalLength(uvec));
  }
}

void CvodeSolver::writeWorstCell(BoutReal t, N_Vector ele, N_Vector ewt) {
  // Collective. The largest |ele*ewt| over all ranks, with every field's state
  // and y' at that cell.
  if (entry_map.empty()) {
    buildEntryMap();
  }
  const sunrealtype* e = N_VGetArrayPointer(ele);
  const sunrealtype* w = N_VGetArrayPointer(ewt);
  const sunrealtype* y = N_VGetArrayPointer(uvec);
  if (e == nullptr or w == nullptr or y == nullptr) {
    return;
  }
  const sunindextype n = N_VGetLocalLength(ele);
  struct {
    double v;
    int rank;
  } loc{-1.0, BoutComm::rank()}, glob{};
  sunindextype imax = 0;
  for (sunindextype i = 0; i < n; i++) {
    const double v = std::abs(e[i] * w[i]);
    if (v > loc.v) {
      loc.v = v;
      imax = i;
    }
  }
  MPI_Allreduce(&loc, &glob, 1, MPI_DOUBLE_INT, MPI_MAXLOC, BoutComm::get());
  const int nf = numFields();
  // owner packs: field, gx, gy, z, then y and y' of every field at that cell
  std::vector<double> buf(4 + 2 * nf, 0.0);
  if (BoutComm::rank() == glob.rank) {
    N_Vector dky = N_VClone(uvec);
    CVodeGetDky(cvode_mem, t, 1, dky);
    const sunrealtype* d = N_VGetArrayPointer(dky);
    const auto& el = entry_map[imax];
    buf[0] = el.field;
    buf[1] = el.gx;
    buf[2] = el.gy;
    buf[3] = el.z;
    // entries of the same cell are contiguous around imax
    for (sunindextype j = std::max<sunindextype>(0, imax - 2 * nf);
         j < std::min<sunindextype>(n, imax + 2 * nf); j++) {
      const auto& o = entry_map[j];
      if (o.gx == el.gx and o.gy == el.gy and o.z == el.z) {
        buf[4 + o.field] = y[j];
        buf[4 + nf + o.field] = d[j];
      }
    }
    N_VDestroy(dky);
  } else {
    // CVodeGetDky is local; nothing collective to match
  }
  MPI_Bcast(buf.data(), static_cast<int>(buf.size()), MPI_DOUBLE, glob.rank,
            BoutComm::get());
  if (BoutComm::rank() != 0) {
    return;
  }
  if (!worst_file) {
    const std::string dir = Options::root()["datadir"].withDefault("data");
    worst_file = std::make_unique<std::ofstream>(dir + "/worst_cell.csv");
    *worst_file << "t,ele_w,rank,field,gx,gy,z";
    for (int i = 0; i < nf; i++) {
      *worst_file << ",y_" << fieldName(i);
    }
    for (int i = 0; i < nf; i++) {
      *worst_file << ",dydt_" << fieldName(i);
    }
    *worst_file << "\n";
  }
  *worst_file << fmt::format("{:.12e},{:.6e},{},{},{},{},{}", t, glob.v, glob.rank,
                             fieldName(static_cast<int>(buf[0])), static_cast<int>(buf[1]),
                             static_cast<int>(buf[2]), static_cast<int>(buf[3]));
  for (int i = 0; i < 2 * nf; i++) {
    *worst_file << fmt::format(",{:.8e}", buf[4 + i]);
  }
  *worst_file << "\n";
  worst_file->flush();
}

void CvodeSolver::writeSnapshot(BoutReal t) {
  // Per rank: once a map file (field, gx, gy, z as int32 per entry), then per
  // step a header (t, h, q, n) and ele, ewt, y, y'
  if (entry_map.empty()) {
    buildEntryMap();
  }
  const std::string dir = Options::root()["datadir"].withDefault("data");
  const sunindextype n = N_VGetLocalLength(uvec);
  if (snapshot_written == 0) {
    std::FILE* mf = std::fopen(
        fmt::format("{}/snapshot_map.{}.bin", dir, BoutComm::rank()).c_str(), "wb");
    for (const auto& el : entry_map) {
      const int32_t v[4] = {el.field, el.gx, el.gy, el.z};
      std::fwrite(v, sizeof(int32_t), 4, mf);
    }
    std::fclose(mf);
  }
  std::FILE* f = std::fopen(
      fmt::format("{}/snapshot.{}.bin", dir, BoutComm::rank()).c_str(),
      snapshot_written == 0 ? "wb" : "ab");
  N_Vector ele = N_VClone(uvec);
  N_Vector ewt = N_VClone(uvec);
  N_Vector dky = N_VClone(uvec);
  CVodeGetEstLocalErrors(cvode_mem, ele);
  CVodeGetErrWeights(cvode_mem, ewt);
  CVodeGetDky(cvode_mem, t, 1, dky);
  BoutReal h = 0;
  int q = 0;
  CVodeGetLastStep(cvode_mem, &h);
  CVodeGetLastOrder(cvode_mem, &q);
  const sunrealtype header[4] = {t, h, static_cast<sunrealtype>(q),
                                 static_cast<sunrealtype>(n)};
  std::fwrite(header, sizeof(sunrealtype), 4, f);
  writeArray(f, ele, n);
  writeArray(f, ewt, n);
  writeArray(f, uvec, n);
  writeArray(f, dky, n);
  std::fclose(f);
  N_VDestroy(ele);
  N_VDestroy(ewt);
  N_VDestroy(dky);
  ++snapshot_written;
}

void CvodeSolver::linearStepControl() {
  // Called after each internal step. Identical on every rank: every input is
  // a collective norm, a count, or CVODE's own step data.
  auto& lc = linear_control;
  lsc_step_solves = static_cast<int>(lc.since_step.size());
  lsc_step_maxit = 0;
  lsc_step_fails = 0;
  lsc_step_worst = 0.0;
  for (const auto& s : lc.since_step) {
    if (s.flag != SUN_SUCCESS and s.tol > 0) {
      lsc_step_worst = std::max(lsc_step_worst, s.rend / s.tol);
    }
    if (s.failed) {
      ++lsc_step_fails;
    } else {
      iter_fit.add(s.gamma, s.iters);
    }
    lsc_step_maxit = std::max(lsc_step_maxit, s.iters);
  }
  lsc_action = 0;
  if (linear_step_control) {
    lsc_p = iter_fit.slope();
    BoutReal hlast = 0;
    CVodeGetLastStep(cvode_mem, &hlast);
    hlast = std::abs(hlast);
    const BoutReal budget = static_cast<BoutReal>(maxl) * (gmres_max_restarts + 1);
    const BoutReal inf = std::numeric_limits<BoutReal>::infinity();
    BoutReal hlim = (lsc_hlim > 0) ? lsc_hlim : inf;

    if (lsc_step_fails > 0) {
      // Cut from each failed solve's residual reduction
      for (const auto& s : lc.since_step) {
        if (!s.failed) {
          continue;
        }
        BoutReal factor = 0.2;
        if (s.r0 > 0 and s.rend > 0 and s.rend < s.r0 and s.tol < s.r0 and s.iters > 0) {
          // Iterations needed if the log residual kept falling at this rate
          const BoutReal kneed =
              s.iters * std::log(s.tol / s.r0) / std::log(s.rend / s.r0);
          factor = std::pow(lsc_safety * budget / kneed, 1.0 / lsc_p);
        } else if (s.r0 < 0) {
          factor = 0.5; // left preconditioning: no residual history
        }
        factor = std::clamp(factor, 0.2, 0.8);
        hlim = std::min(hlim, factor * std::abs(s.h));
        if (lsc_wall_margin > 0) {
          lsc_wall = (lsc_wall > 0) ? std::min(lsc_wall, std::abs(s.h)) : std::abs(s.h);
        }
      }
      lsc_action = 1;
    } else {
      if (lsc_wall > 0) {
        lsc_wall *= lsc_wall_relax;
      }
      if (lsc_step_maxit > lsc_hold * budget) {
        hlim = std::min(hlim, hlast);
        lsc_action = 2;
      } else if (hlim < inf) {
        hlim *= lsc_relax;
        lsc_action = 3;
        if (lsc_wall > 0) {
          hlim = std::min(hlim, lsc_wall_margin * lsc_wall);
        }
        if (hlim > 10.0 * hlast) {
          hlim = inf;
          lsc_wall = 0.0;
          lsc_action = 4;
        }
      }
    }

    if (lsc_action != 0) {
      lsc_hlim = (hlim < inf) ? hlim : 0.0;
      BoutReal hmax = lsc_hlim;
      if (max_timestep > 0) {
        hmax = (hmax > 0) ? std::min(hmax, max_timestep) : max_timestep;
      }
      if (CVodeSetMaxStep(cvode_mem, hmax) != CV_SUCCESS) {
        throw BoutException("CVodeSetMaxStep failed in step control");
      }
    }
    // CVODE applies hmax only when it changes the step; inside its fixed-step
    // band (step ratio 0 to 1.5) it keeps h even above the limit. While the
    // next step is above the limit, shrink the band so the limit is applied.
    if (lsc_enforce) {
      BoutReal hcur = 0;
      CVodeGetCurrentStep(cvode_mem, &hcur);
      const bool bind = lsc_hlim > 0 and std::abs(hcur) > lsc_hlim * (1.0 + 1e-10);
      if (bind != lsc_band_narrow) {
        CVodeSetEtaFixedStepBounds(cvode_mem, bind ? 0.999999 : 0.0, bind ? 1.000001 : 1.5);
        lsc_band_narrow = bind;
      }
    }
  }
  lc.since_step.clear();
}

BoutReal CvodeSolver::run(BoutReal tout) {
  TRACE("Running solver: solver::run({})", tout);
  const auto backend = nvector_backend();

  bout::globals::mpi->MPI_Barrier(BoutComm::get());

  pre_Wtime = 0.0;
  pre_ncalls = 0;

  int flag;
  if (!monitor_timestep) {
    // Run in normal mode
    flag = CVode(cvode_mem, tout, uvec, &simtime, CV_NORMAL);
    linear_control.since_step.clear();
  } else {
    // Run in single step mode, to call timestep monitors
    BoutReal internal_time;
    CVodeGetCurrentTime(cvode_mem, &internal_time);
    while (internal_time < tout) {
      // Run another step
      const BoutReal last_time = internal_time;
      flag = CVode(cvode_mem, tout, uvec, &internal_time, CV_ONE_STEP);

      if (flag < 0) {
        throw BoutException("ERROR CVODE solve failed at t = {:e}, flag = {:d}\n",
                            internal_time, flag);
      }

      if (linear_control.solve != nullptr) {
        linearStepControl();
      }

      if (step_trace) {
        writeStepTrace(internal_time);
      }

      if (snapshot_after_t >= 0 and internal_time > snapshot_after_t
          and snapshot_written < snapshot_steps) {
        writeSnapshot(internal_time);
      }

      // Call timestep monitor
      call_timestep_monitors(internal_time, internal_time - last_time);
    }
    // Get output at the desired time
    flag = CVodeGetDky(cvode_mem, tout, 0, uvec);
    simtime = tout;
  }
  if (linear_control.solve != nullptr) {
    output_info.write("\tGMRES control: step limit {:e}, p {:.2f}, rejected {}, "
                      "near-accepted {}\n",
                      lsc_hlim, lsc_p, linear_control.rejected,
                      linear_control.near_accepted);
  }

  // Copy variables
  backend.copy_state_from_vector(uvec);

  if (flag < 0) {
    throw BoutException("ERROR CVODE solve failed at t = {:e}, flag = {:d}\n", simtime,
                        flag);
  }

#if BOUT_HAS_PETSC
  maybeExportOutputJacobian(simtime);
#endif

  // Call rhs function to get extra variables at this time
  run_rhs(simtime);

  return simtime;
}

/**************************************************************************
 * RHS function du = F(t, u)
 **************************************************************************/

void CvodeSolver::rhs(BoutReal t, N_Vector u, N_Vector du, bool linear) {
  TRACE("Running RHS: CvodeSolver::res({})", t);
  const auto backend = nvector_backend();

  // Load state from udata
  backend.copy_state_from_vector(u);

  // Get the current timestep
  // Note: CVodeGetCurrentStep updated too late in older versions
  CVodeGetLastStep(cvode_mem, &hcur);

  // Call RHS function
  run_rhs(t, linear);

  if (debug_checks > 0 and not in_check) {
    debugStateChange(u, linear ? 1 : 0);
  }

  // Save derivatives to dudata
  backend.copy_state_to_vector(u);
  backend.copy_deriv_to_vector(du);
}

void CvodeSolver::rhs(BoutReal t, BoutReal* u, BoutReal* du, bool linear) {
  TRACE("Running RHS: CvodeSolver::res({})", t);

  // Load state
  load_vars(u);

  // Get the current timestep
  // Note: CVodeGetCurrentStep updated too late in older versions
  CVodeGetLastStep(cvode_mem, &hcur);

  // Call RHS function
  run_rhs(t, linear);

  // Save derivatives to du
  save_derivs(du);
}

/**************************************************************************
 * Preconditioner function
 **************************************************************************/

void CvodeSolver::pre(BoutReal t, BoutReal gamma, BoutReal delta, N_Vector u,
                      N_Vector rvec, N_Vector zvec) {
  TRACE("Running preconditioner: CvodeSolver::pre({})", t);
  const auto backend = nvector_backend();

  const BoutReal tstart = bout::globals::mpi->MPI_Wtime();

  if (!hasPreconditioner()) {
    // Identity (but should never happen)
    N_VScale(1.0, rvec, zvec);
    return;
  }

  // Load state from udata (as with res function)
  backend.copy_state_from_vector(u);

  if (precon_fresh_rhs) {
    // Recompute everything the rhs derives from the state at CVODE's u
    run_rhs(t);
  }

  // Load vector to be inverted into F_vars
  backend.copy_deriv_from_vector(rvec);

  runPreconditioner(t, gamma, delta);

  if (debug_checks > 0) {
    debugStateChange(u, 2);
    if ((dbg_pcalls++ % 50) == 0) {
      // Linearity and repeatability: P(2r) = 2 P(r), P(r) twice the same
      if (dbg_z == nullptr) {
        dbg_r2 = N_VClone(u);
        dbg_z = N_VClone(u);
        dbg_z2 = N_VClone(u);
      }
      backend.copy_deriv_to_vector(dbg_z);
      const BoutReal zn = N_VMaxNorm(dbg_z);
      N_VScale(2.0, rvec, dbg_r2);
      backend.copy_state_from_vector(u);
      backend.copy_deriv_from_vector(dbg_r2);
      runPreconditioner(t, gamma, delta);
      backend.copy_deriv_to_vector(dbg_z2);
      N_VLinearSum(1.0, dbg_z2, -2.0, dbg_z, dbg_z2);
      const BoutReal lin = zn > 0 ? N_VMaxNorm(dbg_z2) / (2 * zn) : 0.0;
      backend.copy_state_from_vector(u);
      backend.copy_deriv_from_vector(rvec);
      runPreconditioner(t, gamma, delta);
      backend.copy_deriv_to_vector(dbg_z2);
      N_VLinearSum(1.0, dbg_z2, -1.0, dbg_z, dbg_z2);
      const BoutReal rep = zn > 0 ? N_VMaxNorm(dbg_z2) / zn : 0.0;
      dbg_lin_max = std::max(dbg_lin_max, lin);
      dbg_rep_max = std::max(dbg_rep_max, rep);
      if (debug_checks > 1) {
        // Sensitivity to rhs-derived fields: rerun the rhs at u, apply P again
        in_check = true;
        backend.copy_state_from_vector(u);
        run_rhs(t);
        in_check = false;
        backend.copy_state_from_vector(u);
        backend.copy_deriv_from_vector(rvec);
        runPreconditioner(t, gamma, delta);
        backend.copy_deriv_to_vector(dbg_z2);
        N_VLinearSum(1.0, dbg_z2, -1.0, dbg_z, dbg_z2);
        const BoutReal st = zn > 0 ? N_VMaxNorm(dbg_z2) / zn : 0.0;
        dbg_stale_max = std::max(dbg_stale_max, st);
        dbg_stale_sum += st;
      }
      dbg_ptests++;
      // Return the first result
      backend.copy_state_from_vector(u);
      backend.copy_deriv_from_vector(dbg_z);
    }
  }

  // Save the solution from F_vars
  backend.copy_state_to_vector(u);
  backend.copy_deriv_to_vector(zvec);

  pre_Wtime += bout::globals::mpi->MPI_Wtime() - tstart;
  pre_ncalls++;
}

/**************************************************************************
 * Jacobian-vector multiplication function
 **************************************************************************/

void CvodeSolver::jac(BoutReal t, N_Vector y, N_Vector v, N_Vector Jv) {
  TRACE("Running Jacobian: CvodeSolver::jac({})", t);
  const auto backend = nvector_backend();

  if (not hasJacobian()) {
    throw BoutException("No jacobian function supplied!\n");
  }

  // Load state from ydate
  backend.copy_state_from_vector(y);

  // Load vector to be multiplied into F_vars
  backend.copy_deriv_from_vector(v);

  // Call function
  runJacobian(t);

  // Save Jv from vars
  backend.copy_state_to_vector(y);
  backend.copy_deriv_to_vector(Jv);
}

/**************************************************************************
 * CVODE RHS functions
 **************************************************************************/

// NOLINTBEGIN(readability-identifier-length)
namespace {
int cvode_linear_rhs(BoutReal t, N_Vector u, N_Vector du, void* user_data) {
  auto* s = static_cast<CvodeSolver*>(user_data);

  // Calculate RHS function
  try {
    s->rhs(t, u, du, true);
  } catch (BoutRhsFail& error) {
    return 1;
  }
  return 0;
}

int cvode_nonlinear_rhs(BoutReal t, N_Vector u, N_Vector du, void* user_data) {
  auto* s = static_cast<CvodeSolver*>(user_data);

  // Calculate RHS function
  try {
    s->rhs(t, u, du, false);
  } catch (BoutRhsFail& error) {
    return 1;
  }
  return 0;
}

/// RHS function for BBD preconditioner
int cvode_bbd_rhs(sunindextype UNUSED(Nlocal), BoutReal t, N_Vector u, N_Vector du,
                  void* user_data) {
  return cvode_linear_rhs(t, u, du, user_data);
}

/// Preconditioner function
int cvode_pre(BoutReal t, N_Vector yy, N_Vector UNUSED(yp), N_Vector rvec, N_Vector zvec,
              BoutReal gamma, BoutReal delta, int UNUSED(lr), void* user_data) {
  auto* s = static_cast<CvodeSolver*>(user_data);

  // Calculate residuals
  s->pre(t, gamma, delta, yy, rvec, zvec);

  return 0;
}

/// Scaled difference-quotient Jacobian-vector product (diagnostic)
int cvode_jtimes_scaled(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y, N_Vector fy,
                        void* user_data, N_Vector tmp) {
  auto* s = static_cast<CvodeSolver*>(user_data);
  return s->jtimesScaled(v, Jv, t, y, fy, tmp);
}

/// Jacobian-vector multiplication function
int cvode_jac(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y, N_Vector UNUSED(fy),
              void* user_data, N_Vector UNUSED(tmp)) {
  auto* s = static_cast<CvodeSolver*>(user_data);

  s->jac(t, y, v, Jv);

  return 0;
}
} // namespace
// NOLINTEND(readability-identifier-length)

#if BOUT_HAS_PETSC
PetscErrorCode CvodeSolver::petscFormFunction(void* UNUSED(dummy), Vec x, Vec f,
                                              void* ctx) {
  auto* s = static_cast<CvodeSolver*>(ctx);

  PetscInt length = 0;
  PetscCall(VecGetLocalSize(x, &length));
  s->petsc_rhs_tmp.resize(static_cast<std::size_t>(length));

  const BoutReal* xdata = nullptr;
  PetscCall(VecGetArrayRead(x, &xdata));

  BoutReal* fdata = nullptr;
  PetscCall(VecGetArray(f, &fdata));

  try {
    s->rhs(s->petsc_t, const_cast<BoutReal*>(xdata), s->petsc_rhs_tmp.data(), true);
  } catch (BoutRhsFail&) {
    PetscCall(VecRestoreArrayRead(x, &xdata));
    PetscCall(VecRestoreArray(f, &fdata));
    return 1;
  }

  for (PetscInt i = 0; i < length; ++i) {
    fdata[i] = xdata[i] - (s->petsc_gamma * s->petsc_rhs_tmp[i]);
  }

  PetscCall(VecRestoreArrayRead(x, &xdata));
  PetscCall(VecRestoreArray(f, &fdata));

  return PETSC_SUCCESS;
}

PetscErrorCode CvodeSolver::petscFormRhsFunction(void* UNUSED(dummy), Vec x, Vec f,
                                                 void* ctx) {
  auto* s = static_cast<CvodeSolver*>(ctx);

  PetscInt length = 0;
  PetscCall(VecGetLocalSize(x, &length));
  s->petsc_rhs_tmp.resize(static_cast<std::size_t>(length));

  const BoutReal* xdata = nullptr;
  PetscCall(VecGetArrayRead(x, &xdata));

  BoutReal* fdata = nullptr;
  PetscCall(VecGetArray(f, &fdata));

  try {
    s->rhs(s->petsc_t, const_cast<BoutReal*>(xdata), s->petsc_rhs_tmp.data(), true);
  } catch (BoutRhsFail&) {
    PetscCall(VecRestoreArrayRead(x, &xdata));
    PetscCall(VecRestoreArray(f, &fdata));
    return 1;
  }

  for (PetscInt i = 0; i < length; ++i) {
    fdata[i] = s->petsc_rhs_tmp[i];
  }

  PetscCall(VecRestoreArrayRead(x, &xdata));
  PetscCall(VecRestoreArray(f, &fdata));

  return PETSC_SUCCESS;
}

int CvodeSolver::petscPSetup(BoutReal t, N_Vector yy, N_Vector UNUSED(yp),
                             CvodeBool jok, CvodeBool* jcurPtr, BoutReal gamma,
                             void* user_data) {
  auto* s = static_cast<CvodeSolver*>(user_data);

  s->petsc_t = t;
  s->petsc_gamma = gamma;

  if (s->nvector_type == NVectorType::ManyVector) {
    throw BoutException("solver:cvode_precon_method=petsc is not supported with "
                        "solver:nvector=manyvector");
  }

  Mat J = s->petsc_preconditioner.jacobian();

  // CVODE judges the last Jacobian still good: rescale it to the new gamma,
  // I - gamma Jf = (gamma/gamma_c) (I - gamma_c Jf) + (1 - gamma/gamma_c) I,
  // rather than recompute it at one RHS evaluation per colour
  if (jok and s->petsc_jac_computed != nullptr) {
    const BoutReal ratio = gamma / s->petsc_jac_gamma;
    PetscErrorCode ierr = MatCopy(s->petsc_jac_computed, J, SAME_NONZERO_PATTERN);
    if (ierr == 0) {
      ierr = MatScale(J, ratio);
    }
    if (ierr == 0) {
      ierr = MatShift(J, 1.0 - ratio);
    }
    if (ierr == 0) {
      ierr = s->petscSetOperators(J);
    }
    if (ierr == 0) {
      ierr = KSPSetUp(s->petsc_ksp);
    }
    if (ierr != 0) {
      return 1;
    }
    if (s->petsc_check) {
      s->petscCheckSetup(t, gamma, false, nullptr, J);
    }
    if (jcurPtr != nullptr) {
      *jcurPtr = 0;
    }
    return 0;
  }

  auto* ydata = N_VGetArrayPointer(yy);

  PetscErrorCode ierr = VecPlaceArray(s->petsc_x, ydata);
  if (ierr != 0) {
    return 1;
  }

  ierr = petscFormFunction(nullptr, s->petsc_x, s->petsc_f, s);
  if (ierr != 0) {
    VecResetArray(s->petsc_x);
    return 1;
  }

  ierr = MatFDColoringSetF(s->petsc_preconditioner.coloring(), s->petsc_f);
  if (ierr != 0) {
    VecResetArray(s->petsc_x);
    return 1;
  }

  ierr = MatZeroEntries(J);
  if (ierr != 0) {
    VecResetArray(s->petsc_x);
    return 1;
  }

  ierr = MatFDColoringApply(J, s->petsc_preconditioner.coloring(), s->petsc_x, nullptr);
  if (ierr != 0) {
    VecResetArray(s->petsc_x);
    return 1;
  }

  ierr = MatAssemblyBegin(J, MAT_FINAL_ASSEMBLY);
  if (ierr == 0) {
    ierr = MatAssemblyEnd(J, MAT_FINAL_ASSEMBLY);
  }
  if (ierr != 0) {
    VecResetArray(s->petsc_x);
    return 1;
  }

  s->maybeExportJacobian(J, s->petsc_x, t, gamma);

  if (s->petsc_jac_computed == nullptr) {
    ierr = MatDuplicate(J, MAT_COPY_VALUES, &s->petsc_jac_computed);
  } else {
    ierr = MatCopy(J, s->petsc_jac_computed, SAME_NONZERO_PATTERN);
  }
  if (ierr != 0) {
    VecResetArray(s->petsc_x);
    return 1;
  }
  s->petsc_jac_gamma = gamma;

  ierr = s->petscSetOperators(J);
  if (ierr == 0) {
    ierr = KSPSetUp(s->petsc_ksp);
  }

  VecResetArray(s->petsc_x);

  if (ierr != 0) {
    return 1;
  }

  if (s->petsc_check) {
    s->petscCheckSetup(t, gamma, true, ydata, J);
  }

  if (s->petsc_dense_probe and not s->petsc_dense_probe_done) {
    s->petsc_dense_probe_done = true;
    s->petscDenseProbe(t, ydata, J);
  }

  if (jcurPtr != nullptr) {
    *jcurPtr = 1;
  }

  return 0;
}

int CvodeSolver::petscPSolve(BoutReal t, N_Vector yy, N_Vector UNUSED(yp), N_Vector rvec,
                             N_Vector zvec, BoutReal gamma, BoutReal delta,
                             int UNUSED(lr), void* user_data) {
  auto* s = static_cast<CvodeSolver*>(user_data);

  // For a user preconditioner shell, which PETSc calls without these
  s->petsc_shell_t = t;
  s->petsc_shell_gamma = gamma;
  s->petsc_shell_delta = delta;
  s->petsc_shell_y = N_VGetArrayPointer(yy);

  auto* rdata = N_VGetArrayPointer(rvec);
  auto* zdata = N_VGetArrayPointer(zvec);

  PetscErrorCode ierr = VecPlaceArray(s->petsc_r, rdata);
  if (ierr == 0) {
    ierr = VecPlaceArray(s->petsc_z, zdata);
  }
  if (ierr == 0) {
    ierr = KSPSolve(s->petsc_ksp, s->petsc_r, s->petsc_z);
  }

  // A failed factorisation returns no error code, only a negative reason, and
  // can leave Inf in z; report it to CVODE as a recoverable failure
  KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
  if (ierr == 0) {
    ierr = KSPGetConvergedReason(s->petsc_ksp, &reason);
  }

  if (s->petsc_check and ierr == 0 and s->petsc_check_failures < 100) {
    PC pc = nullptr;
    PCFailedReason pc_reason = PC_NOERROR;
    if (KSPGetPC(s->petsc_ksp, &pc) == 0) {
      PCGetFailedReason(pc, &pc_reason);
    }
    if (reason < 0 or pc_reason != PC_NOERROR) {
      s->petsc_check_failures++;
      std::fputs(fmt::format("petsc_check solve_failed rank={:d} t={:.6e} gamma={:.6e} "
                             "ksp={:s} pc={:s}\n",
                             BoutComm::rank(), t, gamma, KSPConvergedReasons[reason],
                             PCFailedReasons[pc_reason])
                     .c_str(),
                 stderr);
    }
  }

  VecResetArray(s->petsc_r);
  VecResetArray(s->petsc_z);

  return (ierr == 0 and reason >= 0) ? 0 : 1;
}

PetscErrorCode CvodeSolver::petscUserShellApply(PC pc, Vec x, Vec y) {
  CvodeSolver* s = nullptr;
  PetscCall(PCShellGetContext(pc, &s));

  const BoutReal tstart = bout::globals::mpi->MPI_Wtime();

  const BoutReal* xdata = nullptr;
  BoutReal* ydata = nullptr;
  PetscCall(VecGetArrayRead(x, &xdata));
  PetscCall(VecGetArray(y, &ydata));

  // As CvodeSolver::pre: load the state, then the vector to be inverted
  s->load_vars(s->petsc_shell_y);
  s->load_derivs(const_cast<BoutReal*>(xdata));

  s->runPreconditioner(s->petsc_shell_t, s->petsc_shell_gamma, s->petsc_shell_delta);

  s->save_vars(s->petsc_shell_y);
  s->save_derivs(ydata);

  for (std::size_t i = 0; i < s->petsc_shell_mask.size(); ++i) {
    ydata[i] *= s->petsc_shell_mask[i];
  }

  PetscCall(VecRestoreArray(y, &ydata));
  PetscCall(VecRestoreArrayRead(x, &xdata));

  s->pre_Wtime += bout::globals::mpi->MPI_Wtime() - tstart;
  s->pre_ncalls++;

  return PETSC_SUCCESS;
}

PetscErrorCode CvodeSolver::petscMfResidualMult(Mat A, Vec v, Vec out) {
  CvodeSolver* s = nullptr;
  PetscCall(MatShellGetContext(A, &s));
  PetscInt length = 0;
  PetscCall(VecGetLocalSize(v, &length));
  const auto n = static_cast<std::size_t>(length);
  s->petsc_mf_f.resize(n);
  s->petsc_mf_yv.resize(n);
  s->petsc_mf_fv.resize(n);

  // CVODE's current state, time and gamma, which petscPSolve stored for the
  // user preconditioner shell; the rhs must run at the shell's time, since
  // Hermes-3's preconditioner refuses a state set at another time
  BoutReal* y = s->petsc_shell_y;
  PetscCheck(y != nullptr, PETSC_COMM_SELF, PETSC_ERR_ORDER,
             "cvode_petsc_mf_residual: product before the first preconditioner solve");
  const BoutReal t = s->petsc_shell_t;
  const BoutReal gamma = s->petsc_shell_gamma;
  if (s->petsc_mf_weights == nullptr) {
    s->petsc_mf_weights = N_VClone(s->uvec);
  }
  CVodeGetErrWeights(s->cvode_mem, s->petsc_mf_weights);
  const BoutReal* w = N_VGetArrayPointer(s->petsc_mf_weights);

  const BoutReal* vdata = nullptr;
  BoutReal* odata = nullptr;
  PetscCall(VecGetArrayRead(v, &vdata));
  PetscCall(VecGetArray(out, &odata));

  // CVODE's sigma: sigma v has weighted RMS size 1
  BoutReal local_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    local_sum += SQ(w[i] * vdata[i]);
  }
  BoutReal sum = 0.0;
  bout::globals::mpi->MPI_Allreduce(&local_sum, &sum, 1, MPI_DOUBLE, MPI_SUM,
                                    BoutComm::get());

  int failed = 0;
  if (sum > 0.0) {
    const BoutReal sigma =
        1.0 / std::sqrt(sum / static_cast<BoutReal>(s->petsc_global_N));
    for (std::size_t i = 0; i < n; ++i) {
      s->petsc_mf_yv[i] = y[i] + sigma * vdata[i];
    }
    try {
      s->rhs(t, s->petsc_mf_yv.data(), s->petsc_mf_fv.data(), true);
      // f(y) last, so the user preconditioner then sees the state at y
      s->rhs(t, y, s->petsc_mf_f.data(), true);
      for (std::size_t i = 0; i < n; ++i) {
        odata[i] = vdata[i] - gamma * (s->petsc_mf_fv[i] - s->petsc_mf_f[i]) / sigma;
      }
    } catch (BoutRhsFail&) {
      failed = 1;
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      odata[i] = 0.0;
    }
  }

  PetscCall(VecRestoreArray(out, &odata));
  PetscCall(VecRestoreArrayRead(v, &vdata));
  return failed == 0 ? PETSC_SUCCESS : PETSC_ERR_NOT_CONVERGED;
}

PetscErrorCode CvodeSolver::attachUserShells(PC pc, int& nshells) {
  PetscBool is_shell = PETSC_FALSE;
  PetscBool is_composite = PETSC_FALSE;
  PetscCall(
      PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCSHELL, &is_shell));
  PetscCall(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCCOMPOSITE,
                                   &is_composite));

  if (is_shell) {
    PetscCall(PCShellSetContext(pc, this));
    PetscCall(PCShellSetApply(pc, petscUserShellApply));
    PetscCall(PCShellSetName(pc, "BOUT++ user preconditioner"));
    nshells++;
  } else if (is_composite) {
    PetscInt npc = 0;
    PetscCall(PCCompositeGetNumberPC(pc, &npc));
    for (PetscInt i = 0; i < npc; ++i) {
      PC sub = nullptr;
      PetscCall(PCCompositeGetPC(pc, i, &sub));
      PetscCall(attachUserShells(sub, nshells));
    }
  }
  return PETSC_SUCCESS;
}

void CvodeSolver::makeShellMask(const std::string& fields, int nlocal) {
  petsc_shell_mask = makeFieldMask(fields, nlocal, "cvode_petsc_shell_fields");
}

PetscErrorCode CvodeSolver::petscSetOperators(Mat J) {
  Mat pmat = J;
  if (petsc_block_mask) {
    if (petsc_jac_block == nullptr) {
      PetscCall(MatDuplicate(J, MAT_COPY_VALUES, &petsc_jac_block));
      PetscCall(MatSetOption(petsc_jac_block, MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE));
    } else {
      PetscCall(MatCopy(J, petsc_jac_block, SAME_NONZERO_PATTERN));
    }
    PetscInt istart = 0;
    PetscCall(MatGetOwnershipRange(J, &istart, nullptr));
    std::vector<PetscInt> rows(petsc_block_rows_out);
    for (auto& row : rows) {
      row += istart;
    }
    // A block solve returns its input over 1e20 on these rows
    PetscCall(MatZeroRowsColumns(petsc_jac_block, static_cast<PetscInt>(rows.size()),
                                 rows.data(), 1e20, nullptr, nullptr));
    pmat = petsc_jac_block;
  }
  PetscCall(KSPSetOperators(petsc_ksp, petsc_mf_residual ? petsc_mf_matrix : J, pmat));
  return PETSC_SUCCESS;
}

std::vector<BoutReal> CvodeSolver::makeFieldMask(const std::string& fields, int nlocal,
                                                 const std::string& option) {
  std::set<std::string> names;
  for (const auto& name : strsplit(fields, ',')) {
    names.insert(trim(name));
  }

  // 1 in the time derivatives of the listed fields, 0 in all others; the rhs
  // overwrites these before they are next used.
  std::set<std::string> found;
  for (const auto& f : f2d) {
    const bool keep = names.count(f.name) > 0;
    *f.F_var = keep ? 1.0 : 0.0;
    if (keep) {
      found.insert(f.name);
    }
  }
  for (const auto& f : f3d) {
    const bool keep = names.count(f.name) > 0;
    *f.F_var = keep ? 1.0 : 0.0;
    if (keep) {
      found.insert(f.name);
    }
  }
  for (const auto& name : names) {
    if (found.count(name) == 0) {
      throw BoutException("solver:{:s} names '{:s}', which is not an evolved field",
                          option, name);
    }
  }

  std::vector<BoutReal> mask(nlocal);
  save_derivs(mask.data());
  return mask;
}

void CvodeSolver::makeCheckFieldMap(int nlocal) {
  // Each field's number in its time derivative; as in makeShellMask, the rhs
  // overwrites these before they are next used
  petsc_check_names.clear();
  for (const auto& f : f2d) {
    *f.F_var = static_cast<BoutReal>(petsc_check_names.size());
    petsc_check_names.push_back(f.name);
  }
  for (const auto& f : f3d) {
    *f.F_var = static_cast<BoutReal>(petsc_check_names.size());
    petsc_check_names.push_back(f.name);
  }

  std::vector<BoutReal> field(nlocal);
  save_derivs(field.data());
  petsc_check_field.resize(nlocal);
  std::transform(field.begin(), field.end(), petsc_check_field.begin(),
                 [](BoutReal k) { return static_cast<int>(k); });
}

void CvodeSolver::petscCheckSetup(BoutReal t, BoutReal gamma, bool fresh,
                                  const BoutReal* y, Mat jacobian) {
  const bool root = BoutComm::rank() == 0;

  long int steps = 0;
  long int newton_fails = 0;
  long int step_fails = 0;
  long int error_fails = 0;
  long int liters = 0;
  sunrealtype h = 0.0;
  CVodeGetNumSteps(cvode_mem, &steps);
  CVodeGetCurrentStep(cvode_mem, &h);
  CVodeGetNumNonlinSolvConvFails(cvode_mem, &newton_fails);
#if SUNDIALS_VERSION_AT_LEAST(6, 2, 0)
  CVodeGetNumStepSolveFails(cvode_mem, &step_fails);
#endif
  CVodeGetNumErrTestFails(cvode_mem, &error_fails);
  CVodeGetNumLinIters(cvode_mem, &liters);

  if (root) {
    std::fputs(fmt::format("petsc_check setup t={:.6e} gamma={:.6e} {:s} steps={:d} "
                           "h={:.6e} newton_fails={:d} step_fails={:d} "
                           "error_fails={:d} liters={:d}\n",
                           t, gamma, fresh ? "fresh" : "rescaled", steps, h,
                           newton_fails, step_fails, error_fails, liters)
                   .c_str(),
               stderr);
  }

  if (not fresh) {
    return;
  }

  // The coloured matrix M is I - gamma Jf. Compare its Jf v = (v - M v) / gamma
  // with the rhs difference f(y + v) - f(y), in CVODE's weighted norm, for v of
  // weighted RMS size 1, as CVODE's own difference quotient takes. Comparing Jf
  // rather than M keeps the identity from hiding an error in Jf at small gamma.
  const auto n = static_cast<int>(petsc_check_field.size());
  const auto nfields = static_cast<int>(petsc_check_names.size());

  N_Vector weights = N_VClone(uvec);
  CVodeGetErrWeights(cvode_mem, weights);
  const BoutReal* w = N_VGetArrayPointer(weights);

  PetscInt row0 = 0;
  VecGetOwnershipRange(petsc_x, &row0, nullptr);

  // A failed rhs on any processor skips the comparison on all of them
  auto evaluate = [this, t](BoutReal* u, BoutReal* du) {
    int failed = 0;
    try {
      rhs(t, u, du, true);
    } catch (BoutRhsFail&) {
      failed = 1;
    }
    int any_failed = 0;
    bout::globals::mpi->MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX,
                                      BoutComm::get());
    return any_failed == 0;
  };

  std::vector<BoutReal> y0(y, y + n);
  std::vector<BoutReal> f0(n);
  std::vector<BoutReal> f1(n);
  std::vector<BoutReal> yv(n);
  std::vector<BoutReal> mv(n);

  if (not evaluate(y0.data(), f0.data())) {
    if (root) {
      std::fputs("petsc_check jacobian skipped: rhs failed at y\n", stderr);
    }
    N_VDestroy(weights);
    return;
  }

  // v_i = +-1 / w_i, with fixed pseudo-random signs, so every run checks the same v
  std::mt19937 generator(12345U + static_cast<unsigned>(BoutComm::rank()));
  std::vector<BoutReal> random_v(n);
  for (int i = 0; i < n; ++i) {
    random_v[i] = (((generator() & 1U) != 0U) ? petsc_check_scale : -petsc_check_scale)
                  / w[i];
  }

  // A smooth v: f(y), scaled to weighted RMS size 1
  BoutReal local_sum = 0.0;
  for (int i = 0; i < n; ++i) {
    local_sum += SQ(w[i] * f0[i]);
  }
  BoutReal sum = 0.0;
  bout::globals::mpi->MPI_Allreduce(&local_sum, &sum, 1, MPI_DOUBLE, MPI_SUM,
                                    BoutComm::get());
  const BoutReal scale =
      sum > 0.0
          ? petsc_check_scale / std::sqrt(sum / static_cast<BoutReal>(petsc_global_N))
          : 0.0;
  std::vector<BoutReal> rhs_v(n);
  for (int i = 0; i < n; ++i) {
    rhs_v[i] = scale * f0[i];
  }

  const std::array<const char*, 2> labels{"random", "rhs"};
  const std::array<const std::vector<BoutReal>*, 2> vectors{&random_v, &rhs_v};
  for (std::size_t c = 0; c < labels.size(); ++c) {
    const auto& v = *vectors[c];
    for (int i = 0; i < n; ++i) {
      yv[i] = y0[i] + v[i];
    }
    if (not evaluate(yv.data(), f1.data())) {
      if (root) {
        std::fputs(fmt::format("petsc_check jacobian v={:s} skipped: rhs failed\n",
                               labels[c])
                       .c_str(),
                   stderr);
      }
      continue;
    }

    VecPlaceArray(petsc_r, v.data());
    VecPlaceArray(petsc_z, mv.data());
    MatMult(jacobian, petsc_r, petsc_z);
    VecResetArray(petsc_r);
    VecResetArray(petsc_z);

    // Per field: sums of squares of W (Jf v - df), W df and W v; the largest
    // |W (Jf v - df)| and |W df|, each with its global row
    std::vector<BoutReal> sums(3 * nfields, 0.0);
    struct ValueRow {
      double value;
      int row;
    };
    std::vector<ValueRow> largest(2 * nfields, ValueRow{0.0, -1});
    for (int i = 0; i < n; ++i) {
      const int k = petsc_check_field[i];
      const BoutReal df = w[i] * (f1[i] - f0[i]);
      const BoutReal err = w[i] * (v[i] - mv[i]) / gamma - df;
      sums[k] += SQ(err);
      sums[nfields + k] += SQ(df);
      sums[2 * nfields + k] += SQ(w[i] * v[i]);
      const int row = static_cast<int>(row0) + i;
      if (std::abs(err) > largest[k].value) {
        largest[k] = ValueRow{std::abs(err), row};
      }
      if (std::abs(df) > largest[nfields + k].value) {
        largest[nfields + k] = ValueRow{std::abs(df), row};
      }
    }
    std::vector<BoutReal> total(sums.size());
    bout::globals::mpi->MPI_Allreduce(sums.data(), total.data(),
                                      static_cast<int>(sums.size()), MPI_DOUBLE,
                                      MPI_SUM, BoutComm::get());
    std::vector<ValueRow> global_largest(largest.size());
    bout::globals::mpi->MPI_Allreduce(largest.data(), global_largest.data(),
                                      static_cast<int>(largest.size()),
                                      MPI_DOUBLE_INT, MPI_MAXLOC, BoutComm::get());

    if (root) {
      for (int k = 0; k < nfields; ++k) {
        const BoutReal df2 = total[nfields + k];
        const BoutReal ratio_2 = df2 > 0.0 ? std::sqrt(total[k] / df2) : -1.0;
        const BoutReal dfmax = global_largest[nfields + k].value;
        const BoutReal ratio_max = dfmax > 0.0 ? global_largest[k].value / dfmax : -1.0;
        // The size of gamma df = gamma (f(y + v) - f(y)) against v: how much the
        // rhs's own Jacobian weighs in CVODE's operator I - gamma J
        const BoutReal v2 = total[2 * nfields + k];
        const BoutReal gamma_jf = v2 > 0.0 ? gamma * std::sqrt(df2 / v2) : -1.0;
        std::fputs(fmt::format("petsc_check jacobian t={:.6e} gamma={:.6e} v={:s} "
                               "field={:s} ratio_2={:.3e} ratio_max={:.3e} "
                               "worst_row={:d} gamma_jf={:.3e}\n",
                               t, gamma, labels[c], petsc_check_names[k], ratio_2,
                               ratio_max, global_largest[k].row, gamma_jf)
                       .c_str(),
                   stderr);
      }
    }
  }

  // Leave Hermes-3's stored state at y, not at y + v
  evaluate(y0.data(), f1.data());
  N_VDestroy(weights);
}

void CvodeSolver::petscDenseProbe(BoutReal t, const BoutReal* y, Mat jacobian) {
  const bool root = BoutComm::rank() == 0;
  const int nprocs = BoutComm::size();
  const auto n = static_cast<int>(petsc_check_field.size());
  const auto nfields = static_cast<int>(petsc_check_names.size());

  // A failed rhs on any processor fails it on all of them
  auto evaluate = [this, t](BoutReal* u, BoutReal* du) {
    int failed = 0;
    try {
      rhs(t, u, du, true);
    } catch (BoutRhsFail&) {
      failed = 1;
    }
    int any_failed = 0;
    bout::globals::mpi->MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX,
                                      BoutComm::get());
    return any_failed == 0;
  };
  auto sum_all = [](std::vector<BoutReal>& v) {
    std::vector<BoutReal> total(v.size());
    bout::globals::mpi->MPI_Allreduce(v.data(), total.data(), static_cast<int>(v.size()),
                                      MPI_DOUBLE, MPI_SUM, BoutComm::get());
    v = total;
  };
  auto max_all = [](std::vector<BoutReal>& v) {
    std::vector<BoutReal> total(v.size());
    bout::globals::mpi->MPI_Allreduce(v.data(), total.data(), static_cast<int>(v.size()),
                                      MPI_DOUBLE, MPI_MAX, BoutComm::get());
    v = total;
  };

  PetscInt row0 = 0;
  VecGetOwnershipRange(petsc_x, &row0, nullptr);
  // Each processor's first global row, to find the owner of a column
  std::vector<BoutReal> starts(nprocs + 1, 0.0);
  starts[BoutComm::rank()] = static_cast<BoutReal>(row0);
  sum_all(starts);
  starts[nprocs] = static_cast<BoutReal>(petsc_global_N);

  // PETSc's ds step (MatFDColoringApply): err * max(|u|, umin), with u's sign
  PetscReal err = PETSC_SQRT_MACHINE_EPSILON;
  PetscReal umin = 100.0 * PETSC_SQRT_MACHINE_EPSILON;
  PetscOptionsGetReal(nullptr, nullptr, "-mat_fd_coloring_err", &err, nullptr);
  PetscOptionsGetReal(nullptr, nullptr, "-mat_fd_coloring_umin", &umin, nullptr);

  // Each local row's pattern in the coloured matrix, sorted
  std::vector<std::vector<PetscInt>> pattern(n);
  for (int i = 0; i < n; ++i) {
    PetscInt ncols = 0;
    const PetscInt* cols = nullptr;
    MatGetRow(jacobian, row0 + i, &ncols, &cols, nullptr);
    pattern[i].assign(cols, cols + ncols);
    MatRestoreRow(jacobian, row0 + i, &ncols, &cols, nullptr);
    std::sort(pattern[i].begin(), pattern[i].end());
  }

  std::vector<BoutReal> y0(y, y + n);
  std::vector<BoutReal> f0(n);
  std::vector<BoutReal> f1(n);
  if (not evaluate(y0.data(), f0.data()) or not evaluate(y0.data(), f1.data())) {
    if (root) {
      std::fputs("dense_probe skipped: rhs failed at y\n", stderr);
    }
    return;
  }

  // Per field: the largest |f1 - f0| and the largest |f0|
  auto print_repeat = [&](const char* label) {
    std::vector<BoutReal> largest(2 * nfields, 0.0);
    for (int i = 0; i < n; ++i) {
      const int k = petsc_check_field[i];
      largest[k] = std::max(largest[k], std::abs(f1[i] - f0[i]));
      largest[nfields + k] = std::max(largest[nfields + k], std::abs(f0[i]));
    }
    max_all(largest);
    if (root) {
      for (int k = 0; k < nfields; ++k) {
        std::fputs(fmt::format("dense_probe repeat={:s} field={:s} max_diff={:.3e} "
                               "max_rhs={:.3e}\n",
                               label, petsc_check_names[k], largest[k],
                               largest[nfields + k])
                       .c_str(),
                   stderr);
      }
    }
  };
  print_repeat("before");

  struct Response {
    PetscInt row;
    PetscInt col;
    BoutReal value;
  };
  std::vector<Response> outside;
  constexpr std::size_t max_records = 200000;
  long dropped = 0;
  int failed_columns = 0;
  std::vector<BoutReal> row_max(n, 0.0);
  std::vector<BoutReal> yc(y0);
  int owner = 0;
  for (PetscInt c = 0; c < petsc_global_N; ++c) {
    while (static_cast<BoutReal>(c) >= starts[owner + 1]) {
      ++owner;
    }
    std::vector<BoutReal> step(1, 0.0);
    if (owner == BoutComm::rank()) {
      const auto i = static_cast<int>(c - row0);
      const BoutReal mag = std::max(std::abs(y0[i]), static_cast<BoutReal>(umin));
      step[0] = err * (y0[i] >= 0.0 ? mag : -mag);
      yc[i] = y0[i] + step[0];
    }
    sum_all(step);
    if (evaluate(yc.data(), f1.data())) {
      for (int i = 0; i < n; ++i) {
        const BoutReal d = (f1[i] - f0[i]) / step[0];
        if (d == 0.0) {
          continue;
        }
        row_max[i] = std::max(row_max[i], std::abs(d));
        if (not std::binary_search(pattern[i].begin(), pattern[i].end(), c)) {
          if (outside.size() < max_records) {
            outside.push_back(Response{row0 + i, c, d});
          } else {
            ++dropped;
          }
        }
      }
    } else {
      ++failed_columns;
    }
    if (owner == BoutComm::rank()) {
      yc[c - row0] = y0[c - row0];
    }
  }

  const std::string datadir = Options::root()["datadir"];
  const auto filename = fmt::format("{}/dense_probe.{}.csv", datadir, BoutComm::rank());
  std::FILE* file = std::fopen(filename.c_str(), "w");
  if (file == nullptr) {
    throw BoutException("solver:cvode_petsc_dense_probe could not open {}", filename);
  }
  std::fputs("row,col,value,row_max\n", file);
  // Per field of the row: responses outside the pattern above 1e-8 of the
  // row's largest response, and the largest such ratio
  std::vector<BoutReal> counts(nfields, 0.0);
  std::vector<BoutReal> worst(nfields, 0.0);
  for (const auto& r : outside) {
    const auto i = static_cast<int>(r.row - row0);
    std::fputs(fmt::format("{:d},{:d},{:.9e},{:.9e}\n", r.row, r.col, r.value, row_max[i])
                   .c_str(),
               file);
    const BoutReal ratio = std::abs(r.value) / row_max[i];
    if (ratio > 1e-8) {
      const int k = petsc_check_field[i];
      counts[k] += 1.0;
      worst[k] = std::max(worst[k], ratio);
    }
  }
  std::fclose(file);
  sum_all(counts);
  max_all(worst);
  std::vector<BoutReal> lost{static_cast<BoutReal>(dropped),
                             static_cast<BoutReal>(failed_columns)};
  sum_all(lost);
  if (root) {
    for (int k = 0; k < nfields; ++k) {
      std::fputs(fmt::format("dense_probe outside field={:s} entries={:.0f} "
                             "worst_ratio={:.3e}\n",
                             petsc_check_names[k], counts[k], worst[k])
                     .c_str(),
                 stderr);
    }
    std::fputs(fmt::format("dense_probe columns={:d} err={:.3e} umin={:.3e} "
                           "dropped={:.0f} failed_columns={:.0f}\n",
                           petsc_global_N, err, umin, lost[0], lost[1] / nprocs)
                   .c_str(),
               stderr);
  }

  // Once more at y, after every perturbed call; this also leaves Hermes-3's
  // stored state at y
  if (evaluate(y0.data(), f1.data())) {
    print_repeat("after");
  }
}
#endif

void CvodeSolver::resetInternalFields() {
  const auto backend = nvector_backend();

  backend.copy_state_to_vector(uvec);

  if (CVodeReInit(cvode_mem, simtime, uvec) != CV_SUCCESS) {
    throw BoutException("CVodeReInit failed\n");
  }
}
#endif
