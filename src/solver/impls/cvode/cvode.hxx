/**************************************************************************
 * Interface to SUNDIALS CVODE
 *
 **************************************************************************
 * Copyright 2010 - 2026 BOUT++ contributors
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

#ifndef BOUT_SUNDIAL_SOLVER_H
#define BOUT_SUNDIAL_SOLVER_H

#include "bout/bout_enum_class.hxx"
#include "bout/build_defines.hxx"
#include "bout/solver.hxx"
#include <memory>
#include <fstream>

#if not BOUT_HAS_CVODE

namespace {
RegisterUnavailableSolver
    registerunavailablecvode("cvode", "BOUT++ was not configured with CVODE/SUNDIALS");
}

#else

#include "../../sundials_nvector_interface.hxx"
#include "bout/bout_types.hxx"
#include "bout/petsc_preconditioner.hxx"
#include "bout/region.hxx"
#include "bout/sundials_backports.hxx"

#if BOUT_HAS_PETSC
#include "bout/petsclib.hxx"

#include <petscksp.h>
#include <petscvec.h>
#endif

#include <string>
#include <vector>
#include <fstream>
#include <memory>

class CvodeSolver;
class Options;

namespace {
RegisterSolver<CvodeSolver> registersolvercvode("cvode");
}

// Preconditioner selection for CVODE.
// Note: String comparisons are case-insensitive so "Auto" avoids conflict with keyword
BOUT_ENUM_CLASS(CvodePreconMethod, none, Auto, user, petsc, bbd);
BOUT_ENUM_CLASS_NS(bout, CvodeJacobianExportTrigger,
                   output,      ///< Export once per solver output timestep
                   linear_setup ///< Export whenever CVODE rebuilds linear solver data
);

#if SUNDIALS_VERSION_AT_LEAST(6, 0, 0)
using CvodeBool = sunbooleantype;
#else
using CvodeBool = booleantype;
#endif

class CvodeSolver : public Solver {
public:
  explicit CvodeSolver(Options* opts = nullptr);
  ~CvodeSolver() override;

  BoutReal getCurrentTimestep() override { return hcur; }

  int init() override;
  int run() override;
  BoutReal run(BoutReal tout);

  void resetInternalFields() override;

  // These functions are used internally (but need to be public)
  void rhs(BoutReal t, N_Vector u, N_Vector du, bool linear);
  /// This version will copy data to/from a linear vector into BOUT++ fields
  void rhs(BoutReal t, BoutReal* u, BoutReal* du, bool linear);
  void pre(BoutReal t, BoutReal gamma, BoutReal delta, N_Vector u, N_Vector rvec,
           N_Vector zvec);
  void jac(BoutReal t, N_Vector y, N_Vector v, N_Vector Jv);

private:
#if BOUT_HAS_PETSC
  /// PETSc callback for the CVODE system function ``x - gamma * rhs(t, x)``.
  static PetscErrorCode petscFormFunction(void* dummy, Vec x, Vec f, void* ctx);
  /// PETSc callback for the raw CVODE RHS ``rhs(t, x)`` with ``linear=true``.
  static PetscErrorCode petscFormRhsFunction(void* dummy, Vec x, Vec f, void* ctx);
  static int petscPSetup(BoutReal t, N_Vector yy, N_Vector yp, CvodeBool jok,
                         CvodeBool* jcurPtr, BoutReal gamma, void* user_data);
  static int petscPSolve(BoutReal t, N_Vector yy, N_Vector yp, N_Vector rvec,
                         N_Vector zvec, BoutReal gamma, BoutReal delta, int lr,
                         void* user_data);
  /// PETSc PCSHELL apply: run the user preconditioner, as ``pre`` does, at the
  /// state, time and gamma of the current ``petscPSolve``.
  static PetscErrorCode petscUserShellApply(PC pc, Vec x, Vec y);
  /// solver:cvode_petsc_mf_residual: the MatShell product
  /// ``v - gamma (f(y + sigma v) - f(y)) / sigma``, CVODE's operator by its own
  /// difference quotient (sigma v of weighted RMS size 1), at the state, time,
  /// gamma and error weights of the current ``petscPSolve``; f(y) is evaluated
  /// last, so the user preconditioner then sees the state at y
  static PetscErrorCode petscMfResidualMult(Mat A, Vec v, Vec out);
  /// Give each PCSHELL in ``pc``, or among the preconditioners of a
  /// PCCOMPOSITE ``pc``, the user preconditioner; count them in ``nshells``.
  PetscErrorCode attachUserShells(PC pc, int& nshells);
  /// Set ``petsc_shell_mask``: 1 on the rows of the comma-separated evolved
  /// ``fields``, 0 on all others, ``nlocal`` rows in the solver's order.
  void makeShellMask(const std::string& fields, int nlocal);
  /// 1 on the rows of the comma-separated evolved ``fields``, 0 on all others,
  /// ``nlocal`` rows in the solver's order; ``option`` names the input option
  /// in the error for a field that is not evolved.
  std::vector<BoutReal> makeFieldMask(const std::string& fields, int nlocal,
                                      const std::string& option);
  /// Give ``petsc_ksp`` its operators after a setup that left ``J``: the
  /// matrix-free product or ``J`` as Amat, and as Pmat ``J``, or with
  /// solver:cvode_petsc_block_fields its copy ``petsc_jac_block``, whose rows
  /// and columns outside those fields hold only a large diagonal.
  PetscErrorCode petscSetOperators(Mat J);
  /// Set ``petsc_check_field``, the evolved field of each of the ``nlocal``
  /// rows, and ``petsc_check_names``, the fields' names.
  void makeCheckFieldMap(int nlocal);
  /// solver:cvode_petsc_check: print a trace of this setup to stderr; after a
  /// ``fresh`` Jacobian, also compare it with differences of the rhs at ``y``.
  void petscCheckSetup(BoutReal t, BoutReal gamma, bool fresh, const BoutReal* y,
                       Mat jacobian);
  /// solver:cvode_petsc_dense_probe: evaluate the rhs at ``y`` twice, then
  /// difference each global column alone at PETSc's ds step, write each
  /// response outside ``jacobian``'s pattern to dense_probe.<rank>.csv in
  /// datadir, and evaluate the rhs at ``y`` once more; print the summary
  /// and both repeat differences to stderr.
  void petscDenseProbe(BoutReal t, const BoutReal* y, Mat jacobian);
  /// Write one Jacobian matrix and the shared metadata JSON.
  void exportMatrixAndMetadata(bout::JacobianExportKind kind, Mat jacobian);
  /// Build and save a diagnostic Jacobian of the requested kind.
  void saveDiagnosticJacobian(bout::JacobianExportKind kind, Vec x, BoutReal t,
                              BoutReal gamma);
  /// Save Jacobians during CVODE linear solver setup callbacks.
  void maybeExportJacobian(Mat system_jacobian, Vec x, BoutReal t, BoutReal gamma);
  /// Save Jacobians once per solver output timestep.
  void maybeExportOutputJacobian(BoutReal t);
#endif

  BoutReal hcur; //< Current internal timestep

  bool diagnose{false}; //< Output additional diagnostics

  N_Vector uvec{nullptr};   //< Values
  void* cvode_mem{nullptr}; //< CVODE internal memory block

  BoutReal pre_Wtime{0.0}; //< Time in preconditioner
  int pre_ncalls{0};       //< Number of calls to preconditioner

  /// Use Adams Moulton implicit multistep. Otherwise BDF method
  bool adams_moulton;
  /// Use functional iteration instead of Newton
  bool func_iter;
  /// Maximum order of method to use. < 0 means no limit
  int max_order;
  bool stablimdet;
  /// Absolute tolerance
  BoutReal abstol;
  /// Relative tolerance
  BoutReal reltol;
  /// Use separate absolute tolerance for each field
  bool use_vector_abstol;
  /// Maximum number of internal steps between outputs.
  int mxsteps;
  /// Maximum time step size
  BoutReal max_timestep;
  /// Minimum time step size
  BoutReal min_timestep;
  /// Starting time step. < 0 then chosen by CVODE.
  BoutReal start_timestep;
  /// Maximum order
  int mxorder;
  /// Maximum number of nonlinear iterations allowed by CVODE before
  /// reducing timestep. CVODE default (used if this option is
  /// negative) is 3
  int max_nonlinear_iterations;
  /// Max number of steps between calls to linear solver setup
  long int lsetup_frequency;
  /// Max number of steps between Jacobian/preconditioner evaluations
  long int jac_eval_frequency;
  /// Use CVODE function CVodeSetConstraints to constrain variables -
  /// the constraint to be applied is set by the positivity_constraint
  /// option in the subsection for each variable
  bool apply_positivity_constraints;
  /// Maximum number of linear iterations
  int maxl;
  /// Use right preconditioner? Otherwise use left.
  bool rightprec;
  bool use_jacobian;
  CvodePreconMethod precon_method;
  NVectorType nvector_type;
  BoutReal cvode_nonlinear_convergence_coef;
  BoutReal cvode_linear_convergence_coef;
  bool save_jacobian; ///< Save PETSc Jacobian diagnostics to ``datadir``?
  bout::JacobianExportKind
      jacobian_export_kind; ///< Export ``system`` or ``rhs`` Jacobian
  bout::CvodeJacobianExportTrigger
      jacobian_export_trigger; ///< Export on ``output`` or ``linear_setup``
  /// Save the right-hand side of the first N linear solves to ``datadir``
  int save_linear_rhs;
  /// Recompute the rhs at CVODE's state before each user preconditioner call,
  /// so coefficients derived in the rhs belong to that state
  bool precon_fresh_rhs;
  /// Write one line per internal CVODE step to step_trace.csv (rank 0)
  bool step_trace;
  void writeStepTrace(BoutReal t);
  /// GMRES-aware step control (all off by default):
  /// never accept an unconverged linear correction, on any Newton iteration
  bool linear_strict;
  /// accept a solve whose residual is within this factor of tol as converged
  BoutReal linear_accept_factor;
  /// adaptive step limit learned from the linear solves
  bool linear_step_control;
  BoutReal lsc_hold, lsc_relax, lsc_safety;
  /// memory of the smallest failing step: limit <= margin * wall; wall grows per quiet step
  BoutReal lsc_wall_margin, lsc_wall_relax;
  /// apply the limit even while CVODE keeps its step (narrow its fixed-step band)
  bool lsc_enforce;
  bool lsc_band_narrow{false};
  /// restarts of SPGMR / SPFGMR (SUNDIALS default 0)
  int gmres_max_restarts;
  /// Current learned step limit (0 = none), last fitted exponent, last action
  BoutReal lsc_hlim{0.0}, lsc_p{1.0}, lsc_wall{0.0};
  int lsc_action{0}; // 0 none, 1 cut, 2 hold, 3 relax, 4 released
  int lsc_step_maxit{0}, lsc_step_fails{0}, lsc_step_solves{0};
  BoutReal lsc_step_worst{0.0}; ///< largest final residual / tol of an unconverged solve
  /// Local vector entry -> field index and global mesh indices, in BOUT's packing order
  struct EntryLoc {
    int field, gx, gy, z;
  };
  std::vector<EntryLoc> entry_map;
  void buildEntryMap();
  /// Worst weighted local-error entry per step, worst_cell.csv (rank 0)
  std::unique_ptr<std::ofstream> worst_file;
  void writeWorstCell(BoutReal t, N_Vector ele, N_Vector ewt);
  /// Snapshot of ele, ewt, y, y' for a few steps after a given time
  BoutReal snapshot_after_t;
  int snapshot_steps;
  int snapshot_written{0};
  void writeSnapshot(BoutReal t);
  long lsc_rejected{0}, lsc_near_accepted{0};
  void linearStepControl();
  /// Own difference-quotient Jv: sigma = factor / ||v|| (WRMS, or max-norm of v*ewt)
  BoutReal jtimes_sigma_factor;
  bool jtimes_maxnorm;
  N_Vector jtimes_ewt{nullptr};
  /// Diagnostic: check every k-th Jv against a sigma sweep (jtimes_check.csv)
  int jtimes_check;
  long jtimes_count{0};
  bool in_check{false};
  N_Vector jc_a{nullptr}, jc_b{nullptr}, jc_ref{nullptr}, jc_work{nullptr};
  std::unique_ptr<std::ofstream> jcheck_file;
  void jtimesCheck(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y, N_Vector fy,
                   BoutReal sig);
  /// Diagnostic: count state write-backs and test the preconditioner (debug_checks.csv)
  int debug_checks;
  N_Vector dbg_tmp{nullptr}, dbg_r2{nullptr}, dbg_z{nullptr}, dbg_z2{nullptr};
  long dbg_calls[3]{0, 0, 0};   // nonlinear rhs, linear rhs, psolve
  long dbg_changed[3]{0, 0, 0}; // calls whose state write-back changed the vector
  long dbg_entries[3]{0, 0, 0}; // entries changed
  BoutReal dbg_relmax[3]{0, 0, 0}; // largest |change| / |value|
  BoutReal dbg_absmax[3]{0, 0, 0}; // largest |change|
  std::vector<long> dbg_field_entries; // per field, all kinds
  long dbg_pcalls{0}, dbg_ptests{0};
  BoutReal dbg_lin_max{0}, dbg_rep_max{0}, dbg_stale_max{0}, dbg_stale_sum{0};
  std::unique_ptr<std::ofstream> debug_file;
  void debugStateChange(N_Vector u, int kind);
  void writeDebugRow(BoutReal t);
  int numFields() const;
  std::string fieldName(int i) const;
public:
  int jtimesScaled(N_Vector v, N_Vector Jv, BoutReal t, N_Vector y, N_Vector fy,
                   N_Vector tmp);
private:
  std::unique_ptr<std::ofstream> step_trace_file;
  /// Trace each PETSc preconditioner setup and check each coloured Jacobian,
  /// on stderr
  bool petsc_check;
  /// Factor on the check's vectors v; 1 is CVODE's weighted size 1
  BoutReal petsc_check_scale;
  /// At the first fresh coloured Jacobian, difference every column alone and
  /// save the responses outside the colouring's pattern; see petscDenseProbe
  bool petsc_dense_probe;
  bool petsc_dense_probe_done{false};

  // Diagnostics from CVODE
  int nsteps{0};
  int nfevals{0};
  int nniters{0};
  int npevals{0};
  int nliters{0};
  BoutReal last_step{0.0};
  int last_order{0};
  int num_fails{0};
  int nonlin_fails{0};
  int stab_lims{0};

  bool cvode_initialised{false};

  template <class FieldType>
  std::vector<BoutReal> create_constraints(const std::vector<VarStr<FieldType>>& fields);

  SundialsNVectorInterface nvector_backend() {
    return SundialsNVectorInterface(*this, suncontext, nvector_type);
  }

  /// SPGMR solver structure
  SUNLinearSolver sun_solver{nullptr};
  /// Solver for functional iterations for Adams-Moulton
  SUNNonlinearSolver nonlinear_solver{nullptr};
  /// Context for SUNDIALS memory allocations
  sundials::Context suncontext;

#if BOUT_HAS_PETSC
  // PETSc-coloring-based preconditioning and Jacobian diagnostics for CVODE
  std::unique_ptr<PetscLib> petsc_lib;
  PetscPreconditioner petsc_preconditioner;
  KSP petsc_ksp{nullptr};
  Vec petsc_r{nullptr};
  Vec petsc_z{nullptr};
  Vec petsc_x{nullptr};
  Vec petsc_f{nullptr};
  PetscInt petsc_global_N{0};
  BoutReal petsc_gamma{0.0};
  BoutReal petsc_t{0.0};
  /// Copy of the last finite-difference I - gamma J and its gamma, which
  /// ``petscPSetup`` rescales while CVODE judges the Jacobian still good
  Mat petsc_jac_computed{nullptr};
  BoutReal petsc_jac_gamma{0.0};
  std::vector<BoutReal> petsc_rhs_tmp;
  // Arguments of the current petscPSolve, for the user preconditioner shell
  BoutReal petsc_shell_t{0.0};
  BoutReal petsc_shell_gamma{0.0};
  BoutReal petsc_shell_delta{0.0};
  BoutReal* petsc_shell_y{nullptr};
  /// The shell's output is multiplied by this; empty means all rows kept
  std::vector<BoutReal> petsc_shell_mask;
  /// solver:cvode_petsc_block_fields: the local rows outside those fields,
  /// and the copy of the coloured matrix the preconditioners are built from;
  /// unused while ``petsc_block_mask`` is false
  std::vector<PetscInt> petsc_block_rows_out;
  bool petsc_block_mask{false};
  Mat petsc_jac_block{nullptr};
  /// For solver:cvode_petsc_check: each local row's field, the fields' names,
  /// and the failed preconditioner solves printed so far
  std::vector<int> petsc_check_field;
  std::vector<std::string> petsc_check_names;
  int petsc_check_failures{0};
  /// solver:cvode_petsc_mf_residual: the composite's operator (Amat) is
  /// ``petsc_mf_matrix``, a MatShell, rather than the coloured matrix
  bool petsc_mf_residual{false};
  Mat petsc_mf_matrix{nullptr};
  N_Vector petsc_mf_weights{nullptr}; ///< CVODE's error weights
  std::vector<BoutReal> petsc_mf_f;   ///< rhs at y
  std::vector<BoutReal> petsc_mf_yv;  ///< y + sigma v
  std::vector<BoutReal> petsc_mf_fv;  ///< rhs at y + sigma v
#endif
};

#endif // BOUT_HAS_CVODE
#endif // BOUT_SUNDIAL_SOLVER_H
