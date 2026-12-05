// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#include "ChamberSphereCircAdapt.h"

#include <stdexcept>
#include <string>

#include "Model.h"

void ChamberSphereCircAdapt::setup_dofs(DOFHandler& dofhandler) {
  if (!material_) {
    throw std::runtime_error("ChamberSphereCircAdapt " + get_name() +
                             ": a material is required");
  }
  const double vw = model->get_parameter_value(global_param_ids[ParamId::Vw]);
  const double am = model->get_parameter_value(global_param_ids[ParamId::Am_ref]);
  if (!(vw > 0.0) || !(am > 0.0)) {
    throw std::runtime_error("ChamberSphereCircAdapt " + get_name() +
                             ": Vw and Am_ref must be positive");
  }
  // mass, pressure equality, wall
  Block::setup_dofs_(dofhandler, 3, {"volume"});
}

void ChamberSphereCircAdapt::update_constant(SparseSystem& system,
                                             std::vector<double>& parameters) {
  (void)parameters;
  // Qin - Qout - dV/dt = 0
  system.F.coeffRef(global_eqn_ids[0], global_var_ids[1]) = 1.0;
  system.F.coeffRef(global_eqn_ids[0], global_var_ids[3]) = -1.0;
  system.E.coeffRef(global_eqn_ids[0], global_var_ids[4]) = -1.0;
  // Pin - Pout = 0
  system.F.coeffRef(global_eqn_ids[1], global_var_ids[0]) = 1.0;
  system.F.coeffRef(global_eqn_ids[1], global_var_ids[2]) = -1.0;
  // Pin - P(V) = 0 (nonlinear part below)
  system.F.coeffRef(global_eqn_ids[2], global_var_ids[0]) = 1.0;
}

void ChamberSphereCircAdapt::update_solution(
    SparseSystem& system, std::vector<double>& parameters,
    const Eigen::Matrix<double, Eigen::Dynamic, 1>& y,
    const Eigen::Matrix<double, Eigen::Dynamic, 1>& dy) {
  (void)dy;
  const double vw = parameters[global_param_ids[ParamId::Vw]];
  const double am = parameters[global_param_ids[ParamId::Am_ref]];
  const double V = y[global_var_ids[4]];
  const circadapt::Dual Vm(V + 0.5 * vw, 1.0, 0.0);
  const circadapt::Segment g = circadapt::sphere(*material_, Vm, vw, am);
  system.C.coeffRef(global_eqn_ids[2]) = -g.p.v;
  system.dC_dy.coeffRef(global_eqn_ids[2], global_var_ids[4]) = -g.p.d[0];
}
