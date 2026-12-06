// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#include "ChamberTriSeg.h"

#include <stdexcept>
#include <string>

#include "Model.h"

void ChamberTriSeg::setup_dofs(DOFHandler& dofhandler) {
  if (inlet_nodes.size() != 2 || outlet_nodes.size() != 2) {
    throw std::runtime_error(
        "ChamberTriSeg " + get_name() +
        ": needs two inlets and two outlets (left ventricle first)");
  }
  if (!material_) {
    throw std::runtime_error("ChamberTriSeg " + get_name() +
                             ": a material is required");
  }
  for (int i = 0; i < 6; i++) {
    if (!(model->get_parameter_value(global_param_ids[i]) > 0.0)) {
      throw std::runtime_error("ChamberTriSeg " + get_name() +
                               ": wall volumes and reference areas must be "
                               "positive");
    }
  }
  for (int i : {Am_dead_LW, Am_dead_RW}) {
    if (!(model->get_parameter_value(global_param_ids[i]) >= 0.0)) {
      throw std::runtime_error("ChamberTriSeg " + get_name() +
                               ": non-contractile areas must not be negative");
    }
  }
  // mass (2), pressure equality (2), junction (2), cavity pressure (2)
  Block::setup_dofs_(dofhandler, 8, {"volume_lv", "volume_rv", "vm_sw", "y_m"});
}

void ChamberTriSeg::update_constant(SparseSystem& system,
                                    std::vector<double>& parameters) {
  (void)parameters;
  auto F = [&](int e, int v, double val) {
    system.F.coeffRef(global_eqn_ids[e], global_var_ids[v]) = val;
  };
  // Qin - Qout - dV/dt = 0 for the left (0) and right (1) ventricle
  F(0, 1, 1.0);
  F(0, 5, -1.0);
  system.E.coeffRef(global_eqn_ids[0], global_var_ids[i_vlv]) = -1.0;
  F(1, 3, 1.0);
  F(1, 7, -1.0);
  system.E.coeffRef(global_eqn_ids[1], global_var_ids[i_vrv]) = -1.0;
  // Pin - Pout = 0
  F(2, 0, 1.0);
  F(2, 4, -1.0);
  F(3, 2, 1.0);
  F(3, 6, -1.0);
  // P_LV + p_LW = 0, P_RV - p_RW = 0 (nonlinear parts below)
  F(6, 0, 1.0);
  F(7, 2, 1.0);
}

void ChamberTriSeg::update_solution(
    SparseSystem& system, std::vector<double>& parameters,
    const Eigen::Matrix<double, Eigen::Dynamic, 1>& y,
    const Eigen::Matrix<double, Eigen::Dynamic, 1>& dy) {
  (void)dy;
  using circadapt::Dual;
  auto par = [&](int i) { return parameters[global_param_ids[i]]; };
  const double vw_l = par(Vw_LW), vw_s = par(Vw_SW), vw_r = par(Vw_RW);
  const double V_l = y[global_var_ids[i_vlv]];
  const double V_r = y[global_var_ids[i_vrv]];
  const double vms = y[global_var_ids[i_vms]];
  const double ym = y[global_var_ids[i_ym]];

  // Each wall is differentiated with respect to (its midwall volume, y_m)
  const Dual Y(ym, 0.0, 1.0);
  const double vml = vms - V_l - 0.5 * (vw_l + vw_s);
  const double vmr = vms + V_r + 0.5 * (vw_r + vw_s);
  const circadapt::Segment L =
      circadapt::cap(*material_, Dual(vml, 1.0, 0.0), Y, vw_l, par(Am_ref_LW),
                     par(Am_dead_LW));
  const circadapt::Segment S =
      circadapt::cap(*material_, Dual(vms, 1.0, 0.0), Y, vw_s, par(Am_ref_SW));
  const circadapt::Segment R =
      circadapt::cap(*material_, Dual(vmr, 1.0, 0.0), Y, vw_r, par(Am_ref_RW),
                     par(Am_dead_RW));

  // d(Vm_LW)/d(V_lv) = -1, d(Vm_RW)/d(V_rv) = 1, d(Vm_w)/d(Vm_sw) = 1
  auto set = [&](int e, const Dual& l, const Dual& s, const Dual& r) {
    const int row = global_eqn_ids[e];
    system.C.coeffRef(row) = l.v + s.v + r.v;
    system.dC_dy.coeffRef(row, global_var_ids[i_vlv]) = -l.d[0];
    system.dC_dy.coeffRef(row, global_var_ids[i_vrv]) = r.d[0];
    system.dC_dy.coeffRef(row, global_var_ids[i_vms]) =
        l.d[0] + s.d[0] + r.d[0];
    system.dC_dy.coeffRef(row, global_var_ids[i_ym]) = l.d[1] + s.d[1] + r.d[1];
  };
  // Junction equilibrium, axial and radial (scaled by 2 / y_m to pressures)
  set(4, L.p, S.p, R.p);
  set(5, L.ty, S.ty, R.ty);

  // P_LV + p_LW = 0
  {
    const int row = global_eqn_ids[6];
    system.C.coeffRef(row) = L.p.v;
    system.dC_dy.coeffRef(row, global_var_ids[i_vlv]) = -L.p.d[0];
    system.dC_dy.coeffRef(row, global_var_ids[i_vms]) = L.p.d[0];
    system.dC_dy.coeffRef(row, global_var_ids[i_ym]) = L.p.d[1];
  }
  // P_RV - p_RW = 0
  {
    const int row = global_eqn_ids[7];
    system.C.coeffRef(row) = -R.p.v;
    system.dC_dy.coeffRef(row, global_var_ids[i_vrv]) = -R.p.d[0];
    system.dC_dy.coeffRef(row, global_var_ids[i_vms]) = -R.p.d[0];
    system.dC_dy.coeffRef(row, global_var_ids[i_ym]) = -R.p.d[1];
  }
}
