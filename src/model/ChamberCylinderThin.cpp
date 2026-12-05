// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#include "ChamberCylinderThin.h"

#include <algorithm>
#include <cmath>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

#include "Model.h"

namespace {

using Eigen::Matrix3d;
using Eigen::Vector3d;

/// Double contraction A:B.
inline double contract(const Matrix3d& A, const Matrix3d& B) {
  return (A.array() * B.array()).sum();
}

/// Kinematics of the incompressible membrane in (rho, eps).
struct Kinematics {
  double lt, lz, lr;          ///< hoop, axial and radial (thickness) stretch
  Matrix3d C;                 ///< diag(lr^2, lt^2, lz^2)
  Matrix3d A[2];              ///< dE/drho, dE/deps
  Matrix3d B[2][2];           ///< d2E/dq dp
};

Kinematics compute_kinematics(double rho, double eps, double Ri) {
  Kinematics k;
  k.lt = 1.0 + rho / Ri;
  k.lz = 1.0 + eps;
  k.lr = 1.0 / (k.lt * k.lz);
  const double lr2 = k.lr * k.lr;
  k.C = Vector3d(lr2, k.lt * k.lt, k.lz * k.lz).asDiagonal();
  k.A[0] = Vector3d(-lr2 / (k.lt * Ri), k.lt / Ri, 0.0).asDiagonal();
  k.A[1] = Vector3d(-lr2 / k.lz, 0.0, k.lz).asDiagonal();
  k.B[0][0] = Vector3d(3.0 * lr2 / (k.lt * k.lt * Ri * Ri), 1.0 / (Ri * Ri),
                       0.0)
                  .asDiagonal();
  k.B[0][1] = Vector3d(2.0 * lr2 / (k.lt * k.lz * Ri), 0.0, 0.0).asDiagonal();
  k.B[1][0] = k.B[0][1];
  k.B[1][1] = Vector3d(3.0 * lr2 / (k.lz * k.lz), 0.0, 1.0).asDiagonal();
  return k;
}

}  // namespace

void ChamberCylinderThin::setup_dofs(DOFHandler& dofhandler) {
  check_inputs();

  const double a_endo =
      model->get_parameter_value(global_param_ids[ParamId::alpha_endo]) * M_PI /
      180.0;
  const double a_epi =
      model->get_parameter_value(global_param_ids[ParamId::alpha_epi]) * M_PI /
      180.0;
  const int n_ele = std::max(1, (int)std::lround(model->get_parameter_value(
                                    global_param_ids[ParamId::num_elements])));
  n_law = active_stress_->num_states();

  // Composite three-point Gauss rule in the wall coordinate xi in [0, 1],
  // alpha(xi) = alpha_endo + (alpha_epi - alpha_endo) xi; weights sum to 1
  const double gp[3] = {-std::sqrt(3.0 / 5.0), 0.0, std::sqrt(3.0 / 5.0)};
  const double gw[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  const double h = 1.0 / n_ele;
  layers.clear();
  for (int e = 0; e < n_ele; e++) {
    for (int q = 0; q < 3; q++) {
      const double xi = (e + 0.5) * h + 0.5 * h * gp[q];
      layers.push_back({a_endo + (a_epi - a_endo) * xi, 0.5 * h * gw[q]});
    }
  }
  n_layer = (int)layers.size();

  std::list<std::string> int_names = {"radius", "eps"};
  const std::vector<std::string> law_states = active_stress_->state_names();
  for (int k = 0; k < n_layer; k++) {
    for (const auto& name : law_states)
      int_names.push_back(name + "_" + std::to_string(k));
  }
  int_names.push_back("volume");
  int_names.push_back("velo");
  int_names.push_back("velo_eps");

  // two wall equations + active laws + volume + mass + pressure + 2 velocities
  n_eqn = 2 + n_active_var() + 5;
  Block::setup_dofs_(dofhandler, n_eqn, int_names);

  num_triplets.F = 9;
  num_triplets.E = 4;
  num_triplets.D = 16 + 2 * n_active_var() +
                   n_active_var() * (n_law + 2) + 4;
}

void ChamberCylinderThin::update_constant(SparseSystem& system,
                                          std::vector<double>& parameters) {
  const double Ri_ = parameters[global_param_ids[ParamId::Ri]];
  const double t0 = parameters[global_param_ids[ParamId::thick0]];
  const double L = parameters[global_param_ids[ParamId::length]];
  const double dens = parameters[global_param_ids[ParamId::density]];
  const double mass = dens * 2.0 * M_PI * Ri_ * t0 * L;

  // Inertia of the radial and the axial motion of the wall
  system.E.coeffRef(global_eqn_ids[e_rho()], global_var_ids[i_velo()]) = mass;
  system.E.coeffRef(global_eqn_ids[e_eps()], global_var_ids[i_velo_eps()]) =
      mass * L * L / 12.0;

  // Cavity volume V - pi r^2 L lz = 0 (linear part)
  system.F.coeffRef(global_eqn_ids[e_volume()], global_var_ids[i_vol()]) = 1.0;

  // Mass conservation Qin - Qout - Vdot = 0 (Vdot in update_solution)
  system.F.coeffRef(global_eqn_ids[e_mass()], global_var_ids[1]) = 1.0;
  system.F.coeffRef(global_eqn_ids[e_mass()], global_var_ids[3]) = -1.0;

  // Pressure equality Pin - Pout = 0
  system.F.coeffRef(global_eqn_ids[e_pressure()], global_var_ids[0]) = 1.0;
  system.F.coeffRef(global_eqn_ids[e_pressure()], global_var_ids[2]) = -1.0;

  // Velocity companions v - d(rho)/dt = 0, w - d(eps)/dt = 0
  system.F.coeffRef(global_eqn_ids[e_velo()], global_var_ids[i_velo()]) = 1.0;
  system.E.coeffRef(global_eqn_ids[e_velo()], global_var_ids[i_rho()]) = -1.0;
  system.F.coeffRef(global_eqn_ids[e_velo_eps()],
                    global_var_ids[i_velo_eps()]) = 1.0;
  system.E.coeffRef(global_eqn_ids[e_velo_eps()], global_var_ids[i_eps()]) =
      -1.0;
}

void ChamberCylinderThin::update_time(SparseSystem& system,
                                      std::vector<double>& parameters) {
  (void)system;
  (void)parameters;
  active_stress_->update_time(activation_function_->compute(model->time));
}

void ChamberCylinderThin::update_solution(
    SparseSystem& system, std::vector<double>& parameters,
    const Eigen::Matrix<double, Eigen::Dynamic, 1>& y,
    const Eigen::Matrix<double, Eigen::Dynamic, 1>& dy) {
  const double Ri_ = parameters[global_param_ids[ParamId::Ri]];
  const double t0 = parameters[global_param_ids[ParamId::thick0]];
  const double L = parameters[global_param_ids[ParamId::length]];
  const double gam = parameters[global_param_ids[ParamId::gamma]];
  const double Vw = 2.0 * M_PI * Ri_ * t0 * L;

  auto Y = [&](int lv) { return y[global_var_ids[lv]]; };
  auto Yd = [&](int lv) { return dy[global_var_ids[lv]]; };

  const double rho = Y(i_rho()), eps = Y(i_eps());
  const double v = Y(i_velo()), w = Y(i_velo_eps());
  const double Pin = Y(0);
  const Kinematics k = compute_kinematics(rho, eps, Ri_);

  // Viscous stress gamma Edot and its derivatives
  const Matrix3d Edot = k.A[0] * v + k.A[1] * w;

  // Layer averages of the stress and of its derivatives along dC = 2 A_p
  Matrix3d S = gam * Edot;
  Matrix3d dS[2] = {Matrix3d::Zero(), Matrix3d::Zero()};
  const Matrix3d dC[2] = {2.0 * k.A[0], 2.0 * k.A[1]};
  const double dJ[2] = {0.0, 0.0};
  std::vector<double> a(n_law), ad(n_law);
  for (int l = 0; l < n_layer; l++) {
    const Layer& ly = layers[l];
    const double ca = std::cos(ly.alpha), sa = std::sin(ly.alpha);
    const Vector3d f(0.0, ca, sa);
    const Matrix3d M = f * f.transpose();
    Matrix3d dSd[2];
    const Matrix3d Sd =
        material_->stress_derivatives(k.C, 1.0, f, 2, dC, dJ, dSd);
    const double tau = Y(i_law(l, 0));
    S += ly.w * (Sd + tau * M);
    dS[0] += ly.w * dSd[0];
    dS[1] += ly.w * dSd[1];

    // d(wall eq q)/d(tau_l) = Vw w_l M : A_q
    for (int q = 0; q < 2; q++) {
      system.dC_dy.coeffRef(global_eqn_ids[q], global_var_ids[i_law(l, 0)]) =
          Vw * ly.w * contract(M, k.A[q]);
    }

    // Active stress law of this layer at its fiber stretch
    const double lf = std::sqrt(f.dot(k.C * f));
    const double dlf[2] = {k.lt * ca * ca / (Ri_ * lf), k.lz * sa * sa / lf};
    for (int i = 0; i < n_law; i++) {
      a[i] = Y(i_law(l, i));
      ad[i] = Yd(i_law(l, i));
    }
    ActiveStress::Linearization lin;
    active_stress_->linearize(a.data(), ad.data(), lf, lin);
    for (int i = 0; i < n_law; i++) {
      const int erow = global_eqn_ids[e_law(l, i)];
      system.C.coeffRef(erow) = lin.R[i];
      for (int j = 0; j < n_law; j++) {
        system.dC_dy.coeffRef(erow, global_var_ids[i_law(l, j)]) =
            lin.dR_da[i * n_law + j];
        system.dC_dydot.coeffRef(erow, global_var_ids[i_law(l, j)]) =
            lin.dR_dadot[i * n_law + j];
      }
      system.dC_dy.coeffRef(erow, global_var_ids[i_rho()]) =
          lin.dR_dlambda[i] * dlf[0];
      system.dC_dy.coeffRef(erow, global_var_ids[i_eps()]) =
          lin.dR_dlambda[i] * dlf[1];
    }
  }

  // Volume and its derivatives
  const double r = Ri_ + rho;
  const double V = M_PI * r * r * L * k.lz;
  const double dV[2] = {2.0 * M_PI * r * L * k.lz, M_PI * r * r * L};
  const double ddV[2][2] = {{2.0 * M_PI * L * k.lz, 2.0 * M_PI * r * L},
                            {2.0 * M_PI * r * L, 0.0}};
  const int unk[2] = {i_rho(), i_eps()};
  const int vunk[2] = {i_velo(), i_velo_eps()};

  // --- Wall equations: Vw <Sigma> : A_q - P dV/dq (+ inertia, constant) ---
  for (int q = 0; q < 2; q++) {
    const int erow = global_eqn_ids[q];
    system.C.coeffRef(erow) = Vw * contract(S, k.A[q]) - Pin * dV[q];
    for (int p = 0; p < 2; p++) {
      const Matrix3d dvisc = gam * (k.B[0][p] * v + k.B[1][p] * w);
      const double dG = contract(dS[p] + dvisc, k.A[q]) +
                        contract(S, k.B[q][p]);
      system.dC_dy.coeffRef(erow, global_var_ids[unk[p]]) =
          Vw * dG - Pin * ddV[q][p];
      system.dC_dy.coeffRef(erow, global_var_ids[vunk[p]]) =
          Vw * gam * contract(k.A[p], k.A[q]);
    }
    system.dC_dy.coeffRef(erow, global_var_ids[0]) = -dV[q];
  }

  // --- Cavity volume V - pi r^2 L lz = 0 ---
  system.C.coeffRef(global_eqn_ids[e_volume()]) = -V;
  for (int p = 0; p < 2; p++)
    system.dC_dy.coeffRef(global_eqn_ids[e_volume()], global_var_ids[unk[p]]) =
        -dV[p];

  // --- Mass conservation Qin - Qout - (dV/drho v + dV/deps w) = 0 ---
  system.C.coeffRef(global_eqn_ids[e_mass()]) = -(dV[0] * v + dV[1] * w);
  for (int p = 0; p < 2; p++) {
    system.dC_dy.coeffRef(global_eqn_ids[e_mass()], global_var_ids[unk[p]]) =
        -(ddV[0][p] * v + ddV[1][p] * w);
    system.dC_dy.coeffRef(global_eqn_ids[e_mass()], global_var_ids[vunk[p]]) =
        -dV[p];
  }
}

void ChamberCylinderThin::check_inputs() const {
  const std::string where = "ChamberCylinderThin '" + get_name() + "': ";
  auto par = [&](int id) {
    return model->get_parameter_value(global_param_ids[id]);
  };
  if (par(ParamId::Ri) <= 0.0)
    throw std::runtime_error(where + "Ri must be positive.");
  if (par(ParamId::thick0) <= 0.0)
    throw std::runtime_error(where + "thick0 must be positive.");
  if (par(ParamId::length) <= 0.0)
    throw std::runtime_error(where + "length must be positive.");
  if (par(ParamId::density) < 0.0)
    throw std::runtime_error(where + "density must not be negative.");
  if (!material_)
    throw std::runtime_error(
        where + "material not set. Provide a \"material\" JSON block.");
  if (!active_stress_)
    throw std::runtime_error(
        where +
        "active_stress not set. Provide an \"active_stress\" JSON block.");
  if (!activation_function_)
    throw std::runtime_error(where +
                             "activation_function not set. Provide an "
                             "\"activation_function\" JSON block.");
  if (activation_function_->signal_type() !=
      active_stress_->required_signal_type())
    throw std::runtime_error(
        where + "active_stress law requires a " +
        (active_stress_->required_signal_type() == ActivationSignalType::rate
             ? "rate-type (e.g. piecewise_rate)"
             : "normalized (e.g. half_cosine)") +
        " activation function.");
}
