// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#include "Material.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>

Material::Material(
    const std::vector<std::pair<std::string, InputParameter>>& props)
    : ParameterHolder(props) {}

std::unique_ptr<Material> Material::create(const std::string& type_str) {
  if (type_str == "mooney_rivlin") {
    return std::make_unique<MooneyRivlinMaterial>();
  }
  if (type_str == "exponential") {
    return std::make_unique<ExponentialMaterial>();
  }
  if (type_str == "mooney_rivlin_exponential") {
    return std::make_unique<MooneyRivlinExponentialMaterial>();
  }
  if (type_str == "holzapfel_ogden") {
    return std::make_unique<HolzapfelOgdenMaterial>();
  }
  if (type_str == "guccione") {
    return std::make_unique<GuccioneMaterial>();
  }
  throw std::runtime_error("Unknown material type '" + type_str +
                           "'. Must be one of: mooney_rivlin, exponential, "
                           "mooney_rivlin_exponential, holzapfel_ogden, guccione");
}

double MooneyRivlinExponentialMaterial::get(const std::string& name) const {
  const auto it = params_.find(name);
  return it == params_.end() ? 0.0 : it->second;
}

Material::Mat3 MooneyRivlinExponentialMaterial::stress(const Mat3& C, double J,
                                                       const Vec3& f) const {
  return stress_derivatives(C, J, f, 0, nullptr, nullptr, nullptr);
}

Material::Mat3 MooneyRivlinExponentialMaterial::stress_derivatives(
    const Mat3& C, double J, const Vec3& f, int n, const Mat3* dC,
    const double* dJ, Mat3* dS) const {
  const double W1 = get("W1"), W2 = get("W2"), C0 = get("C0"), C1 = get("C1"),
               C2 = get("C2"), C3 = get("C3");
  const Mat3 I = Mat3::Identity();
  const Mat3 M = f * f.transpose();
  const Mat3 Cinv = C.inverse();
  const double I1 = C.trace();
  const double I2 = 0.5 * (I1 * I1 - (C.array() * C.array()).sum());
  const double I4 = f.dot(C * f);
  const double Jm23 = std::pow(J, -2.0 / 3.0);
  const double Jm43 = Jm23 * Jm23;

  // Derivatives of the isochoric invariants with respect to C
  const Mat3 dI1b = Jm23 * (I - (I1 / 3.0) * Cinv);
  const Mat3 dI2b = Jm43 * (I1 * I - C - (2.0 / 3.0) * I2 * Cinv);
  const Mat3 dI4b = Jm23 * (M - (I4 / 3.0) * Cinv);

  // Gradient and Hessian of W in the isochoric invariants
  // (scripts/chamber_tangents.py material). The exponents are capped so that
  // non-physical trial states stay finite; above the cap the exponential is
  // constant.
  const double x1 = Jm23 * I1 - 3.0, x4 = Jm23 * I4 - 1.0;
  const double a1 = C1 * x1 * x1, a4 = C3 * x4 * x4;
  const double e1 = std::exp(std::min(a1, 300.0));
  const double e4 = std::exp(std::min(a4, 300.0));
  const double w1 = W1 + 2.0 * C0 * C1 * x1 * e1;
  const double w2 = W2;
  const double w4 = 2.0 * C2 * C3 * x4 * e4;
  const double h11 = 2.0 * C0 * C1 * e1 * (a1 < 300.0 ? 1.0 + 2.0 * a1 : 1.0);
  const double h44 = 2.0 * C2 * C3 * e4 * (a4 < 300.0 ? 1.0 + 2.0 * a4 : 1.0);

  for (int k = 0; k < n; k++) {
    const Mat3& D = dC[k];
    const double dI1 = D.trace();
    const double dI2 = I1 * dI1 - (C.array() * D.array()).sum();
    const double dI4 = f.dot(D * f);
    const double dJm23 = -(2.0 / 3.0) * Jm23 / J * dJ[k];
    const double dJm43 = 2.0 * Jm23 * dJm23;
    const Mat3 dCinv = -Cinv * D * Cinv;
    // directional derivatives of the invariants and of dI/dC
    const double dx1 = dJm23 * I1 + Jm23 * dI1;
    const double dx4 = dJm23 * I4 + Jm23 * dI4;
    const Mat3 ddI1b = dJm23 * (I - (I1 / 3.0) * Cinv) +
                       Jm23 * (-(dI1 / 3.0) * Cinv - (I1 / 3.0) * dCinv);
    const Mat3 ddI2b =
        dJm43 * (I1 * I - C - (2.0 / 3.0) * I2 * Cinv) +
        Jm43 * (dI1 * I - D - (2.0 / 3.0) * (dI2 * Cinv + I2 * dCinv));
    const Mat3 ddI4b = dJm23 * (M - (I4 / 3.0) * Cinv) +
                       Jm23 * (-(dI4 / 3.0) * Cinv - (I4 / 3.0) * dCinv);
    dS[k] = 2.0 * (h11 * dx1 * dI1b + w1 * ddI1b + w2 * ddI2b +
                   h44 * dx4 * dI4b + w4 * ddI4b);
  }
  return 2.0 * (w1 * dI1b + w2 * dI2b + w4 * dI4b);
}

// --- Holzapfel-Ogden ---------------------------------------------------------

namespace {

/// Value, first and second derivative of the switched exponential term
/// a/(2b) chi(x) (exp(b x^2) - 1), chi = 1/(1 + exp(-k x)), of a fiber or
/// sheet family at x = I4 - 1 (zero for a = 0).
struct SwitchedTerm {
  double w = 0.0;  ///< dW/dx
  double h = 0.0;  ///< d2W/dx2
};

SwitchedTerm switched_term(double a, double b, double k, double x) {
  SwitchedTerm t;
  if (a == 0.0) return t;
  const double arg = b * x * x;
  const bool capped = arg >= 300.0;
  const double E = std::exp(std::min(arg, 300.0));
  const double Em1 = capped ? E - 1.0 : std::expm1(arg);
  const double chi = 1.0 / (1.0 + std::exp(-k * x));
  const double dchi = k * chi * (1.0 - chi);
  const double ddchi = k * dchi * (1.0 - 2.0 * chi);
  const double c = a / (2.0 * b);
  // above the cap the exponential is constant in x
  const double dE = capped ? 0.0 : 2.0 * b * x * E;
  const double ddE = capped ? 0.0 : 2.0 * b * E * (1.0 + 2.0 * arg);
  t.w = c * (dchi * Em1 + chi * dE);
  t.h = c * (ddchi * Em1 + 2.0 * dchi * dE + chi * ddE);
  return t;
}

}  // namespace

double HolzapfelOgdenMaterial::get(const std::string& name) const {
  const auto it = params_.find(name);
  return it == params_.end() ? 0.0 : it->second;
}

void HolzapfelOgdenMaterial::finalize() {
  for (const auto& [a, b] : {std::pair<const char*, const char*>{"a4f", "b4f"},
                             {"a4s", "b4s"},
                             {"afs", "bfs"}}) {
    if (get(a) != 0.0 && !(get(b) > 0.0)) {
      throw std::runtime_error(std::string("holzapfel_ogden material: ") + b +
                               " must be positive when " + a + " is not 0");
    }
  }
  if (get("b") < 0.0) {
    throw std::runtime_error("holzapfel_ogden material: b must not be negative");
  }
}

Material::Mat3 HolzapfelOgdenMaterial::stress(const Mat3& C, double J,
                                              const Vec3& f) const {
  return stress_derivatives(C, J, f, 0, nullptr, nullptr, nullptr);
}

Material::Mat3 HolzapfelOgdenMaterial::stress_derivatives(
    const Mat3& C, double J, const Vec3& f, int n, const Mat3* dC,
    const double* dJ, Mat3* dS) const {
  const double a = get("a"), b = get("b"), a4f = get("a4f"), b4f = get("b4f"),
               a4s = get("a4s"), b4s = get("b4s"), afs = get("afs"),
               bfs = get("bfs"), k = get("k");
  const Vec3 s(1.0, 0.0, 0.0);  // sheet direction: the wall normal e_R
  const Mat3 I = Mat3::Identity();
  const Mat3 Mf = f * f.transpose();
  const Mat3 Ms = s * s.transpose();
  const Mat3 Mfs = 0.5 * (f * s.transpose() + s * f.transpose());
  const Mat3 Cinv = C.inverse();
  const double I1 = C.trace();
  const double I4f = f.dot(C * f);
  const double I4s = s.dot(C * s);
  const double I8 = f.dot(C * s);
  const double Jm23 = std::pow(J, -2.0 / 3.0);

  // derivatives of the isochoric invariants with respect to C
  const Mat3 dI1b = Jm23 * (I - (I1 / 3.0) * Cinv);
  const Mat3 dI4fb = Jm23 * (Mf - (I4f / 3.0) * Cinv);
  const Mat3 dI4sb = Jm23 * (Ms - (I4s / 3.0) * Cinv);
  const Mat3 dI8b = Jm23 * (Mfs - (I8 / 3.0) * Cinv);

  // gradient and (diagonal) Hessian of W in the isochoric invariants
  const double x1 = Jm23 * I1 - 3.0;
  const double x4f = Jm23 * I4f - 1.0, x4s = Jm23 * I4s - 1.0;
  const double x8 = Jm23 * I8;
  const double e1 = std::exp(std::min(b * x1, 300.0));
  const double w1 = 0.5 * a * e1;
  const double h11 = (b * x1 < 300.0) ? 0.5 * a * b * e1 : 0.0;
  const SwitchedTerm tf = switched_term(a4f, b4f, k, x4f);
  const SwitchedTerm ts = switched_term(a4s, b4s, k, x4s);
  double w8 = 0.0, h88 = 0.0;
  if (afs != 0.0) {
    const double arg = bfs * x8 * x8;
    const double e8 = std::exp(std::min(arg, 300.0));
    w8 = afs * x8 * e8;
    h88 = afs * e8 * (arg < 300.0 ? 1.0 + 2.0 * arg : 1.0);
  }

  for (int q = 0; q < n; q++) {
    const Mat3& D = dC[q];
    const double dJm23 = -(2.0 / 3.0) * Jm23 / J * dJ[q];
    const Mat3 dCinv = -Cinv * D * Cinv;
    // directional derivative of an invariant x = J^{-2/3} A:C (and of its
    // gradient J^{-2/3}(A - (A:C)/3 C^{-1})) for the structural tensor A
    auto dx = [&](double IA, double dIA) { return dJm23 * IA + Jm23 * dIA; };
    auto dgrad = [&](const Mat3& A, double IA, double dIA) -> Mat3 {
      return dJm23 * (A - (IA / 3.0) * Cinv) +
             Jm23 * (-(dIA / 3.0) * Cinv - (IA / 3.0) * dCinv);
    };
    const double dI1 = D.trace();
    const double dI4f = f.dot(D * f);
    const double dI4s = s.dot(D * s);
    const double dI8 = f.dot(D * s);
    dS[q] = 2.0 * (h11 * dx(I1, dI1) * dI1b + w1 * dgrad(I, I1, dI1) +
                   tf.h * dx(I4f, dI4f) * dI4fb + tf.w * dgrad(Mf, I4f, dI4f) +
                   ts.h * dx(I4s, dI4s) * dI4sb + ts.w * dgrad(Ms, I4s, dI4s) +
                   h88 * dx(I8, dI8) * dI8b + w8 * dgrad(Mfs, I8, dI8));
  }
  return 2.0 * (w1 * dI1b + tf.w * dI4fb + ts.w * dI4sb + w8 * dI8b);
}

void GuccioneMaterial::finalize() {
  if (!(params_.at("c") > 0.0)) {
    throw std::runtime_error("guccione material: c must be positive");
  }
  for (const char* b : {"bf", "bt", "bfs"}) {
    if (params_.at(b) < 0.0) {
      throw std::runtime_error(std::string("guccione material: ") + b +
                               " must not be negative");
    }
  }
}

Material::Mat3 GuccioneMaterial::stress(const Mat3& C, double J,
                                        const Vec3& f) const {
  return stress_derivatives(C, J, f, 0, nullptr, nullptr, nullptr);
}

Material::Mat3 GuccioneMaterial::stress_derivatives(
    const Mat3& C, double J, const Vec3& f, int n, const Mat3* dC,
    const double* dJ, Mat3* dS) const {
  (void)J;
  (void)dJ;
  const double c = params_.at("c"), bf = params_.at("bf"),
               bt = params_.at("bt"), bfs = params_.at("bfs");
  const Mat3 E = 0.5 * (C - Mat3::Identity());
  const Mat3 F = f * f.transpose();
  const Vec3 Ef = E * f;
  const double Eff = f.dot(Ef);
  const double Ef2 = Ef.squaredNorm();
  const double EE = (E.array() * E.array()).sum();
  const Mat3 G = Ef * f.transpose() + f * Ef.transpose();
  const double Q = bf * Eff * Eff + bt * (EE - 2.0 * Ef2 + Eff * Eff) +
                   2.0 * bfs * (Ef2 - Eff * Eff);
  const double eQ = c * std::exp(std::min(Q, 300.0));
  const double cF = bf + bt - 2.0 * bfs, cG = bfs - bt;
  const Mat3 T = cF * Eff * F + bt * E + cG * G;
  for (int k = 0; k < n; k++) {
    const Mat3 dE = 0.5 * dC[k];
    const Vec3 dEf = dE * f;
    const double dEff = f.dot(dEf);
    // dQ = dQ/dE : dE with dQ/dE = 2 T
    const double dQ = 2.0 * (T.array() * dE.array()).sum();
    const Mat3 dT = cF * dEff * F + bt * dE +
                    cG * (dEf * f.transpose() + f * dEf.transpose());
    dS[k] = eQ * (dQ * T + dT);
  }
  return eQ * T;
}
