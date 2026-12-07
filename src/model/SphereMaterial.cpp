// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#include "SphereMaterial.h"

#include <cmath>
#include <stdexcept>

SphereMaterial::SphereMaterial(
    const std::vector<std::pair<std::string, InputParameter>>& props)
    : ParameterHolder(props) {}

std::unique_ptr<SphereMaterial> SphereMaterial::create(
    const std::string& type_str) {
  if (type_str == "mooney_rivlin") {
    return std::make_unique<MooneyRivlinMaterial>();
  }
  if (type_str == "exponential") {
    return std::make_unique<ExponentialMaterial>();
  }
  if (type_str == "titin_collagen") {
    return std::make_unique<TitinCollagenMaterial>();
  }
  throw std::runtime_error("Unknown material type '" + type_str +
                           "'. Must be one of: mooney_rivlin, exponential, titin_collagen");
}

SphericalStressResult MooneyRivlinMaterial::compute(double radius,
                                                    double radius0) const {
  const double W1 = params_.at("W1");
  const double W2 = params_.at("W2");

  SphericalStressResult res;
  res.C_val = 2 *
              (2 * pow(radius + radius0, 5) *
               (-pow(radius0, 6) + pow(radius + radius0, 6)) *
               (W1 * pow(radius0, 2) + W2 * pow(radius + radius0, 2))) /
              (pow(radius0, 2) * pow(radius + radius0, 11));

  res.dC_dy_radius = 24 * W1 * pow(radius0, 6) / pow(radius + radius0, 7) +
                     8 * W2 * radius / pow(radius0, 2) +
                     16 * W2 * pow(radius0, 4) / pow(radius + radius0, 5) +
                     8 * W2 / radius0;

  return res;
}

SphericalStressResult ExponentialMaterial::compute(double radius,
                                                   double radius0) const {
  const double C0 = params_.at("C0");
  const double C1 = params_.at("C1");
  const double C2 = params_.at("C2");
  const double C3 = params_.at("C3");

  // S2, S6: differences of the deformed/reference radius raised to the
  // matching power. A: the I1,iso-like bracket driving the C0/C1 term.
  const double S2 = pow(radius + radius0, 2) - pow(radius0, 2);
  const double S6 = pow(radius + radius0, 6) - pow(radius0, 6);
  const double A = pow(radius0, 6) -
                   3 * pow(radius0, 2) * pow(radius + radius0, 4) +
                   2 * pow(radius + radius0, 6);

  // Each exponential is evaluated identically several times in the
  // unexpanded expression, so it is computed once here.
  const double E1 =
      exp(C1 * A * A / (pow(radius0, 4) * pow(radius + radius0, 8)));
  const double E2 = exp(C3 * S2 * S2 / pow(radius0, 4));

  SphericalStressResult res;
  res.C_val = 2 *
              (4 * C0 * C1 * (radius + radius0) * S6 * A * E1 +
               2 * C2 * C3 * pow(radius + radius0, 11) * S2 * E2) /
              (pow(radius0, 2) * pow(radius + radius0, 11));

  res.dC_dy_radius =
      2 *
      (-32 * C0 * pow(C1, 2) * S6 * (A * A) *
           (A - 3 * pow(radius + radius0, 4) * S2) * E1 +
       8 * C2 * pow(C3, 2) * pow(radius + radius0, 20) * (S2 * S2) * E2 +
       2 * pow(radius0, 4) * pow(radius + radius0, 8) *
           (12 * C0 * C1 * pow(radius + radius0, 6) * A * E1 +
            24 * C0 * C1 * pow(radius + radius0, 4) * S2 * S6 * E1 +
            2 * C0 * C1 * S6 * A * E1 +
            2 * C2 * C3 * pow(radius + radius0, 12) * E2 +
            11 * C2 * C3 * pow(radius + radius0, 10) * S2 * E2) +
       11 * pow(radius0, 4) * pow(radius + radius0, 7) *
           (-4 * C0 * C1 * (radius + radius0) * S6 * A * E1 -
            2 * C2 * C3 * pow(radius + radius0, 11) * S2 * E2)) /
      (pow(radius0, 6) * pow(radius + radius0, 19));

  return res;
}

void TitinCollagenMaterial::finalize() {
  if (params_.at("SL0") <= 0.0) {
    throw std::runtime_error("titin_collagen material: SL0 must be positive");
  }
  for (const char* name : {"k_titin", "b_titin", "k_collagen", "b_collagen"}) {
    if (params_.at(name) < 0.0) {
      throw std::runtime_error(std::string("titin_collagen material: ") +
                               name + " must not be negative");
    }
  }
}

TitinCollagenMaterial::Nominal TitinCollagenMaterial::titin(double SL) const {
  const double k = params_.at("k_titin");
  const double b = params_.at("b_titin");
  const double x = SL - params_.at("SL_titin");
  if (x >= 0.0) {
    const double e = exp(b * x);
    return {k * (e - 1.0), k * b * e};
  }
  // linear restoring force below slack length, C1-continuous at x = 0
  return {k * b * x, k * b};
}

TitinCollagenMaterial::Nominal TitinCollagenMaterial::collagen(
    double SL) const {
  const double k = params_.at("k_collagen");
  const double b = params_.at("b_collagen");
  const double x = SL - params_.at("SL_collagen");
  if (x <= 0.0) {
    return {0.0, 0.0};  // collagen fibers are slack and carry no compression
  }
  const double e = exp(b * x);
  return {k * (e - 1.0 - b * x), k * b * (e - 1.0)};
}

SphericalStressResult TitinCollagenMaterial::compute(double radius,
                                                     double radius0) const {
  const double SL0 = params_.at("SL0");
  const double lam = 1.0 + radius / radius0;
  const double SL = SL0 * lam;

  const Nominal t = titin(SL);
  const Nominal c = collagen(SL);
  const double P = t.P + c.P;
  const double dP_dlam = (t.dP_dSL + c.dP_dSL) * SL0;

  SphericalStressResult res;
  res.C_val = P / lam;
  res.dC_dy_radius = (dP_dlam / lam - P / (lam * lam)) / radius0;
  return res;
}

std::vector<double> TitinCollagenMaterial::compute_outputs(
    double radius, double radius0) const {
  const double lam = 1.0 + radius / radius0;
  const double SL = params_.at("SL0") * lam;
  return {SL, titin(SL).P / lam, collagen(SL).P / lam};
}
