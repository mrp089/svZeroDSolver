// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

/**
 * @file SphereMaterial.h
 * @brief Material models for the ChamberSphere block
 */

#ifndef SVZERODSOLVER_MODEL_SPHEREMATERIAL_HPP_
#define SVZERODSOLVER_MODEL_SPHEREMATERIAL_HPP_

#include <list>
#include <memory>
#include <string>
#include <vector>

#include "Parameter.h"
#include "ParameterHolder.h"

/**
 * @brief Return type for SphereMaterial::compute
 *
 * Bundles the nonlinear residual contribution and its derivatives that
 * appear in the spherical-stress equation of ChamberSphere.
 */
struct SphericalStressResult {
  double C_val;         ///< Residual contribution to C vector
  double dC_dy_radius;  ///< Derivative w.r.t. radius
};

/**
 * @brief Base class for spherical chamber wall materials
 *
 * Subclasses implement the material-specific elastic stress term in the
 * spherical stress equation:
 * \f[
 * -S + \tau + S_\text{sl}(r, r_0) = 0
 * \f]
 */
class SphereMaterial : public ParameterHolder {
 public:
  /**
   * @brief Construct a SphereMaterial
   *
   * @param props Parameter name/spec pairs for this material type
   */
  SphereMaterial(
      const std::vector<std::pair<std::string, InputParameter>>& props);

  /**
   * @brief Compute material stress contributions at the current state
   *
   * @param radius     Radius perturbation \f$r\f$
   * @param radius0    Reference radius \f$r_0\f$
   * @return SphericalStressResult
   */
  virtual SphericalStressResult compute(double radius,
                                        double radius0) const = 0;

  /**
   * @brief Factory: create a material from a type string
   *
   * @param type_str One of: "mooney_rivlin", "exponential"
   * @return Unique pointer to the created material
   */
  static std::unique_ptr<SphereMaterial> create(const std::string& type_str);

  /**
   * @brief Names of this material's post-processing variables
   *
   * Appended to the chamber's post-processing variables after those of its
   * active stress model. None of them appears in a governing equation.
   *
   * @return List of post-processing variable names
   */
  virtual std::list<std::string> extra_output_names() const { return {}; }

  /**
   * @brief Compute this material's post-processing variables
   *
   * @param radius     Radius perturbation \f$r\f$
   * @param radius0    Reference radius \f$r_0\f$
   * @return One value per name in \ref extra_output_names, in that order
   */
  virtual std::vector<double> compute_outputs(double radius,
                                              double radius0) const {
    (void)radius;
    (void)radius0;
    return {};
  }
};

/**
 * @brief Mooney–Rivlin material (reduces to neo-Hookean for W2=0)
 *
 * Implements:
 * \f[
 * f = 4(1 - C^{-3})(W_1 + C W_2)
 * \f]
 *
 * Parameters: `W1`, `W2`
 */
class MooneyRivlinMaterial : public SphereMaterial {
 public:
  MooneyRivlinMaterial()
      : SphereMaterial({{"W1", InputParameter()}, {"W2", InputParameter()}}) {}

  SphericalStressResult compute(double radius, double radius0) const override;
};

/**
 * @brief Exponential material
 *
 * Implements the exponential strain-energy density:
 * \f[
 * W_1(r) = C_0 \exp(C_1 [I_{1,\text{iso}}]^2),\quad
 * W_4(r) = C_2 \exp(C_3 [I_{4,\text{iso}}]^2)
 * \f]
 *
 * Parameters: `C0`, `C1`, `C2`, `C3`
 */
class ExponentialMaterial : public SphereMaterial {
 public:
  ExponentialMaterial()
      : SphereMaterial({{"C0", InputParameter()},
                        {"C1", InputParameter()},
                        {"C2", InputParameter()},
                        {"C3", InputParameter()}}) {}

  SphericalStressResult compute(double radius, double radius0) const override;
};

/**
 * @brief Sarcomere-based passive material with separate titin and collagen
 * contributions
 *
 * The chamber's fiber stretch \f$\lambda = 1 + r/r_0\f$ maps to the
 * sarcomere length \f$SL = SL_0 \lambda\f$. Titin (intracellular, in parallel
 * with the cross-bridges) and collagen (extracellular matrix) each carry a
 * nominal (first Piola-Kirchhoff) fiber stress, i.e. force per reference
 * area:
 * \f[
 * P_t = \begin{cases}
 * k_t \left[\exp(b_t (SL - SL_t)) - 1\right], & SL \geq SL_t \\
 * k_t b_t (SL - SL_t), & SL < SL_t
 * \end{cases}
 * \f]
 * i.e. an exponential spring above the titin slack length \f$SL_t\f$ and a
 * linear restoring (compressive) force below it, and
 * \f[
 * P_c = \begin{cases}
 * k_c \left[\exp(b_c x) - 1 - b_c x\right], & x = SL - SL_c > 0 \\
 * 0, & \text{otherwise}
 * \end{cases}
 * \f]
 * a tension-only collagen network recruited above \f$SL_c\f$. Both laws are
 * continuously differentiable. The elastic term of the spherical stress
 * equation is their second Piola-Kirchhoff sum
 * \f[
 * S_\text{el} = \frac{P_t + P_c}{\lambda},
 * \f]
 * the same stress measure as the chamber's `active_stress` and
 * `passive_stress`.
 *
 * Parameters: `SL0` (sarcomere length at \f$r = 0\f$), `SL_titin`,
 * `k_titin`, `b_titin`, `SL_collagen`, `k_collagen`, `b_collagen` (lengths in
 * the unit of `SL0`, stiffnesses in stress units, exponents in inverse length
 * units)
 *
 * Post-processing variables: `sarcomere_length` \f$SL\f$, `titin_stress`
 * \f$P_t/\lambda\f$, `collagen_stress` \f$P_c/\lambda\f$ (both in the second
 * Piola-Kirchhoff measure, so that `passive_stress` is their sum plus the
 * viscous stress)
 */
class TitinCollagenMaterial : public SphereMaterial {
 public:
  TitinCollagenMaterial()
      : SphereMaterial({{"SL0", InputParameter()},
                        {"SL_titin", InputParameter()},
                        {"k_titin", InputParameter()},
                        {"b_titin", InputParameter()},
                        {"SL_collagen", InputParameter()},
                        {"k_collagen", InputParameter()},
                        {"b_collagen", InputParameter()}}) {}

  SphericalStressResult compute(double radius, double radius0) const override;

  std::list<std::string> extra_output_names() const override {
    return {"sarcomere_length", "titin_stress", "collagen_stress"};
  }

  std::vector<double> compute_outputs(double radius,
                                      double radius0) const override;

  void finalize() override;

 private:
  /// Nominal stress and its derivative with respect to sarcomere length
  struct Nominal {
    double P;
    double dP_dSL;
  };

  Nominal titin(double SL) const;
  Nominal collagen(double SL) const;
};

#endif  // SVZERODSOLVER_MODEL_SPHEREMATERIAL_HPP_
