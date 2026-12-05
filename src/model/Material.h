// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

/**
 * @file Material.h
 * @brief Hyperelastic wall materials shared by the chamber blocks
 */

#ifndef SVZERODSOLVER_MODEL_MATERIAL_HPP_
#define SVZERODSOLVER_MODEL_MATERIAL_HPP_

#include <Eigen/Core>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Parameter.h"
#include "ParameterHolder.h"

/**
 * @brief Hyperelastic wall material of the chamber blocks
 *
 * A material is an isochoric strain energy \f$W(\bar C)\f$ of the invariants
 * of \f$\bar C = J^{-2/3} C\f$ and the fiber direction \f$\mathbf{e}_F\f$. It
 * returns the deviatoric 2nd Piola-Kirchhoff stress
 * \f$\Sigma^d = 2\,\partial W/\partial C\f$ for a right Cauchy-Green tensor
 * \f$C\f$ given in an orthonormal basis, with the fiber direction in the same
 * basis. The volumetric response belongs to the block: \ref ChamberSphere is
 * incompressible by its kinematics, \ref ChamberCylinder enforces
 * incompressibility with an element pressure.
 *
 * The invariants are
 * \f$\bar I_1 = J^{-2/3}\,\mathrm{tr}\,C\f$, \f$\bar I_2 = J^{-4/3}\,
 * \tfrac12(\mathrm{tr}^2 C - \mathrm{tr}\,C^2)\f$ and
 * \f$\bar I_4 = J^{-2/3}\,\mathbf{e}_F\cdot C\cdot\mathbf{e}_F\f$.
 *
 * ### Linearization
 *
 * For the exact tangents of the blocks, stress_derivatives() also returns the
 * directional derivatives of the stress,
 * \f[
 * \mathrm{D}\Sigma^d[\delta C, \delta J] =
 * \frac{\partial\Sigma^d}{\partial C} : \delta C
 * + \frac{\partial\Sigma^d}{\partial J}\,\delta J,
 * \f]
 * along given directions \f$(\delta C_k, \delta J_k)\f$. \f$C\f$ and \f$J\f$
 * are separate arguments since the block's kinematics give \f$J\f$: a block
 * passes \f$\delta C = 2\,\partial E/\partial\xi\f$ and
 * \f$\delta J = \partial J/\partial\xi\f$ for each of its kinematic unknowns
 * \f$\xi\f$. MooneyRivlinExponentialMaterial lists the formulas; the
 * derivatives of \f$W\f$ in the invariants come from
 * `scripts/chamber_tangents.py material`.
 *
 * Types (JSON `material` object): `mooney_rivlin`, `exponential`,
 * `mooney_rivlin_exponential`, `holzapfel_ogden`.
 */
class Material : public ParameterHolder {
 public:
  using Mat3 = Eigen::Matrix<double, 3, 3>;  ///< real 3x3 matrix
  using Vec3 = Eigen::Matrix<double, 3, 1>;  ///< real 3-vector

  /**
   * @brief Construct a Material
   *
   * @param props Parameter name/spec pairs for this material type
   */
  explicit Material(
      const std::vector<std::pair<std::string, InputParameter>>& props);

  /**
   * @brief Deviatoric 2nd Piola-Kirchhoff stress
   *
   * @param C Right Cauchy-Green tensor
   * @param J Volume ratio \f$J = \sqrt{\det C}\f$ (given by the block's
   * kinematics)
   * @param f Unit fiber direction
   * @return Stress \f$2\,\partial W/\partial C\f$
   */
  virtual Mat3 stress(const Mat3& C, double J, const Vec3& f) const = 0;

  /**
   * @brief Stress and its directional derivatives
   *
   * Computes \f$\mathrm{D}\Sigma^d[\delta C_k, \delta J_k]\f$ for
   * \f$k = 0,\dots,n-1\f$ (see the class documentation).
   *
   * @param C Right Cauchy-Green tensor
   * @param J Volume ratio
   * @param f Unit fiber direction
   * @param n Number of directions
   * @param dC Directions of \f$C\f$ (n tensors)
   * @param dJ Directions of \f$J\f$ (n values)
   * @param dS Derivatives of the stress along the directions (output, n
   * tensors)
   * @return Stress \f$2\,\partial W/\partial C\f$
   */
  virtual Mat3 stress_derivatives(const Mat3& C, double J, const Vec3& f, int n,
                                  const Mat3* dC, const double* dJ,
                                  Mat3* dS) const = 0;

  /**
   * @brief Factory: create a material from a type string
   *
   * @param type_str One of: "mooney_rivlin", "exponential",
   * "mooney_rivlin_exponential", "holzapfel_ogden"
   * @return Unique pointer to the created material
   */
  static std::unique_ptr<Material> create(const std::string& type_str);
};

/**
 * @brief Mooney-Rivlin material with exponential isotropic and fiber terms
 *
 * \f[
 * W = W_1(\bar I_1-3) + W_2(\bar I_2-3) + C_0 e^{C_1(\bar I_1-3)^2}
 *   + C_2 e^{C_3(\bar I_4-1)^2},
 * \f]
 * the sum of the `mooney_rivlin` and `exponential` energies. It is the passive
 * energy of \cite genet23, whose constants \f$C_1,\dots,C_6\f$ are
 * \f$W_1, W_2, C_0, C_1, C_2, C_3\f$ here.
 *
 * The stress is
 * \f[
 * \Sigma^d = 2\left(w_1\frac{\partial\bar I_1}{\partial C}
 * + w_2\frac{\partial\bar I_2}{\partial C}
 * + w_4\frac{\partial\bar I_4}{\partial C}\right),
 * \f]
 * with the gradient \f$w_i = \partial W/\partial\bar I_i\f$,
 * \f$w_1 = W_1 + 2C_0C_1x_1e^{C_1x_1^2}\f$, \f$w_2 = W_2\f$ and
 * \f$w_4 = 2C_2C_3x_4e^{C_3x_4^2}\f$, where \f$x_1 = \bar I_1 - 3\f$ and
 * \f$x_4 = \bar I_4 - 1\f$, and the derivatives of the invariants
 * - \f$\partial\bar I_1/\partial C =
 *   J^{-2/3}(\mathbf{I} - \tfrac13 I_1 C^{-1})\f$,
 * - \f$\partial\bar I_2/\partial C =
 *   J^{-4/3}(I_1\mathbf{I} - C - \tfrac23 I_2 C^{-1})\f$,
 * - \f$\partial\bar I_4/\partial C =
 *   J^{-2/3}(\mathbf{e}_F\otimes\mathbf{e}_F - \tfrac13 I_4 C^{-1})\f$,
 *
 * with \f$I_1 = \mathrm{tr}\,C\f$, \f$I_2 = \tfrac12(I_1^2 - C:C)\f$,
 * \f$I_4 = \mathbf{e}_F\cdot C\cdot\mathbf{e}_F\f$ and
 * \f$\partial J/\partial C = \tfrac12 J C^{-1}\f$.
 *
 * Linearization: the Hessian of \f$W\f$ in the invariants has the nonzero
 * entries \f$h_{11} = 2C_0C_1(1 + 2C_1x_1^2)e^{C_1x_1^2}\f$ and
 * \f$h_{44} = 2C_2C_3(1 + 2C_3x_4^2)e^{C_3x_4^2}\f$, so
 * \f[
 * \mathrm{D}\Sigma^d = 2\left(
 * h_{11}\,\mathrm{D}\bar I_1\,\frac{\partial\bar I_1}{\partial C}
 * + h_{44}\,\mathrm{D}\bar I_4\,\frac{\partial\bar I_4}{\partial C}
 * + \sum_{i=1,2,4} w_i\,\mathrm{D}\frac{\partial\bar I_i}{\partial C}\right).
 * \f]
 * The product rule on the expressions above gives \f$\mathrm{D}\bar I_i\f$
 * and \f$\mathrm{D}(\partial\bar I_i/\partial C)\f$ from
 * - \f$\mathrm{D}I_1 = \mathrm{tr}\,\delta C\f$,
 *   \f$\mathrm{D}I_2 = I_1\,\mathrm{tr}\,\delta C - C:\delta C\f$,
 *   \f$\mathrm{D}I_4 = \mathbf{e}_F\cdot\delta C\cdot\mathbf{e}_F\f$,
 * - \f$\mathrm{D}C^{-1} = -C^{-1}\,\delta C\,C^{-1}\f$,
 * - \f$\mathrm{D}J^{-2/3} = -\tfrac23 J^{-5/3}\,\delta J\f$,
 *   \f$\mathrm{D}J^{-4/3} = -\tfrac43 J^{-7/3}\,\delta J\f$.
 *
 * The exponents \f$C_1x_1^2\f$ and \f$C_3x_4^2\f$ are capped at 300 so that
 * non-physical trial states stay finite. Above the cap the exponential is
 * constant, and \f$h_{11}\f$ and \f$h_{44}\f$ lose their terms
 * \f$2C_1x_1^2\f$ and \f$2C_3x_4^2\f$.
 *
 * Parameters: `W1`, `W2`, `C0`, `C1`, `C2`, `C3` (optional, default 0)
 */
class MooneyRivlinExponentialMaterial : public Material {
 public:
  MooneyRivlinExponentialMaterial()
      : MooneyRivlinExponentialMaterial(
            {{"W1", InputParameter(true, false, true, 0.0)},
             {"W2", InputParameter(true, false, true, 0.0)},
             {"C0", InputParameter(true, false, true, 0.0)},
             {"C1", InputParameter(true, false, true, 0.0)},
             {"C2", InputParameter(true, false, true, 0.0)},
             {"C3", InputParameter(true, false, true, 0.0)}}) {}

  Mat3 stress(const Mat3& C, double J, const Vec3& f) const override;
  Mat3 stress_derivatives(const Mat3& C, double J, const Vec3& f, int n,
                          const Mat3* dC, const double* dJ,
                          Mat3* dS) const override;

 protected:
  /**
   * @brief Construct with a subset of the parameters (the others are 0)
   *
   * @param props Parameter name/spec pairs
   */
  explicit MooneyRivlinExponentialMaterial(
      const std::vector<std::pair<std::string, InputParameter>>& props)
      : Material(props) {}

 private:
  /// Parameter value, 0 for a parameter the material type does not have
  double get(const std::string& name) const;
};

/**
 * @brief Mooney-Rivlin material (reduces to neo-Hookean for W2 = 0)
 *
 * \f[
 * W = W_1(\bar I_1-3) + W_2(\bar I_2-3)
 * \f]
 *
 * Parameters: `W1`, `W2`
 */
class MooneyRivlinMaterial : public MooneyRivlinExponentialMaterial {
 public:
  MooneyRivlinMaterial()
      : MooneyRivlinExponentialMaterial(
            {{"W1", InputParameter()}, {"W2", InputParameter()}}) {}
};

/**
 * @brief Exponential material (\cite caruel13)
 *
 * \f[
 * W = C_0 e^{C_1(\bar I_1-3)^2} + C_2 e^{C_3(\bar I_4-1)^2}
 * \f]
 *
 * Parameters: `C0`, `C1`, `C2`, `C3`
 */
class ExponentialMaterial : public MooneyRivlinExponentialMaterial {
 public:
  ExponentialMaterial()
      : MooneyRivlinExponentialMaterial({{"C0", InputParameter()},
                                         {"C1", InputParameter()},
                                         {"C2", InputParameter()},
                                         {"C3", InputParameter()}}) {}
};

/**
 * @brief Holzapfel-Ogden material in the form of svMultiPhysics
 * (`HolzapfelOgden`)
 *
 * \f[
 * W = \frac{a}{2b}e^{b(\bar I_1-3)}
 * + \sum_{i=f,s}\frac{a_{4i}}{2b_{4i}}\,\chi_i
 *   \left(e^{b_{4i}(\bar I_{4i}-1)^2}-1\right)
 * + \frac{a_{fs}}{2b_{fs}}\left(e^{b_{fs}\bar I_8^2}-1\right),
 * \qquad \chi_i = \frac{1}{1+e^{-k(\bar I_{4i}-1)}},
 * \f]
 * the law of \cite holzapfel09 with the smoothed tension switch \f$\chi_i\f$
 * of svMultiPhysics. The isochoric invariants are
 * \f$\bar I_1 = J^{-2/3}\,\mathrm{tr}\,C\f$,
 * \f$\bar I_{4f} = J^{-2/3}\,\mathbf{e}_F\cdot C\cdot\mathbf{e}_F\f$,
 * \f$\bar I_{4s} = J^{-2/3}\,\mathbf{e}_S\cdot C\cdot\mathbf{e}_S\f$ and
 * \f$\bar I_8 = J^{-2/3}\,\mathbf{e}_F\cdot C\cdot\mathbf{e}_S\f$.
 *
 * **Sheet direction.** The chamber blocks describe the wall in an orthonormal
 * basis whose first vector is the wall normal \f$\mathbf{e}_R\f$, and the
 * sheet direction is taken as that normal, \f$\mathbf{e}_S = \mathbf{e}_R =
 * (1, 0, 0)\f$, as for rule-based fibers whose sheets run transmurally. The
 * fiber direction must then lie in the wall plane (\f$e_{F,R} = 0\f$).
 *
 * **Switch.** With \f$k = 0\f$, \f$\chi_i = 1/2\f$ for all strains: the fiber
 * and sheet terms act in tension and compression with half the stiffness
 * \f$a_{4i}\f$ (as in svMultiPhysics). A large \f$k\f$ approaches the
 * tension-only terms of \cite holzapfel09.
 *
 * **Isotropic limit.** With \f$a_{4f} = a_{4s} = a_{fs} = 0\f$ the energy is
 * the isotropic exponential \f$W = \tfrac{a}{2b}[e^{b(\bar I_1-3)} - 1]\f$
 * (up to a constant), and with \f$b = 0\f$ the neo-Hookean
 * \f$W = \tfrac a2(\bar I_1 - 3)\f$.
 *
 * Writing \f$x_1 = \bar I_1 - 3\f$, \f$x_{4i} = \bar I_{4i} - 1\f$ and
 * \f$E_i = e^{b_{4i}x_{4i}^2}\f$, the gradient of \f$W\f$ in the invariants is
 * \f$w_1 = \tfrac a2 e^{bx_1}\f$,
 * \f$w_{4i} = \tfrac{a_{4i}}{2b_{4i}}\chi_i'(E_i - 1)
 * + a_{4i}\chi_i x_{4i}E_i\f$ and
 * \f$w_8 = a_{fs}\bar I_8 e^{b_{fs}\bar I_8^2}\f$, and its Hessian is
 * diagonal with
 * \f$h_{11} = \tfrac{ab}2e^{bx_1}\f$,
 * \f$h_{4i} = \tfrac{a_{4i}}{2b_{4i}}\chi_i''(E_i - 1)
 * + 2a_{4i}\chi_i'x_{4i}E_i + a_{4i}\chi_iE_i(1 + 2b_{4i}x_{4i}^2)\f$ and
 * \f$h_{88} = a_{fs}e^{b_{fs}\bar I_8^2}(1 + 2b_{fs}\bar I_8^2)\f$, with
 * \f$\chi_i' = k\chi_i(1-\chi_i)\f$ and \f$\chi_i'' = k\chi_i'(1-2\chi_i)\f$.
 * The stress and its directional derivatives follow as for
 * MooneyRivlinExponentialMaterial, with
 * \f$\partial\bar I_8/\partial C = J^{-2/3}(\mathrm{sym}(\mathbf{e}_F\otimes
 * \mathbf{e}_S) - \tfrac13 I_8 C^{-1})\f$. The exponents are capped at 300.
 *
 * Parameters (svMultiPhysics names, all optional, default 0): `a`, `b`,
 * `a4f`, `b4f`, `a4s`, `b4s`, `afs`, `bfs`, `k`. A fiber, sheet or
 * fiber-sheet term is off when its `a4f`, `a4s` or `afs` is 0; otherwise its
 * `b4f`, `b4s` or `bfs` must be positive.
 */
class HolzapfelOgdenMaterial : public Material {
 public:
  HolzapfelOgdenMaterial()
      : Material({{"a", InputParameter(true, false, true, 0.0)},
                  {"b", InputParameter(true, false, true, 0.0)},
                  {"a4f", InputParameter(true, false, true, 0.0)},
                  {"b4f", InputParameter(true, false, true, 0.0)},
                  {"a4s", InputParameter(true, false, true, 0.0)},
                  {"b4s", InputParameter(true, false, true, 0.0)},
                  {"afs", InputParameter(true, false, true, 0.0)},
                  {"bfs", InputParameter(true, false, true, 0.0)},
                  {"k", InputParameter(true, false, true, 0.0)}}) {}

  /// Check that every active anisotropic term has a positive exponent
  void finalize() override;

  Mat3 stress(const Mat3& C, double J, const Vec3& f) const override;
  Mat3 stress_derivatives(const Mat3& C, double J, const Vec3& f, int n,
                          const Mat3* dC, const double* dJ,
                          Mat3* dS) const override;

 private:
  /// Parameter value, 0 for a parameter not given
  double get(const std::string& name) const;
};

/**
 * @brief Transversely isotropic Guccione material
 *
 * \f[
 * W = \frac{c}{2}\left(e^Q - 1\right),\quad
 * Q = b_f E_{ff}^2 + b_t\left(E_{ss}^2 + E_{nn}^2 + 2E_{sn}^2\right)
 *   + 2b_{fs}\left(E_{fs}^2 + E_{fn}^2\right),
 * \f]
 * with the Green-Lagrange strain \f$E = \tfrac12(C - I)\f$ in a basis
 * \f$(\mathbf{e}_F, \mathbf{e}_S, \mathbf{e}_N)\f$ (\cite guccione91; Land
 * et al. 2015, benchmark problems 2 and 3). The response is isotropic in the
 * sheet-normal plane, so only the fiber direction \f$\mathbf{f}\f$ enters:
 * with \f$E_{ff} = \mathbf{f}\cdot E\mathbf{f}\f$ and
 * \f$|E\mathbf{f}|^2 = E_{ff}^2 + E_{fs}^2 + E_{fn}^2\f$,
 * \f[
 * Q = b_f E_{ff}^2 + b_t\left(E:E - 2|E\mathbf{f}|^2 + E_{ff}^2\right)
 *   + 2b_{fs}\left(|E\mathbf{f}|^2 - E_{ff}^2\right),
 * \f]
 * and \f$S = \partial W/\partial E = c\,e^Q T\f$ with
 * \f$T = (b_f + b_t - 2b_{fs})E_{ff}\,\mathbf{f}\otimes\mathbf{f} + b_tE
 * + (b_{fs} - b_t)(E\mathbf{f}\otimes\mathbf{f} + \mathbf{f}\otimes
 * E\mathbf{f})\f$. With \f$b_f = b_t = b_{fs} = b\f$ the law is isotropic,
 * \f$Q = b\,E:E\f$.
 *
 * The chamber blocks evaluate the material on isochoric motions (\f$J = 1\f$,
 * where \f$\bar C = C\f$), so no volumetric split is applied; the volume
 * ratio is ignored. The exponent is capped at 300.
 *
 * Parameters (svMultiPhysics names): `c` (positive), `bf`, `bt`, `bfs`
 * (non-negative).
 */
class GuccioneMaterial : public Material {
 public:
  GuccioneMaterial()
      : Material({{"c", InputParameter()},
                  {"bf", InputParameter()},
                  {"bt", InputParameter()},
                  {"bfs", InputParameter()}}) {}

  /// Check the signs of the parameters
  void finalize() override;

  Mat3 stress(const Mat3& C, double J, const Vec3& f) const override;
  Mat3 stress_derivatives(const Mat3& C, double J, const Vec3& f, int n,
                          const Mat3* dC, const double* dJ,
                          Mat3* dS) const override;
};

#endif  // SVZERODSOLVER_MODEL_MATERIAL_HPP_
