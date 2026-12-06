// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause
/**
 * @file CircAdaptWall.h
 * @brief Wall segment mechanics of the CircAdapt and TriSeg models.
 *
 * Implements the wall segment of Lumens et al. (2009), Ann. Biomed. Eng.
 * 37:2234 (doi:10.1007/s10439-009-9774-2), Eqs. (9)-(16): a thick wall whose
 * midwall surface is a spherical cap of midwall volume \f$V_m\f$ over a
 * junction circle of radius \f$y_m\f$,
 *
 * \f[
 * V_m = \frac{\pi}{6} x_m (x_m^2 + 3 y_m^2), \quad
 * A_m = \pi (x_m^2 + y_m^2), \quad
 * C_m = \frac{2 x_m}{x_m^2 + y_m^2},
 * \f]
 *
 * with the representative natural myofiber strain and the midwall tension
 *
 * \f[
 * \varepsilon_f = \frac{1}{2}\ln\frac{A_m}{A_{m,ref}} - \frac{z^2}{12}
 *   - 0.019 z^4, \quad
 * T_m = \frac{V_w \sigma_f}{2 A_m}\left(1 + \frac{z^2}{3} + \frac{z^4}{5}
 *   \right), \quad z = \frac{3 C_m V_w}{2 A_m}.
 * \f]
 *
 * The junction components of the tension are \f$T_x = T_m \sin\alpha\f$ and
 * \f$T_y = T_m \cos\alpha\f$ with \f$\sin\alpha = 2 x_m y_m/(x_m^2 + y_m^2)\f$
 * and \f$\cos\alpha = (y_m^2 - x_m^2)/(x_m^2 + y_m^2)\f$, and the transmural
 * pressure is \f$p = 2 T_x / y_m = 2 T_m C_m\f$.
 *
 * A wall may include a non-contractile area \f$A_{m,dead}\f$ that is part of
 * its midwall surface but carries no myocardium and does not stretch, as in
 * CircAdapt, where it stands for the valve orifices in the basal sheet of a
 * ventricle (Arts et al. 2012, PLoS Comput. Biol. 8:e1002369; Augustin et al.
 * 2021, Comput. Methods Appl. Mech. Eng. 386:114092, Eq. A.16; the AmDead of
 * the CircAdapt source). The myocardium then has the midwall area
 * \f$A_t = A_m - A_{m,dead}\f$, which takes the place of \f$A_m\f$ in
 * \f$\varepsilon_f\f$, \f$T_m\f$ and \f$z\f$ (the wall volume is spread over
 * the myocardium only), while the cap geometry, and so \f$C_m\f$ and the
 * junction components, belong to the whole midwall surface. Since
 * \f$dA_t = dA_m\f$, \f$T_m\,dA_m = V_w \sigma_f\, d\varepsilon_f\f$ still
 * holds. Without a dead area, \f$A_t = A_m\f$.
 *
 * The myofiber stress comes from the hyperelastic wall material: with the
 * fiber stretch \f$\lambda_f = e^{\varepsilon_f}\f$,
 * \f$\sigma_f = \lambda_f \hat W'(\lambda_f)\f$, where \f$\hat W\f$ is the
 * strain energy of the isochoric equibiaxial stretch of the wall plane. Then
 * \f$V_w \sigma_f\, d\varepsilon_f\f$ is the work of the wall, as in Eq. (A5)
 * of Lumens et al. (2009), and the thin-wall limit is the thin-walled sphere
 * (ChamberSphere) evaluated at the midwall.
 *
 * Every quantity carries its derivatives with respect to two independent
 * variables (forward-mode differentiation), which the blocks map to their
 * unknowns.
 */
#ifndef SVZERODSOLVER_MODEL_CIRCADAPTWALL_HPP_
#define SVZERODSOLVER_MODEL_CIRCADAPTWALL_HPP_

#include <cmath>
#include <stdexcept>
#include <string>

#include "Material.h"

namespace circadapt {

/// Number with its derivatives with respect to two independent variables
struct Dual {
  double v = 0.0;            ///< Value
  double d[2] = {0.0, 0.0};  ///< Partial derivatives
  Dual() = default;
  Dual(double value) : v(value) {}  // NOLINT: implicit for constants
  Dual(double value, double d0, double d1) : v(value) {
    d[0] = d0;
    d[1] = d1;
  }
};

inline Dual operator+(const Dual& a, const Dual& b) {
  return {a.v + b.v, a.d[0] + b.d[0], a.d[1] + b.d[1]};
}
inline Dual operator-(const Dual& a, const Dual& b) {
  return {a.v - b.v, a.d[0] - b.d[0], a.d[1] - b.d[1]};
}
inline Dual operator-(const Dual& a) { return {-a.v, -a.d[0], -a.d[1]}; }
inline Dual operator*(const Dual& a, const Dual& b) {
  return {a.v * b.v, a.d[0] * b.v + a.v * b.d[0], a.d[1] * b.v + a.v * b.d[1]};
}
inline Dual operator/(const Dual& a, const Dual& b) {
  const double ib = 1.0 / b.v;
  const double q = a.v * ib;
  return {q, (a.d[0] - q * b.d[0]) * ib, (a.d[1] - q * b.d[1]) * ib};
}
/// f(a) with value f and derivative df at a.v
inline Dual chain(const Dual& a, double f, double df) {
  return {f, df * a.d[0], df * a.d[1]};
}
inline Dual log(const Dual& a) { return chain(a, std::log(a.v), 1.0 / a.v); }

/**
 * @brief Myofiber stress of the equibiaxial isochoric stretch of the wall
 * plane.
 *
 * @param mat Wall material
 * @param lam In-plane stretch \f$\lambda\f$ (any in-plane fiber has this
 * stretch)
 * @param sig Output: \f$\sigma_f = \lambda \hat W'(\lambda)\f$
 * @param dsig Output: \f$d\sigma_f/d\ln\lambda\f$
 */
inline void fiber_stress(const Material& mat, double lam, double& sig,
                         double& dsig) {
  using Mat3 = Material::Mat3;
  using Vec3 = Material::Vec3;
  const double l2 = lam * lam;
  const Mat3 C = Vec3(1.0 / (l2 * l2), l2, l2).asDiagonal();
  // dE/d(lambda) and d2E/d(lambda)2 of the Green-Lagrange strain
  const Mat3 A = Vec3(-2.0 / (l2 * l2 * lam), lam, lam).asDiagonal();
  const Mat3 B = Vec3(10.0 / (l2 * l2 * l2), 1.0, 1.0).asDiagonal();
  const Vec3 f(0.0, 1.0, 0.0);
  const Mat3 dC = 2.0 * A;
  const double dJ = 0.0;
  Mat3 dS;
  const Mat3 S = mat.stress_derivatives(C, 1.0, f, 1, &dC, &dJ, &dS);
  const double dW = (S.array() * A.array()).sum();
  const double d2W =
      (dS.array() * A.array()).sum() + (S.array() * B.array()).sum();
  sig = lam * dW;
  dsig = lam * (dW + lam * d2W);
}

/// Wall segment state (Lumens et al. 2009, Eqs. 9-16)
struct Segment {
  Dual x;   ///< Cap height x_m
  Dual Am;  ///< Midwall area
  Dual Cm;  ///< Midwall curvature
  Dual z;   ///< Dimensionless thickness-curvature parameter
  Dual ef;  ///< Natural myofiber strain
  Dual Tm;  ///< Midwall tension
  Dual p;   ///< Transmural pressure 2 T_m C_m
  Dual ty;  ///< Radial junction component scaled to a pressure, 2 T_y / y_m
};

/**
 * @brief Myofiber strain and midwall tension of a wall with midwall area and
 * curvature (Eqs. 15-16).
 *
 * @param Am_dead Non-contractile part of the midwall area (zero: none); the
 * myocardium has the midwall area Am - Am_dead
 */
inline void tension(const Material& mat, const Dual& Am, const Dual& Cm,
                    double Vw, double Am_ref, Segment& g,
                    double Am_dead = 0.0) {
  g.Am = Am;
  g.Cm = Cm;
  const Dual At = Am - Am_dead;
  if (!(At.v > 0.0)) {
    throw std::runtime_error(
        "CircAdapt wall: the non-contractile area exceeds the midwall area");
  }
  g.z = (1.5 * Vw) * Cm / At;
  const Dual z2 = g.z * g.z;
  g.ef = 0.5 * log(At / Am_ref) - z2 / 12.0 - 0.019 * z2 * z2;
  double sig, dsig;
  fiber_stress(mat, std::exp(g.ef.v), sig, dsig);
  const Dual sf = chain(g.ef, sig, dsig);
  g.Tm = (0.5 * Vw) * sf / At * (1.0 + z2 / 3.0 + 0.2 * z2 * z2);
  g.p = 2.0 * g.Tm * Cm;
}

/**
 * @brief Spherical cap over the junction circle (Eqs. 9-14).
 *
 * @param mat Wall material
 * @param Vm Midwall volume (signed, positive for a cap convex towards +x)
 * @param y Junction radius
 * @param Vw Wall volume
 * @param Am_ref Midwall area of the myocardium at zero natural myofiber
 * strain without curvature correction
 * @param Am_dead Non-contractile part of the midwall area (zero: none)
 */
inline Segment cap(const Material& mat, const Dual& Vm, const Dual& y,
                   double Vw, double Am_ref, double Am_dead = 0.0) {
  if (!(y.v > 0.0)) {
    throw std::runtime_error(
        "TriSeg: the junction radius y_m must be positive; give the block "
        "consistent initial conditions");
  }
  // x from V = pi/6 x (x^2 + 3 y^2): x = 2 y sinh(asinh(3 V / (pi y^3)) / 3)
  const double y3 = y.v * y.v * y.v;
  const double xv =
      2.0 * y.v * std::sinh(std::asinh(3.0 * Vm.v / (M_PI * y3)) / 3.0);
  const double q = xv * xv + y.v * y.v;
  const double dx_dV = 2.0 / (M_PI * q);
  const double dx_dy = -2.0 * xv * y.v / q;
  Segment g;
  g.x = Dual(xv, dx_dV * Vm.d[0] + dx_dy * y.d[0],
             dx_dV * Vm.d[1] + dx_dy * y.d[1]);
  const Dual q2 = g.x * g.x + y * y;
  tension(mat, M_PI * q2, 2.0 * g.x / q2, Vw, Am_ref, g, Am_dead);
  // 2 T_y / y with T_y = T_m (y^2 - x^2) / (x^2 + y^2)
  g.ty = 2.0 * g.Tm * (y * y - g.x * g.x) / (q2 * y);
  return g;
}

/**
 * @brief Closed spherical wall of a single cavity.
 *
 * @param mat Wall material
 * @param Vm Midwall volume V + V_w / 2
 * @param Vw Wall volume
 * @param Am_ref Midwall area at zero natural myofiber strain without
 * curvature correction
 */
inline Segment sphere(const Material& mat, const Dual& Vm, double Vw,
                      double Am_ref) {
  if (!(Vm.v > 0.0)) {
    throw std::runtime_error("CircAdapt sphere: nonpositive midwall volume");
  }
  const double rv = std::cbrt(3.0 * Vm.v / (4.0 * M_PI));
  const Dual r = chain(Vm, rv, rv / (3.0 * Vm.v));
  Segment g;
  g.x = r;
  tension(mat, 4.0 * M_PI * r * r, 1.0 / r, Vw, Am_ref, g);
  return g;
}

/**
 * @brief Midwall area of zero natural myofiber strain of a closed spherical
 * wall that is stress free at cavity volume V0.
 */
inline double sphere_am_ref(double V0, double Vw) {
  const double Vm = V0 + 0.5 * Vw;
  const double r = std::cbrt(3.0 * Vm / (4.0 * M_PI));
  const double z = Vw / (2.0 * Vm);
  return 4.0 * M_PI * r * r *
         std::exp(-2.0 * (z * z / 12.0 + 0.019 * z * z * z * z));
}

}  // namespace circadapt

#endif  // SVZERODSOLVER_MODEL_CIRCADAPTWALL_HPP_
