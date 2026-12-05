// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause
/**
 * @file ChamberCylinderThin.h
 * @brief model::ChamberCylinderThin source file
 */
#ifndef SVZERODSOLVER_MODEL_CHAMBERCYLINDERTHIN_HPP_
#define SVZERODSOLVER_MODEL_CHAMBERCYLINDERTHIN_HPP_

#include <math.h>

#include <Eigen/Dense>
#include <memory>
#include <string>
#include <vector>

#include "ActivationFunction.h"
#include "ActiveStress.h"
#include "Block.h"
#include "Material.h"
#include "SparseSystem.h"

/**
 * @brief Thin-walled closed cylindrical heart chamber model
 *
 * Reduced-order ventricular model on a thin-walled cylinder closed by lids:
 * the membrane counterpart of \ref ChamberCylinder (\cite genet23), as
 * \ref ChamberSphere (\cite caruel13) is the membrane counterpart of
 * \ref ChamberSphereThick. The wall is a membrane at the reference cavity
 * radius \f$R_i\f$ with thickness \f$t_0\f$ and length \f$L\f$, so its
 * reference volume is \f$V_w = 2\pi R_i t_0 L\f$. Like the other chamber
 * blocks it models the wall only and exposes the cavity pressure at its
 * inlet and outlet.
 *
 * ### Kinematics
 *
 * The membrane inflates and extends uniformly, with the hoop stretch
 * \f$\lambda_\theta = r/R_i = 1 + \rho/R_i\f$ and the axial stretch
 * \f$\lambda_z = 1 + \varepsilon\f$; incompressibility gives the radial
 * (thickness) stretch \f$\lambda_r = (\lambda_\theta\lambda_z)^{-1}\f$, so
 * \f[
 * C = \mathrm{diag}(\lambda_r^2, \lambda_\theta^2, \lambda_z^2)
 * \f]
 * in the \f$(\mathbf{e}_R, \mathbf{e}_\Theta, \mathbf{e}_Z)\f$ basis, with
 * \f$J = 1\f$. The cavity volume is \f$V = \pi r^2 L\lambda_z\f$. The two
 * unknowns are the radial displacement \f$\rho\f$ and the axial strain
 * \f$\varepsilon\f$; the pressure on the lids enters the axial balance
 * through \f$\partial V/\partial\varepsilon\f$, so the length is free.
 *
 * ### Myofibers
 *
 * The fibers lie in the wall plane, \f$\mathbf{e}_F = (0, \cos\alpha,
 * \sin\alpha)\f$, with the helix angle \f$\alpha\f$ varying linearly from
 * `alpha_endo` to `alpha_epi` across the (thin) wall. All layers of the
 * membrane share \f$(\lambda_\theta, \lambda_z)\f$, so the wall energy is
 * the average of \f$W(C, \mathbf{e}_F(\alpha))\f$ over the angle, evaluated
 * by composite three-point Gauss quadrature in the wall coordinate with
 * `num_elements` sub-intervals. The membrane carries no twist: for a helix
 * that is symmetric about the circumferential direction
 * (\f$\alpha_{epi} = -\alpha_{endo}\f$) the shear coupling of the layers
 * cancels exactly; otherwise the model neglects it.
 *
 * ### Governing equations
 *
 * With the second Piola-Kirchhoff stress of layer \f$k\f$,
 * \f$\Sigma_k = \Sigma^d(C, \mathbf{e}_{F,k}) + \gamma\dot E
 * + \tau_k\,\mathbf{e}_{F,k}\otimes\mathbf{e}_{F,k}\f$ (\ref Material,
 * viscosity \f$\gamma\f$ and the active fiber stress \f$\tau_k\f$ of the
 * \ref ActiveStress law, evaluated at the layer's fiber stretch
 * \f$\lambda_{f,k} = (\mathbf{e}_{F,k}\cdot C\,\mathbf{e}_{F,k})^{1/2}\f$),
 * the principle of virtual work for the two kinematic unknowns
 * \f$q\in\{\rho, \varepsilon\}\f$ reads
 * \f[
 * V_w\left\langle\Sigma_k : \frac{\partial E}{\partial q}\right\rangle
 * + M_q\,\ddot q = P_v\,\frac{\partial V}{\partial q},
 * \f]
 * where \f$\langle\cdot\rangle\f$ is the weighted average over the layers,
 * \f$M_\rho = \varrho_0 V_w\f$ the radial and \f$M_\varepsilon = \varrho_0
 * V_w L^2/12\f$ the axial inertia of the wall (lids massless, cylinder held
 * at mid-length), \f$\partial V/\partial\rho = 2\pi r L\lambda_z\f$ and
 * \f$\partial V/\partial\varepsilon = \pi r^2 L\f$. They are complemented by
 * the active stress law of every layer and
 * \f[
 * V - \pi r^2L\lambda_z = 0,\quad
 * Q_\text{in} - Q_\text{out} - \dot V = 0,\quad
 * P_\text{in} - P_\text{out} = P_v,\quad
 * v - \dot\rho = 0,\quad w - \dot\varepsilon = 0,
 * \f]
 * with \f$\dot V = (\partial V/\partial\rho)\,v +
 * (\partial V/\partial\varepsilon)\,w\f$ from the velocity companions
 * \f$v\f$ and \f$w\f$.
 *
 * For an isotropic passive wall in static equilibrium the two equations
 * give \f$\lambda_\theta\,\partial\hat W/\partial\lambda_\theta =
 * 2\lambda_z\,\partial\hat W/\partial\lambda_z\f$ (hoop stress twice the
 * axial stress) and \f$P = V_w\lambda_\theta\,\partial\hat W/
 * \partial\lambda_\theta/(2V)\f$; at small strain the axial strain vanishes
 * to first order and the chamber stiffness of a neo-Hookean wall with shear
 * modulus \f$\mu\f$ is \f$\mathrm{d}P/\mathrm{d}V = 2\mu t_0/(R_iV_0)\f$.
 *
 * ### Linearization
 *
 * With \f$A_q = \partial E/\partial q\f$ and \f$B_{qp} = \partial^2 E/
 * \partial q\,\partial p\f$,
 * - \f$A_\rho = \mathrm{diag}(-\lambda_r^2/(\lambda_\theta R_i),
 *   \lambda_\theta/R_i, 0)\f$,
 *   \f$A_\varepsilon = \mathrm{diag}(-\lambda_r^2/\lambda_z, 0,
 *   \lambda_z)\f$,
 * - \f$B_{\rho\rho} = \mathrm{diag}(3\lambda_r^2/(\lambda_\theta R_i)^2,
 *   1/R_i^2, 0)\f$,
 *   \f$B_{\rho\varepsilon} = \mathrm{diag}(2\lambda_r^2/(\lambda_\theta
 *   \lambda_z R_i), 0, 0)\f$,
 *   \f$B_{\varepsilon\varepsilon} = \mathrm{diag}(3\lambda_r^2/\lambda_z^2,
 *   0, 1)\f$,
 *
 * and \f$G_q = \langle\Sigma_k\rangle : A_q\f$ has
 * \f$\partial G_q/\partial p = \langle\mathrm{D}\Sigma^d_k[2A_p]\rangle:A_q
 * + \langle\Sigma_k\rangle:B_{qp} + \gamma(B_{\rho p}v +
 * B_{\varepsilon p}w):A_q\f$,
 * \f$\partial G_q/\partial v = \gamma A_\rho:A_q\f$,
 * \f$\partial G_q/\partial w = \gamma A_\varepsilon:A_q\f$ and
 * \f$\partial G_q/\partial\tau_k = w_k\,(\mathbf{e}_{F,k}\otimes
 * \mathbf{e}_{F,k}):A_q\f$, where \f$\mathrm{D}\Sigma^d\f$ is the
 * \ref Material derivative along \f$\delta C = 2A_p\f$, \f$\delta J = 0\f$.
 * The active stress law of layer \f$k\f$ depends on the wall through
 * \f$\partial\lambda_{f,k}/\partial\rho = \lambda_\theta\cos^2\alpha_k/
 * (R_i\lambda_{f,k})\f$ and \f$\partial\lambda_{f,k}/\partial\varepsilon =
 * \lambda_z\sin^2\alpha_k/\lambda_{f,k}\f$.
 *
 * ### Parameters
 *
 * * `Ri` - Reference cavity radius \f$R_i\f$ (radius of the membrane)
 * * `thick0` - Reference wall thickness \f$t_0\f$
 * * `length` - Reference length \f$L\f$
 * * `alpha_endo` - Fiber helix angle at the endocardium [degrees]
 * * `alpha_epi` - Fiber helix angle at the epicardium [degrees]
 * * `gamma` - Material viscosity \f$\gamma\f$
 * * `num_elements` - Number of sub-intervals of the three-point Gauss
 *   quadrature over the helix angle (optional, default 4)
 * * `density` - Reference mass density \f$\varrho_0 \ge 0\f$ (optional,
 *   default 1000 kg/m^3); 0 gives a quasi-static wall
 *
 * Like the other chamber blocks, it is declared in `chambers` with these
 * parameters in `values`, a `material` object (see \ref Material), an
 * `active_stress` object (see \ref ActiveStress) and an
 * `activation_function` object (see \ref ActivationFunction).
 *
 * ### Usage in json configuration file
 *
 *     "chambers": [
 *        {
 *            "type": "ChamberCylinderThin",
 *            "name": "ventricle",
 *            "values": {
 *                "Ri": 0.02, "thick0": 0.012, "length": 0.06,
 *                "alpha_endo": 60.0, "alpha_epi": -60.0,
 *                "gamma": 0.0, "density": 0.0
 *            },
 *            "activation_function": {},
 *            "material": {},
 *            "active_stress": {}
 *        }
 *     ]
 *
 * ### Internal variables
 *
 * * `radius` - Radial displacement of the membrane \f$\rho = r - R_i\f$
 * * `eps` - Axial strain \f$\varepsilon = \lambda_z - 1\f$
 * * `<state>_<k>` - States of the active stress law of layer \f$k\f$
 *   (state 0 is the active stress \f$\tau\f$), from the endocardium
 *   (\f$k = 0\f$) to the epicardium
 * * `volume` - Cavity volume \f$V\f$ (algebraic, a pure output as in
 *   \ref ChamberSphereThick)
 * * `velo` - Radial velocity \f$v = \dot\rho\f$
 * * `velo_eps` - Axial strain rate \f$w = \dot\varepsilon\f$
 */
class ChamberCylinderThin : public Block {
 public:
  /**
   * @brief Local IDs of the parameters
   */
  enum ParamId {
    Ri = 0,
    thick0 = 1,
    length = 2,
    alpha_endo = 3,
    alpha_epi = 4,
    gamma = 5,
    num_elements = 6,
    density = 7,
  };

  /**
   * @brief Construct a new ChamberCylinderThin object
   *
   * @param id Global ID of the block
   * @param model The model to which the block belongs
   */
  ChamberCylinderThin(int id, Model* model)
      : Block(id, model, BlockType::chamber_cylinder_thin, BlockClass::chamber,
              {{"Ri", InputParameter()},
               {"thick0", InputParameter()},
               {"length", InputParameter()},
               {"alpha_endo", InputParameter()},
               {"alpha_epi", InputParameter()},
               {"gamma", InputParameter()},
               {"num_elements", InputParameter(true, false, true, 4.0)},
               {"density", InputParameter(true, false, true, 1000.0)}}) {}

  /**
   * @brief Set up the degrees of freedom (DOF) of the block
   *
   * @param dofhandler Degree-of-freedom handler to register variables and
   * equations at
   */
  void setup_dofs(DOFHandler& dofhandler) override;

  /**
   * @brief Update the constant contributions of the element in a sparse system
   *
   * @param system System to update contributions at
   * @param parameters Parameters of the model
   */
  void update_constant(SparseSystem& system,
                       std::vector<double>& parameters) override;

  /**
   * @brief Update the time-dependent contributions of the element in a sparse
   * system
   *
   * @param system System to update contributions at
   * @param parameters Parameters of the model
   */
  void update_time(SparseSystem& system,
                   std::vector<double>& parameters) override;

  /**
   * @brief Update the solution-dependent contributions of the element in a
   * sparse system
   *
   * @param system System to update contributions at
   * @param parameters Parameters of the model
   * @param y Current solution
   * @param dy Current derivate of the solution
   */
  void update_solution(
      SparseSystem& system, std::vector<double>& parameters,
      const Eigen::Matrix<double, Eigen::Dynamic, 1>& y,
      const Eigen::Matrix<double, Eigen::Dynamic, 1>& dy) override;

  /**
   * @brief Number of triplets of element
   */
  TripletsContributions num_triplets;

  /**
   * @brief Get number of triplets of element
   *
   * @return TripletsContributions Number of triplets of element
   */
  TripletsContributions get_num_triplets() override { return num_triplets; }

  /**
   * @brief Set the activation function driving the active stress law.
   *
   * @param af Unique pointer to the activation function
   */
  void set_activation_function(
      std::unique_ptr<ActivationFunction> af) override {
    activation_function_ = std::move(af);
  }

  /**
   * @brief Set the wall material.
   *
   * @param m Unique pointer to the material
   */
  void set_material(std::unique_ptr<Material> m) override {
    material_ = std::move(m);
  }

  /**
   * @brief Set the active stress law.
   *
   * @param as Unique pointer to the active stress law
   */
  void set_active_stress(std::unique_ptr<ActiveStress> as) override {
    active_stress_ = std::move(as);
  }

 private:
  int n_layer = 0;  ///< Number of fiber layers (quadrature points)
  int n_law = 0;    ///< Number of active stress states per layer
  int n_eqn = 0;    ///< Number of block equations

  /// Fiber layer: helix angle and quadrature weight (weights sum to 1)
  struct Layer {
    double alpha;  ///< Helix angle [rad]
    double w;      ///< Weight
  };
  std::vector<Layer> layers;  ///< Fiber layers through the wall

  /// Check the geometry, density and that material, active stress law and
  /// activation function are set and compatible.
  void check_inputs() const;

  // --- Local variable / equation index helpers ---
  // vars: [Pin, Qin, Pout, Qout, radius, eps, (law states)_k.., volume, velo,
  //        velo_eps]
  // eqns: [wall_rho, wall_eps, (law equations)_k.., volume, mass, pressure,
  //        velo, velo_eps]
  int i_rho() const { return 4; }
  int i_eps() const { return 5; }
  int i_law(int k, int i) const { return 6 + n_law * k + i; }
  int n_active_var() const { return n_law * n_layer; }
  int i_vol() const { return 6 + n_active_var(); }
  int i_velo() const { return i_vol() + 1; }
  int i_velo_eps() const { return i_vol() + 2; }

  int e_rho() const { return 0; }
  int e_eps() const { return 1; }
  int e_law(int k, int i) const { return 2 + n_law * k + i; }
  int e_volume() const { return 2 + n_active_var(); }
  int e_mass() const { return e_volume() + 1; }
  int e_pressure() const { return e_volume() + 2; }
  int e_velo() const { return e_volume() + 3; }
  int e_velo_eps() const { return e_volume() + 4; }

  std::unique_ptr<Material> material_;  ///< Wall material
  std::unique_ptr<ActiveStress> active_stress_;  ///< Active stress law
  std::unique_ptr<ActivationFunction>
      activation_function_;  ///< Activation function
};

#endif  // SVZERODSOLVER_MODEL_CHAMBERCYLINDERTHIN_HPP_
