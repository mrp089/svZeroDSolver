// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause
/**
 * @file ChamberSphereCircAdapt.h
 * @brief model::ChamberSphereCircAdapt source file
 */
#ifndef SVZERODSOLVER_MODEL_CHAMBERSPHERECIRCADAPT_HPP_
#define SVZERODSOLVER_MODEL_CHAMBERSPHERECIRCADAPT_HPP_

#include <memory>

#include "Block.h"
#include "CircAdaptWall.h"
#include "Material.h"
#include "SparseSystem.h"

/**
 * @brief Single spherical cavity with the CircAdapt wall model
 *
 * A closed thick spherical wall described by the wall segment of CircAdapt
 * (Arts et al. 2005, Lumens et al. 2009, see CircAdaptWall.h): the midwall
 * surface encloses the cavity and half of the wall volume,
 * \f$V_m = V + V_w/2\f$, with midwall area \f$A_m = 4\pi r_m^2\f$ and
 * curvature \f$C_m = 1/r_m\f$. The representative myofiber strain
 * \f$\varepsilon_f(A_m, C_m)\f$ gives the myofiber stress
 * \f$\sigma_f = \lambda_f\hat W'(\lambda_f)\f$, \f$\lambda_f =
 * e^{\varepsilon_f}\f$, of the wall material, the midwall tension
 * \f$T_m\f$ and the cavity pressure
 * \f[
 * P = 2 T_m C_m,
 * \f]
 * which approximates \f$P = \tfrac{1}{3}\sigma_f\ln(1 + V_w/V)\f$ of a
 * thick sphere with uniform myofiber stress. This is the wall law of the
 * TriSeg model (\ref ChamberTriSeg) applied to one closed cavity, as
 * CircAdapt uses it for the atria.
 *
 * The block is algebraic in the cavity volume, which follows from mass
 * conservation:
 * \f[
 * Q_\text{in} - Q_\text{out} - \dot V = 0,\quad
 * P_\text{in} - P_\text{out} = 0,\quad
 * P_\text{in} - 2 T_m(V) C_m(V) = 0.
 * \f]
 *
 * ### Parameters
 *
 * * `Vw` - Wall volume \f$V_w\f$
 * * `Am_ref` - Midwall area \f$A_{m,ref}\f$ at zero natural myofiber strain
 *   before the curvature correction. The wall is stress free at cavity
 *   volume \f$V_0\f$ for \f$A_{m,ref} = 4\pi r_{m,0}^2
 *   \exp(-z_0^2/6 - 0.038 z_0^4)\f$ with \f$r_{m,0}\f$ and
 *   \f$z_0 = V_w/(2V_0 + V_w)\f$ at \f$V_0\f$.
 *
 * The wall material is given by the chamber's `material` entry (\ref
 * Material). The block has no activation; give the cavity volume an initial
 * condition (`volume:<name>`), otherwise it starts empty.
 *
 * ### Internal variables
 *
 * * `volume` - Cavity volume \f$V\f$
 */
class ChamberSphereCircAdapt : public Block {
 public:
  /// Local IDs of the parameters
  enum ParamId {
    Vw = 0,
    Am_ref = 1,
  };

  /**
   * @brief Construct a new ChamberSphereCircAdapt object
   *
   * @param id Global ID of the block
   * @param model The model to which the block belongs
   */
  ChamberSphereCircAdapt(int id, Model* model)
      : Block(id, model, BlockType::chamber_sphere_circadapt,
              BlockClass::chamber,
              {{"Vw", InputParameter()}, {"Am_ref", InputParameter()}}) {}

  void setup_dofs(DOFHandler& dofhandler) override;

  void update_constant(SparseSystem& system,
                       std::vector<double>& parameters) override;

  void update_solution(
      SparseSystem& system, std::vector<double>& parameters,
      const Eigen::Matrix<double, Eigen::Dynamic, 1>& y,
      const Eigen::Matrix<double, Eigen::Dynamic, 1>& dy) override;

  /// Number of triplets of the element
  TripletsContributions num_triplets{5, 1, 1};

  TripletsContributions get_num_triplets() override { return num_triplets; }

  void set_material(std::unique_ptr<Material> m) override {
    material_ = std::move(m);
  }

 private:
  /// Wall material
  std::unique_ptr<Material> material_;
};

#endif  // SVZERODSOLVER_MODEL_CHAMBERSPHERECIRCADAPT_HPP_
