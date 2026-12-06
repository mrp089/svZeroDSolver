// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause
/**
 * @file ChamberTriSeg.h
 * @brief model::ChamberTriSeg source file
 */
#ifndef SVZERODSOLVER_MODEL_CHAMBERTRISEG_HPP_
#define SVZERODSOLVER_MODEL_CHAMBERTRISEG_HPP_

#include <memory>

#include "Block.h"
#include "CircAdaptWall.h"
#include "Material.h"
#include "SparseSystem.h"

/**
 * @brief Left and right ventricle coupled by the septum (TriSeg)
 *
 * The TriSeg model of Lumens et al. (2009), Ann. Biomed. Eng. 37:2234
 * (doi:10.1007/s10439-009-9774-2): the left ventricular free wall (LW), the
 * septal wall (SW) and the right ventricular free wall (RW) are thick
 * spherical caps whose midwall surfaces meet at a common junction circle of
 * radius \f$y_m\f$ (see CircAdaptWall.h for the wall segment). The midwall
 * volumes of the caps follow from the cavity volumes and the septal midwall
 * volume \f$V_{m,SW}\f$ (Eqs. 3-4),
 * \f[
 * V_{m,LW} = V_{m,SW} - V_{LV} - \tfrac{1}{2}(V_{w,LW} + V_{w,SW}),\quad
 * V_{m,RW} = V_{m,SW} + V_{RV} + \tfrac{1}{2}(V_{w,RW} + V_{w,SW}),
 * \f]
 * and the junction is in equilibrium (Eqs. 5-6),
 * \f[
 * \sum_{w} \frac{2 T_{x,w}}{y_m} = \sum_w p_w = 0,\qquad
 * \sum_{w} \frac{2 T_{y,w}}{y_m} = 0,
 * \f]
 * where \f$p_w = 2 T_{m,w} C_{m,w}\f$ is the transmural pressure of wall
 * \f$w\f$. The cavity pressures are (Eqs. 7-8, zero pressure outside)
 * \f[
 * P_{LV} = -p_{LW},\qquad P_{RV} = p_{RW},
 * \f]
 * so that \f$P_{LV} - P_{RV} = p_{SW}\f$. The cavity volumes follow from
 * mass conservation, \f$Q_\text{in} - Q_\text{out} - \dot V = 0\f$ for each
 * ventricle.
 *
 * The block has two inlets and two outlets: the first inlet and outlet
 * connect the left ventricle, the second the right ventricle (in the order
 * in which the connections are listed, e.g. the valves).
 *
 * ### Parameters
 *
 * * `Vw_LW`, `Vw_SW`, `Vw_RW` - Wall volumes
 * * `Am_ref_LW`, `Am_ref_SW`, `Am_ref_RW` - Midwall areas of the myocardium
 *   at zero natural myofiber strain before the curvature correction
 * * `Am_dead_LW`, `Am_dead_RW` - Optional (default 0): non-contractile parts
 *   of the free-wall midwall surfaces, which do not stretch (see
 *   CircAdaptWall.h). In CircAdapt they are the valve orifices of each
 *   ventricle (the AmDead of its source, zero for the septum); for a heart
 *   cut at the base they are the parts of the cut plane that close each
 *   cavity's midwall surface, so that along the septal rim of the base the
 *   free walls, through their dead areas, meet the septum as at the
 *   junction.
 *
 * All walls share the chamber's `material` (\ref Material). The block has no
 * activation.
 *
 * ### Internal variables
 *
 * * `volume_lv`, `volume_rv` - Cavity volumes
 * * `vm_sw` - Septal midwall volume \f$V_{m,SW}\f$
 * * `y_m` - Junction radius \f$y_m\f$
 *
 * The junction unknowns need consistent initial conditions (`vm_sw:<name>`,
 * `y_m:<name>`, for instance those of the stress-free reference
 * configuration), together with the cavity volumes.
 */
class ChamberTriSeg : public Block {
 public:
  /// Local IDs of the parameters
  enum ParamId {
    Vw_LW = 0,
    Vw_SW = 1,
    Vw_RW = 2,
    Am_ref_LW = 3,
    Am_ref_SW = 4,
    Am_ref_RW = 5,
    Am_dead_LW = 6,
    Am_dead_RW = 7,
  };

  /**
   * @brief Construct a new ChamberTriSeg object
   *
   * @param id Global ID of the block
   * @param model The model to which the block belongs
   */
  ChamberTriSeg(int id, Model* model)
      : Block(id, model, BlockType::chamber_triseg, BlockClass::chamber,
              {{"Vw_LW", InputParameter()},
               {"Vw_SW", InputParameter()},
               {"Vw_RW", InputParameter()},
               {"Am_ref_LW", InputParameter()},
               {"Am_ref_SW", InputParameter()},
               {"Am_ref_RW", InputParameter()},
               {"Am_dead_LW", InputParameter(true, false, true, 0.0)},
               {"Am_dead_RW", InputParameter(true, false, true, 0.0)}}) {}

  void setup_dofs(DOFHandler& dofhandler) override;

  void update_constant(SparseSystem& system,
                       std::vector<double>& parameters) override;

  void update_solution(
      SparseSystem& system, std::vector<double>& parameters,
      const Eigen::Matrix<double, Eigen::Dynamic, 1>& y,
      const Eigen::Matrix<double, Eigen::Dynamic, 1>& dy) override;

  /// Number of triplets of the element
  TripletsContributions num_triplets{10, 2, 14};

  TripletsContributions get_num_triplets() override { return num_triplets; }

  void set_material(std::unique_ptr<Material> m) override {
    material_ = std::move(m);
  }

 private:
  /// Wall material
  std::unique_ptr<Material> material_;

  // Local variables: [P_lv,in, Q_lv,in, P_rv,in, Q_rv,in, P_lv,out, Q_lv,out,
  // P_rv,out, Q_rv,out, V_lv, V_rv, Vm_sw, y_m]
  static constexpr int i_vlv = 8;
  static constexpr int i_vrv = 9;
  static constexpr int i_vms = 10;
  static constexpr int i_ym = 11;
};

#endif  // SVZERODSOLVER_MODEL_CHAMBERTRISEG_HPP_
