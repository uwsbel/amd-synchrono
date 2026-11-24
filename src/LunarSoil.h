#pragma once

namespace amd_uw {

// Shared lunar-regolith analogue parameters for the rover and arm practice scene.
inline constexpr double scm_bekker_kphi = 2.8e6;     // frictional modulus [Pa/m^n]
inline constexpr double scm_bekker_kc = 14e3;        // cohesive modulus [Pa/m^(n-1)]
inline constexpr double scm_bekker_n = 1.0;          // sinkage exponent
inline constexpr double scm_mohr_cohesion = 1000.0;  // cohesion for shear failure [Pa]
inline constexpr double scm_mohr_friction = 35.0;    // friction angle for shear failure [deg]
inline constexpr double scm_janosi_shear = 0.02;     // Janosi-Hanamoto shear parameter [m]
inline constexpr double scm_elastic_k = 2e8;         // elastic stiffness [Pa/m]
inline constexpr double scm_damping_r = 3e4;         // vertical damping [Pa.s/m]

}  // namespace amd_uw
