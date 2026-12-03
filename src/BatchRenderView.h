#pragma once

#include <memory>
#include <string>
#include <vector>

#include "chrono/core/ChVector3.h"
#include "chrono/physics/ChSystem.h"

#include "LunarSite.h"

namespace amd_uw {

struct GroundNode {
    double x, y;
    float z;
};

struct BatchRenderSettings {
    unsigned int width = 1920;
    unsigned int height = 1080;
    double horizontal_fov = 1.0471975511965976;
    chrono::ChVector3d camera_position{-100.0, 30.0, 30.0};
    chrono::ChVector3d camera_target{30.0, 0.0, 5.0};
    double frame_rate = 30.0;
    double start_time = 0.0;
    std::string frame_dir;
    int max_frames = -1;
    bool viewer = true;
    double sun_azimuth_deg = 135.0;
    double sun_elevation_deg = 18.0;
    double sun_lux = 131000.0;
    double exposure = 0.0;
    int pixel_samples = 4;
    double ground_tile_m = 6.0;
    float ground_normal_strength = 1.0f;
    float site_albedo_strength = 1.0f;
    bool ground_hex_tiling = true;
    float soil_darkening = 0.6f;
    bool terrain_hapke = true;
};

class BatchRenderView {
  public:
    explicit BatchRenderView(const BatchRenderSettings& settings);
    ~BatchRenderView();
    BatchRenderView(const BatchRenderView&) = delete;
    BatchRenderView& operator=(const BatchRenderView&) = delete;

    void SetTerrain(const LunarSiteDesc& site);

    void Update(chrono::ChSystem& system, double time);

    void DeformGround(const std::vector<GroundNode>& nodes, double spacing);
    void ReserveGround(const std::vector<GroundNode>& nodes, double spacing);
    size_t NumSoilPatches() const;

    void SetCamera(const chrono::ChVector3d& eye, const chrono::ChVector3d& target);
    void SetFov(double horizontal_fov);

    void Hold(chrono::ChSystem& system);

    bool IsOk() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> m;
};

}
