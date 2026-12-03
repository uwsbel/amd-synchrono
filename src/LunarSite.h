#pragma once

#include <functional>
#include <memory>
#include <string>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChContactMaterial.h"
#include "chrono/physics/ChSystem.h"

namespace amd_uw {

struct LunarSiteDesc {
    std::string heightmap;
    double size_m = 1024.0;
    double height_min_m = -25.0;
    double height_max_m = 25.0;
    std::string albedo;
    double albedo_scale = 0.25;
    double albedo_mean = 0.12;
    std::string boulders;
};

bool LoadLunarSiteDesc(const std::string& heightmap_png, LunarSiteDesc& desc);

using BoulderFilter = std::function<bool(double x, double y, double r)>;
std::shared_ptr<chrono::ChBody> AddSiteBoulders(chrono::ChSystem* system,
                                                const std::string& path,
                                                std::shared_ptr<chrono::ChContactMaterial> collision_material,
                                                double collision_radius = 100.0,
                                                const BoulderFilter& keep = {});

}
