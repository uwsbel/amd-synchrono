#include "LunarSite.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/collision/ChCollisionShapeConvexHull.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"

#include "MaterialUtils.h"

namespace amd_uw {

namespace {

using chrono::ChVector3d;
using chrono::ChVector3i;

void CreaseNormals(chrono::ChTriangleMeshConnected& mesh, double crease_deg) {
    const auto& verts = mesh.GetCoordsVertices();
    const auto& faces = mesh.GetIndicesVertices();
    std::vector<ChVector3d> face_n(faces.size());
    std::vector<std::vector<int>> around(verts.size());
    for (size_t f = 0; f < faces.size(); ++f) {
        const auto& t = faces[f];
        face_n[f] = Vcross(verts[t[1]] - verts[t[0]], verts[t[2]] - verts[t[0]]).GetNormalized();
        for (int k = 0; k < 3; ++k)
            around[t[k]].push_back(int(f));
    }
    const double cos_crease = std::cos(crease_deg * chrono::CH_PI / 180.0);
    auto& normals = mesh.GetCoordsNormals();
    auto& n_idx = mesh.GetIndicesNormals();
    normals.clear();
    n_idx.assign(faces.size(), ChVector3i(0, 0, 0));
    for (size_t f = 0; f < faces.size(); ++f) {
        for (int k = 0; k < 3; ++k) {
            ChVector3d n(0, 0, 0);
            for (int g : around[faces[f][k]])
                if (face_n[g].Dot(face_n[f]) > cos_crease)
                    n += face_n[g];
            n_idx[f][k] = int(normals.size());
            normals.push_back(n.GetNormalized());
        }
    }
}

}

std::shared_ptr<chrono::ChBody> AddSiteBoulders(chrono::ChSystem* system,
                                                const std::string& path,
                                                std::shared_ptr<chrono::ChContactMaterial> collision_material,
                                                double collision_radius,
                                                const BoulderFilter& keep) {
    std::ifstream in(path);
    if (!in)
        return nullptr;

    std::vector<std::shared_ptr<chrono::ChTriangleMeshConnected>> protos;
    auto body = chrono_types::make_shared<chrono::ChBody>();
    body->SetName("site_boulders");
    body->SetFixed(true);
    const auto material = CreateRockHapkeMaterial(0.45f, 2.0f);
    int placed = 0;
    int colliding = 0;
    int dropped = 0;
    std::vector<double> proto_radius;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream s(line);
        std::string tag;
        s >> tag;
        if (tag == "P") {
            int id = 0, nv = 0, nt = 0;
            s >> id >> nv >> nt;
            auto mesh = chrono_types::make_shared<chrono::ChTriangleMeshConnected>();
            auto& verts = mesh->GetCoordsVertices();
            auto& faces = mesh->GetIndicesVertices();
            verts.reserve(nv);
            faces.reserve(nt);
            for (int i = 0; i < nv + nt && std::getline(in, line); ++i) {
                std::istringstream r(line);
                char c = 0;
                r >> c;
                if (c == 'v') {
                    double x, y, z;
                    r >> x >> y >> z;
                    verts.emplace_back(x, y, z);
                } else {
                    int a, b, d;
                    r >> a >> b >> d;
                    faces.emplace_back(a, b, d);
                }
            }
            CreaseNormals(*mesh, 25.0);
            if (int(protos.size()) <= id)
                protos.resize(id + 1);
            protos[id] = mesh;
            if (int(proto_radius.size()) <= id)
                proto_radius.resize(id + 1, 0.0);
            for (const auto& v : mesh->GetCoordsVertices())
                proto_radius[id] = std::max(proto_radius[id], std::hypot(v.x(), v.y()));
        } else if (tag == "B") {
            int id = 0;
            double t[3], q[4], sc[3];
            s >> id >> t[0] >> t[1] >> t[2] >> q[0] >> q[1] >> q[2] >> q[3] >> sc[0] >> sc[1] >> sc[2];
            if (!s || id < 0 || id >= int(protos.size()) || !protos[id])
                continue;
            const chrono::ChFramed frame(ChVector3d(t[0], t[1], t[2]), chrono::ChQuaterniond(q[0], q[1], q[2], q[3]));
            const ChVector3d scale(sc[0], sc[1], sc[2]);
            if (keep && !keep(t[0], t[1], proto_radius[id] * std::max({sc[0], sc[1], sc[2]}))) {
                ++dropped;
                continue;
            }

            auto shape = chrono_types::make_shared<chrono::ChVisualShapeTriangleMesh>();
            shape->SetMesh(protos[id]);
            shape->SetScale(scale);
            shape->AddMaterial(material);
            body->AddVisualShape(shape, frame);

            if (collision_material && std::hypot(t[0], t[1]) <= collision_radius) {
                auto rock = chrono_types::make_shared<chrono::ChBody>();
                rock->SetName("site_boulder_" + std::to_string(placed));
                rock->SetFixed(true);
                rock->SetPos(frame.GetPos());
                std::vector<ChVector3d> points;
                points.reserve(protos[id]->GetCoordsVertices().size());
                for (const auto& p : protos[id]->GetCoordsVertices())
                    points.push_back(frame.GetRot().Rotate(p * scale));
                rock->AddCollisionShape(
                    chrono_types::make_shared<chrono::ChCollisionShapeConvexHull>(collision_material, points));
                rock->EnableCollision(true);
                system->AddBody(rock);
                ++colliding;
            }
            ++placed;
        }
    }
    if (placed == 0)
        return nullptr;
    body->EnableCollision(false);
    system->AddBody(body);
    std::cout << "[LunarSite] " << placed << " boulders from " << path << ", " << colliding
              << " of them colliding (convex hulls)";
    if (dropped)
        std::cout << ", " << dropped << " left out of the vehicles' way";
    std::cout << std::endl;
    return body;
}

namespace {

bool JsonNumber(const std::string& text, const std::string& key, double& value) {
    const std::string quoted = "\"" + key + "\"";
    const size_t at = text.find(quoted);
    if (at == std::string::npos)
        return false;
    const size_t colon = text.find(':', at + quoted.size());
    if (colon == std::string::npos)
        return false;
    return std::sscanf(text.c_str() + colon + 1, " %lf", &value) == 1;
}

std::string Sibling(const std::filesystem::path& base, const std::string& name) {
    const std::filesystem::path p = base.parent_path() / name;
    return std::filesystem::exists(p) ? p.string() : std::string();
}

}

bool LoadLunarSiteDesc(const std::string& heightmap_png, LunarSiteDesc& desc) {
    desc.heightmap = heightmap_png;
    const std::filesystem::path png(heightmap_png);
    std::filesystem::path json = png;
    json.replace_extension(".json");
    std::ifstream in(json);
    if (!in)
        return false;
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    JsonNumber(text, "size_m", desc.size_m);
    JsonNumber(text, "height_min_m", desc.height_min_m);
    JsonNumber(text, "height_max_m", desc.height_max_m);
    JsonNumber(text, "albedo_scale", desc.albedo_scale);
    JsonNumber(text, "albedo_mean", desc.albedo_mean);
    desc.albedo = Sibling(png, png.stem().string() + "_albedo.png");
    desc.boulders = Sibling(png, png.stem().string() + "_boulders.txt");
    return true;
}

}
