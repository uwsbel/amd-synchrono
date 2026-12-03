#include "BatchRenderView.h"

#include "MaterialUtils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <iostream>
#include <unordered_map>
#include <vector>

#include "chrono/assets/ChVisualMaterial.h"
#include "chrono/assets/ChVisualShapeBox.h"
#include "chrono/assets/ChVisualShapeCapsule.h"
#include "chrono/assets/ChVisualShapeCylinder.h"
#include "chrono/assets/ChVisualShapeEllipsoid.h"
#include "chrono/assets/ChVisualShapeModelFile.h"
#include "chrono/assets/ChVisualShapeSphere.h"
#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"
#include "chrono/physics/ChBody.h"
#include "chrono_thirdparty/stb/stb.h"
#include "chrono_thirdparty/stb/stb_image.h"
#include "chrono_thirdparty/stb/stb_image_write.h"

#include "chrono_batch_render/render/render_output.h"
#include "chrono_batch_render/render/renderer.h"
#include "chrono_batch_render/scene/rotation.h"
#include "chrono_batch_render/scene/scene.h"
#ifdef AMD_UW_BATCH_RENDER_VIEWER
#include "chrono_batch_render/app/viewer/viewer.h"
#endif

namespace amd_uw {

namespace br = chrono::batch_render;
using chrono::ChVector3d;

namespace {

constexpr const char* kProduct = "/Render/View";

br::Double3 ToDouble3(const ChVector3d& v) {
    return {v.x(), v.y(), v.z()};
}

br::Float3 ToFloat3(const ChVector3d& v) {
    return {float(v.x()), float(v.y()), float(v.z())};
}

br::Quatd ToQuatd(const chrono::ChQuaterniond& q) {
    return {q.e1(), q.e2(), q.e3(), q.e0()};
}

br::Float3 ToFloat3(const chrono::ChColor& c) {
    return {c.R, c.G, c.B};
}

}

struct BatchRenderView::Impl {
    BatchRenderSettings settings;
    br::Ref<br::Scene> scene;
    std::unique_ptr<br::Renderer> renderer;
#ifdef AMD_UW_BATCH_RENDER_VIEWER
    std::unique_ptr<br::app::Viewer> viewer;
#endif

    struct BodyEntry {
        std::weak_ptr<chrono::ChBody> body;
        br::Prim xform;
        bool has_xform = false;
        size_t shapes = 0;
    };
    std::unordered_map<const chrono::ChBody*, BodyEntry> bodies;
    std::unordered_map<const chrono::ChVisualMaterial*, std::string> materials;
    std::vector<std::shared_ptr<chrono::ChVisualMaterial>> material_refs;
    uint64_t next_id = 0;

    double next_frame_time = 0.0;
    int frames_written = 0;
    bool done = false;

    br::Prim DefineShader(const std::string& path, const char* id) {
        return scene->Define<br::Shader>(path, {.id = id});
    }

    br::Prim DefineTexture(const std::string& path, const std::string& file, bool raw) {
        const br::Prim texture = DefineShader(path, "UsdUVTexture");
        texture.Set(br::UsdUVTexture::kFile, file);
        texture.Set(br::UsdUVTexture::kWrapS, br::TextureWrapMode::Repeat);
        texture.Set(br::UsdUVTexture::kWrapT, br::TextureWrapMode::Repeat);
        if (raw)
            texture.Set(br::UsdUVTexture::kSourceColorSpace, br::TextureColorSpace::Raw);
        return texture;
    }

    br::Prim DefineNormalMap(const std::string& path, const std::string& file) {
        const br::Prim texture = DefineTexture(path, file, true);
        texture.Set(br::UsdUVTexture::kScale, br::Float4{2, 2, 2, 1});
        texture.Set(br::UsdUVTexture::kBias, br::Float4{-1, -1, -1, 0});
        return texture;
    }

    double MeanLinear(const std::string& file) {
        STB image;
        if (!image.ReadFromFile(file, 1))
            return 0.0;
        double sum = 0;
        size_t count = 0;
        for (int j = 0; j < image.GetHeight(); j += 4) {
            for (int i = 0; i < image.GetWidth(); i += 4) {
                const double v = image.Gray(i, j) / double(image.GetRange());
                sum += v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
                ++count;
            }
        }
        return count ? sum / count : 0.0;
    }

    std::unordered_map<std::string, double> mean_linear;

    double CachedMeanLinear(const std::string& file) {
        auto it = mean_linear.find(file);
        if (it == mean_linear.end())
            it = mean_linear.emplace(file, MeanLinear(file)).first;
        return it->second;
    }

    br::Prim DefineHapke(const std::string& path, float w, float b, float c, float bs0, float hs, float phi,
                         float theta_deg) {
        const br::Prim surface = DefineShader(path, "HapkeSurface");
        surface.Set(br::HapkeSurface::kAlbedo, br::Float3{w, w, w});
        surface.Set(br::HapkeSurface::kB, b);
        surface.Set(br::HapkeSurface::kC, c);
        surface.Set(br::HapkeSurface::kBs0, bs0);
        surface.Set(br::HapkeSurface::kHs, hs);
        surface.Set(br::HapkeSurface::kPhi, phi);
        surface.Set(br::HapkeSurface::kThetaBar, theta_deg);
        return surface;
    }

    std::string MaterialFor(const std::shared_ptr<chrono::ChVisualMaterial>& mat) {
        auto found = materials.find(mat.get());
        if (found != materials.end())
            return found->second;
        const std::string path = "/Looks/m" + std::to_string(materials.size());
        const br::Prim material = scene->Define<br::Material>(path);
        br::Prim surface;
        const std::string& kd = mat->GetKdTexture();
        const std::string& normal = mat->GetNormalMapTexture();
        const bool has_kd = !kd.empty() && std::filesystem::exists(kd);
        const bool has_normal = !normal.empty() && std::filesystem::exists(normal);
        if (mat->GetBSDF() == BSDFType::HAPKE) {
            const float w = mat->GetHapkeW();
            surface = DefineHapke(path + "/Surface", w, mat->GetHapkeB(), mat->GetHapkeC(), mat->GetHapkeBs0(),
                                  mat->GetHapkeHs(), mat->GetHapkePhi(),
                                  float(mat->GetHapkeRoughness() * 180.0 / chrono::CH_PI));
            if (has_kd || has_normal) {
                const br::Prim placement = DefineShader(path + "/Placement", "TexturePlacement");
                placement.Set(br::TexturePlacement::kProjection, br::TextureProjection::Triplanar);
                placement.Set(br::TexturePlacement::kProjectionSpace, br::TextureSpace::Object);
                placement.Set(br::TexturePlacement::kTileSize, std::max(0.01f, mat->GetTextureScale().x()));
                if (has_kd) {
                    const br::Prim tex = DefineTexture(path + "/Kd", kd, false);
                    const double mean = CachedMeanLinear(kd);
                    const float k = mean > 0 ? float(w / mean) : 1.0f;
                    tex.Set(br::UsdUVTexture::kScale, br::Float4{k, k, k, 1});
                    tex.Connect("st", placement, "st");
                    surface.Connect("albedo", tex, "g");
                }
                if (has_normal) {
                    const br::Prim tex = DefineNormalMap(path + "/Normal", normal);
                    tex.Connect("st", placement, "st");
                    surface.Connect("normal", tex, "rgb");
                }
            }
        } else {
            surface = DefineShader(path + "/Surface", "UsdPreviewSurface");
            surface.Set(br::UsdPreviewSurface::kDiffuseColor, ToFloat3(mat->GetDiffuseColor()));
            surface.Set(br::UsdPreviewSurface::kRoughness, std::clamp(mat->GetRoughness(), 0.05f, 1.0f));
            surface.Set(br::UsdPreviewSurface::kMetallic, mat->GetMetallic());
            surface.Set(br::UsdPreviewSurface::kOpacity, mat->GetOpacity());
            if (has_kd) {
                const br::Prim tex = DefineTexture(path + "/Kd", kd, false);
                surface.Connect("diffuseColor", tex, "rgb");
            }
        }
        material.Connect("surface", surface, "surface");
        materials.emplace(mat.get(), path);
        material_refs.push_back(mat);
        return path;
    }

    void DefineTriangleMesh(const std::string& path,
                            const chrono::ChTriangleMeshConnected& mesh,
                            const ChVector3d& scale,
                            const std::vector<std::shared_ptr<chrono::ChVisualMaterial>>& mats,
                            const chrono::ChColor& color,
                            const br::Double3& translate,
                            const br::Quatd& orient) {
        const auto& verts = mesh.GetCoordsVertices();
        const auto& faces = mesh.GetIndicesVertices();
        const auto& normals = mesh.GetCoordsNormals();
        const auto& n_idx = mesh.GetIndicesNormals();
        const auto& uvs = mesh.GetCoordsUV();
        const auto& uv_idx = mesh.GetIndicesUV();
        const auto& mat_idx = mesh.GetIndicesMaterials();
        if (verts.empty() || faces.empty())
            return;
        const bool has_normals = !normals.empty() && n_idx.size() == faces.size();
        const bool has_uv = !uvs.empty() && uv_idx.size() == faces.size();
        const bool per_face_mats = mats.size() > 1 && mat_idx.size() == faces.size();
        const size_t parts = per_face_mats ? mats.size() : 1;

        std::vector<br::Float3> points;
        points.reserve(verts.size());
        for (const auto& v : verts)
            points.push_back({float(v.x() * scale.x()), float(v.y() * scale.y()), float(v.z() * scale.z())});

        for (size_t part = 0; part < parts; ++part) {
            br::Mesh::Desc desc;
            desc.translate = translate;
            desc.orient = orient;
            desc.points = points;
            desc.subdivisionScheme = br::SubdivisionScheme::None;
            std::vector<br::Float2> st;
            for (size_t f = 0; f < faces.size(); ++f) {
                if (per_face_mats && size_t(mat_idx[f]) != part)
                    continue;
                for (int k = 0; k < 3; ++k) {
                    desc.faceVertexIndices.push_back(faces[f][k]);
                    if (has_normals)
                        desc.normals.push_back(ToFloat3(normals[n_idx[f][k]]));
                    if (has_uv) {
                        const auto& uv = uvs[uv_idx[f][k]];
                        st.push_back({float(uv.x()), float(uv.y())});
                    }
                }
                desc.faceVertexCounts.push_back(3);
            }
            if (desc.faceVertexCounts.empty())
                continue;
            if (has_uv)
                desc.primvars.push_back(br::Primvar::Create("st", br::Interpolation::FaceVarying, st));
            if (!mats.empty())
                desc.materialBinding = {MaterialFor(mats[std::min(part, mats.size() - 1)])};
            else
                desc.displayColor = ToFloat3(color);
            if (has_normals)
                desc.normalsInterpolation = br::Interpolation::FaceVarying;
            scene->Define<br::Mesh>(parts > 1 ? path + "_" + std::to_string(part) : path, desc);
        }
    }

    void DefineShape(const std::string& path, const chrono::ChVisualShapeInstance& instance) {
        const auto& shape = instance.shape;
        if (!shape || !shape->IsVisible())
            return;
        const br::Double3 translate = ToDouble3(instance.frame.GetPos());
        const br::Quatd orient = ToQuatd(instance.frame.GetRot());
        const auto& mats = shape->GetMaterials();
        const chrono::ChColor color = shape->GetColor();
        std::vector<std::string> binding;
        if (!mats.empty())
            binding = {MaterialFor(mats[0])};
        const br::Float3 display = ToFloat3(color);

        if (auto mesh_shape = std::dynamic_pointer_cast<chrono::ChVisualShapeTriangleMesh>(shape)) {
            if (auto mesh = mesh_shape->GetMesh())
                DefineTriangleMesh(path, *mesh, mesh_shape->GetScale(), mats, color, translate, orient);
        } else if (auto model = std::dynamic_pointer_cast<chrono::ChVisualShapeModelFile>(shape)) {
            auto mesh = chrono::ChTriangleMeshConnected::CreateFromWavefrontFile(model->GetFilename(), true, true);
            if (mesh)
                DefineTriangleMesh(path, *mesh, model->GetScale(), mats, color, translate, orient);
        } else if (auto box = std::dynamic_pointer_cast<chrono::ChVisualShapeBox>(shape)) {
            scene->Define<br::Cube>(path, {.materialBinding = binding,
                                           .translate = translate,
                                           .orient = orient,
                                           .scale = ToFloat3(box->GetLengths()),
                                           .displayColor = display,
                                           .size = 1.0});
        } else if (auto sphere = std::dynamic_pointer_cast<chrono::ChVisualShapeSphere>(shape)) {
            scene->Define<br::Sphere>(path, {.materialBinding = binding,
                                             .translate = translate,
                                             .orient = orient,
                                             .displayColor = display,
                                             .radius = float(sphere->GetRadius())});
        } else if (auto ell = std::dynamic_pointer_cast<chrono::ChVisualShapeEllipsoid>(shape)) {
            scene->Define<br::Sphere>(path, {.materialBinding = binding,
                                             .translate = translate,
                                             .orient = orient,
                                             .scale = ToFloat3(ell->GetSemiaxes()),
                                             .displayColor = display,
                                             .radius = 1.0f});
        } else if (auto cyl = std::dynamic_pointer_cast<chrono::ChVisualShapeCylinder>(shape)) {
            scene->Define<br::Cylinder>(path, {.materialBinding = binding,
                                               .translate = translate,
                                               .orient = orient,
                                               .displayColor = display,
                                               .radius = float(cyl->GetRadius()),
                                               .height = float(cyl->GetHeight()),
                                               .axis = br::Axis::Z});
        } else if (auto cap = std::dynamic_pointer_cast<chrono::ChVisualShapeCapsule>(shape)) {
            scene->Define<br::Capsule>(path, {.materialBinding = binding,
                                              .translate = translate,
                                              .orient = orient,
                                              .displayColor = display,
                                              .radius = float(cap->GetRadius()),
                                              .height = float(cap->GetHeight()),
                                              .axis = br::Axis::Z});
        }
    }

    void DefineBody(const std::shared_ptr<chrono::ChBody>& body, BodyEntry& entry) {
        const auto& model = body->GetVisualModel();
        entry.shapes = model ? model->GetShapeInstances().size() : 0;
        if (entry.shapes == 0)
            return;
        const std::string path = "/World/Bodies/b" + std::to_string(next_id++);
        const chrono::ChFrame<> frame = body->GetVisualModelFrame();
        entry.xform = scene->Define<br::Xform>(path, {.translate = ToDouble3(frame.GetPos()),
                                                      .orient = ToQuatd(frame.GetRot())});
        entry.has_xform = true;
        const auto& shapes = model->GetShapeInstances();
        for (size_t i = 0; i < shapes.size(); ++i)
            DefineShape(path + "/s" + std::to_string(i), shapes[i]);
    }

    void SyncBodies(chrono::ChSystem& system) {
        for (const auto& body : system.GetBodies()) {
            auto it = bodies.find(body.get());
            const auto& model = body->GetVisualModel();
            const size_t shapes = model ? model->GetShapeInstances().size() : 0;
            if (it != bodies.end() && it->second.body.lock() == body && it->second.shapes == shapes) {
                if (it->second.has_xform) {
                    const chrono::ChFrame<> frame = body->GetVisualModelFrame();
                    it->second.xform.Set(br::Xformable::kTranslate, ToDouble3(frame.GetPos()));
                    it->second.xform.Set(br::Xformable::kOrient, ToQuatd(frame.GetRot()));
                }
                continue;
            }
            if (it != bodies.end() && it->second.has_xform)
                scene->Remove(it->second.xform);
            BodyEntry entry;
            entry.body = body;
            DefineBody(body, entry);
            bodies[body.get()] = entry;
        }
    }

    std::string ground_note = "untextured";
    br::Prim camera;

    std::unique_ptr<STB> g_albedo;
    double SiteAlbedo(double px, double py) const {
        if (!g_albedo)
            return 1.0;
        const int w = g_albedo->GetWidth(), h = g_albedo->GetHeight();
        const double x = std::clamp(px / (g_nx - 1) * (w - 1), 0.0, w - 1.0);
        const double y = std::clamp(py / (g_ny - 1) * (h - 1), 0.0, h - 1.0);
        const int i = std::min(int(x), w - 2), j = std::min(int(y), h - 2);
        const double fx = x - i, fy = y - j;
        auto g = [&](int a, int b) { return g_albedo->Gray(a, b) / double(g_albedo->GetRange()); };
        return g(i, j) * (1 - fx) * (1 - fy) + g(i + 1, j) * fx * (1 - fy) + g(i, j + 1) * (1 - fx) * fy + g(i + 1, j + 1) * fx * fy;
    }

    struct PatchLook {
        std::string file;
        br::Float2 uv_scale, uv_offset;
        br::Prim* texture;
    };
    void DefineGround(const std::string& path, const LunarSiteDesc& site, PatchLook* soil = nullptr) {
        const float w0 = 0.32357f;
        const br::Prim material = scene->Define<br::Material>(path);
        const br::Prim surface = DefineHapke(path + "/Surface", w0, 0.23955f, 0.30452f, 1.80238f, 0.07145f, 0.3f, 23.4f);
        material.Connect("surface", surface, "surface");
        const bool site_albedo = !site.albedo.empty() && settings.site_albedo_strength > 0;
        const float k_site = site_albedo ? float(w0 * site.albedo_scale / std::max(1e-3, site.albedo_mean)) : w0;
        if (soil) {
            br::TexturePlacement::Desc place;
            place.projection = br::TextureProjection::Uv;
            place.uvPrimvar = "st";
            place.uvScale = soil->uv_scale;
            place.uvOffset = soil->uv_offset;
            const br::Prim placement = scene->Define<br::TexturePlacement>(path + "/Place", place);
            const br::Prim tex = DefineTexture(path + "/SoilAlbedo", soil->file, true);
            tex.Set(br::UsdUVTexture::kWrapS, br::TextureWrapMode::Clamp);
            tex.Set(br::UsdUVTexture::kWrapT, br::TextureWrapMode::Clamp);
            tex.Set(br::UsdUVTexture::kScale, br::Float4{k_site, k_site, k_site, 1});
            tex.Connect("st", placement, "st");
            surface.Connect("albedo", tex, "rgb");
            *soil->texture = tex;
        } else if (site_albedo) {
            const br::Prim tex = DefineTexture(path + "/SiteAlbedo", site.albedo, true);
            tex.Set(br::UsdUVTexture::kScale, br::Float4{k_site, k_site, k_site, 1});
            surface.Connect("albedo", tex, "rgb");
        }
        const std::string diffuse = TextureFile("moon_01_diff_4k.jpg");
        const std::string normal = TextureFile("moon_01_nor_gl_4k.exr");
        const float tile = float(std::max(0.1, settings.ground_tile_m));
        if (diffuse.empty() || normal.empty()) {
            ground_note = "untextured (data/textures not found)";
            return;
        }
        const br::Prim dn = DefineNormalMap(path + "/DetailNormal", normal);
        const br::Prim da = DefineTexture(path + "/DetailAlbedo", diffuse, false);
        const double mean = CachedMeanLinear(diffuse);
        const float k = mean > 0 ? float(0.5 / mean) : 1.0f;
        da.Set(br::UsdUVTexture::kScale, br::Float4{k, k, k, 1});
        surface.Set(br::HapkeSurface::kEnableDetail, true);
        surface.Connect("detailNormal", dn, "rgb");
        surface.Connect("detailAlbedo", da, "g");
        const float repeats = float(site.size_m / tile);
        if (soil) {
            const br::Float2 S{repeats / soil->uv_scale.x, repeats / soil->uv_scale.y};
            surface.Set(br::HapkeSurface::kDetailScale, S);
            surface.Set(br::HapkeSurface::kDetailOffset, br::Float2{-soil->uv_offset.x * S.x, -soil->uv_offset.y * S.y});
        } else {
            surface.Set(br::HapkeSurface::kDetailScale, br::Float2{repeats, repeats});
        }
        surface.Set(br::HapkeSurface::kDetailHexTiling, settings.ground_hex_tiling);
        surface.Set(br::HapkeSurface::kDetailNormalStrength, settings.ground_normal_strength);
        surface.Set(br::HapkeSurface::kDetailAlbedoStrength, 1.0f);
        char note[128];
        std::snprintf(note, sizeof(note), "Moon 01 every %.1f m%s", tile, settings.ground_hex_tiling ? " hex tiled" : "");
        ground_note = note;
    }

    struct Tile {
        br::Prim prim;
        int i0, j0, step, n;
    };
    std::vector<float> g_heights;
    struct Patch {
        br::Prim prim;
        int pi, pj;
        std::vector<float> z;
        std::vector<float> d;
        std::vector<float> base, gx, gy;
        bool dirty = true;
        bool defined = false;
        br::Prim albedo;
        int version = 0;
        bool albedo_dirty = true;
    };
    std::unordered_map<uint64_t, Patch> g_patches;
    int g_patch_px = 0, g_patch_n = 0;
    double g_patch_m = 0, g_patch_d = 0;

    static uint64_t PatchKey(int pi, int pj) { return (uint64_t(uint32_t(pi)) << 32) | uint32_t(pj); }
    int g_nx = 0, g_ny = 0, g_tile_px = 1, g_tiles_x = 1;
    double g_dx = 1, g_dy = 1, g_size = 0;
    std::vector<Tile> g_tiles;
    std::vector<char> g_dirty;

    double GroundHeight(int i, int j) const {
        i = std::clamp(i, 0, g_nx - 1);
        j = std::clamp(j, 0, g_ny - 1);
        return g_heights[size_t(j) * g_nx + i];
    }

    void TileGeometry(const Tile& t, std::vector<br::Float3>& points, std::vector<br::Float3>& normals) const {
        const int n = t.n, step = t.step;
        points.clear();
        normals.clear();
        points.reserve(size_t(n + 1) * (n + 1) + 4 * (n + 1));
        normals.reserve(points.capacity());
        for (int r = 0; r <= n; ++r) {
            for (int c = 0; c <= n; ++c) {
                const int i = t.i0 + c * step;
                const int j = t.j0 + r * step;
                points.push_back({float(-g_size / 2 + i * g_dx), float(g_size / 2 - j * g_dy), float(GroundHeight(i, j) - (Sunk(i, j) ? 1.0 : 0.0))});
                const double dzdx = (GroundHeight(i + step, j) - GroundHeight(i - step, j)) / (2 * step * g_dx);
                const double dzdy = (GroundHeight(i, j - step) - GroundHeight(i, j + step)) / (2 * step * g_dy);
                const double len = std::sqrt(dzdx * dzdx + dzdy * dzdy + 1);
                normals.push_back({float(-dzdx / len), float(-dzdy / len), float(1 / len)});
            }
        }
        auto vid = [n](int c, int r) { return size_t(r) * (n + 1) + c; };
        auto skirt = [&](auto edge_vertex) {
            for (int k = 0; k <= n; ++k) {
                const size_t v = edge_vertex(k);
                br::Float3 p = points[v];
                p.z -= 1.5f;
                points.push_back(p);
                normals.push_back(normals[v]);
            }
        };
        skirt([&](int k) { return vid(k, 0); });
        skirt([&](int k) { return vid(k, n); });
        skirt([&](int k) { return vid(0, k); });
        skirt([&](int k) { return vid(n, k); });
    }

    void BaseSample(double x, double y, double& z, double& gx, double& gy) const {
        const double px = std::clamp((x + g_size / 2) / g_dx, 0.0, g_nx - 1.0);
        const double py = std::clamp((g_size / 2 - y) / g_dy, 0.0, g_ny - 1.0);
        const int tiles_y = int(g_tiles.size()) / g_tiles_x;
        const int ti = std::min(int(px) / g_tile_px, g_tiles_x - 1), tj = std::min(int(py) / g_tile_px, tiles_y - 1);
        const Tile& t = g_tiles[size_t(tj) * g_tiles_x + ti];
        const int s = t.step;
        const int qc = std::min(int((px - t.i0) / s), t.n - 1), qr = std::min(int((py - t.j0) / s), t.n - 1);
        const int i = t.i0 + qc * s, j = t.j0 + qr * s;
        const double u = (px - i) / s, v = (py - j) / s;
        struct V { double z, nx, ny, nz; };
        auto vert = [&](int vi, int vj) {
            const double dzdx = (GroundHeight(vi + s, vj) - GroundHeight(vi - s, vj)) / (2 * s * g_dx);
            const double dzdy = (GroundHeight(vi, vj - s) - GroundHeight(vi, vj + s)) / (2 * s * g_dy);
            const double len = std::sqrt(dzdx * dzdx + dzdy * dzdy + 1);
            return V{GroundHeight(vi, vj), -dzdx / len, -dzdy / len, 1 / len};
        };
        const V A = vert(i, j), B = vert(i + s, j), C = vert(i, j + s), D = vert(i + s, j + s);
        double wa, wb, wc, wd;
        if (u + v <= 1) {
            wa = 1 - u - v, wb = u, wc = v, wd = 0;
        } else {
            wa = 0, wb = 1 - v, wc = 1 - u, wd = u + v - 1;
        }
        z = wa * A.z + wb * B.z + wc * C.z + wd * D.z;
        const double nx = wa * A.nx + wb * B.nx + wc * C.nx + wd * D.nx;
        const double ny = wa * A.ny + wb * B.ny + wc * C.ny + wd * D.ny;
        const double nz = wa * A.nz + wb * B.nz + wc * C.nz + wd * D.nz;
        gx = -nx / nz;
        gy = -ny / nz;
    }
    double BaseZ(double x, double y) const {
        double z, gx, gy;
        BaseSample(x, y, z, gx, gy);
        return z;
    }

    bool Sunk(int i, int j) const {
        if (g_patches.empty())
            return false;
        const int px = g_patch_px;
        const int i_lo = (i % px == 0) ? i / px - 1 : i / px, i_hi = i / px;
        const int j_lo = (j % px == 0) ? j / px - 1 : j / px, j_hi = j / px;
        for (int pj = j_lo; pj <= j_hi; ++pj)
            for (int pi = i_lo; pi <= i_hi; ++pi)
                if (!g_patches.count(PatchKey(pi, pj)))
                    return false;
        return true;
    }

    void MarkTiles(int i0, int j0, int i1, int j1) {
        const int tiles_y = int(g_tiles.size()) / g_tiles_x;
        for (int tj = std::max(0, (j0 - 1) / g_tile_px); tj <= std::min(tiles_y - 1, (j1 + 1) / g_tile_px); ++tj)
            for (int ti = std::max(0, (i0 - 1) / g_tile_px); ti <= std::min(g_tiles_x - 1, (i1 + 1) / g_tile_px); ++ti)
                g_dirty[size_t(tj) * g_tiles_x + ti] = 1;
    }

    Patch& PatchAt(int pi, int pj) {
        auto [it, added] = g_patches.try_emplace(PatchKey(pi, pj));
        Patch& patch = it->second;
        if (added) {
            patch.pi = pi;
            patch.pj = pj;
            const int n = g_patch_n;
            patch.z.resize(size_t(n + 1) * (n + 1));
            patch.d.assign(size_t(n + 1) * (n + 1), 0.0f);
            const double x0 = -g_size / 2 + pi * g_patch_m, y0 = g_size / 2 - pj * g_patch_m;
            patch.base.resize(patch.z.size());
            patch.gx.resize(patch.z.size());
            patch.gy.resize(patch.z.size());
            for (int r = 0; r <= n; ++r) {
                for (int c = 0; c <= n; ++c) {
                    const size_t k = size_t(r) * (n + 1) + c;
                    double z, gx, gy;
                    BaseSample(x0 + c * g_patch_d, y0 - r * g_patch_d, z, gx, gy);
                    patch.z[k] = patch.base[k] = float(z);
                    patch.gx[k] = float(gx);
                    patch.gy[k] = float(gy);
                }
            }
            MarkTiles(pi * g_patch_px, pj * g_patch_px, (pi + 1) * g_patch_px, (pj + 1) * g_patch_px);
        }
        return patch;
    }

    void DeformGround(const std::vector<GroundNode>& nodes, double spacing, bool reserve = false) {
        if (g_heights.empty() || nodes.empty())
            return;
        if (g_dirty.size() != g_tiles.size())
            g_dirty.assign(g_tiles.size(), 0);
        if (g_patch_px == 0) {
            g_patch_px = std::max(1, int(std::lround(4.0 / g_dx)));
            g_patch_m = g_patch_px * g_dx;
            g_patch_n = std::max(1, int(std::lround(g_patch_m / spacing)));
            g_patch_d = g_patch_m / g_patch_n;
            std::cout << "[BatchRenderView] soil patches " << g_patch_m << " m, " << g_patch_n << "x" << g_patch_n
                      << " cells of " << g_patch_d << " m\n";
        }
        const int max_pi = (g_nx - 1) / g_patch_px - 1, max_pj = (g_ny - 1) / g_patch_px - 1;
        for (const GroundNode& node : nodes) {
            const double u = (node.x + g_size / 2) / g_patch_d;
            const double v = (g_size / 2 - node.y) / g_patch_d;
            const long cu = std::lround(u), cv = std::lround(v);
            if (std::abs(u - cu) > 0.25 || std::abs(v - cv) > 0.25)
                continue;
            const int n = g_patch_n;
            const int pi0 = int(cu / n), pj0 = int(cv / n);
            if (reserve) {
                for (int pj = pj0 - (cv % n == 0 ? 1 : 0); pj <= pj0; ++pj)
                    for (int pi = pi0 - (cu % n == 0 ? 1 : 0); pi <= pi0; ++pi)
                        if (pi >= 0 && pj >= 0 && pi <= max_pi && pj <= max_pj)
                            PatchAt(pi, pj);
                continue;
            }
            const double moved = std::abs(node.z - BaseZ(node.x, node.y));
            const float dist = float(std::clamp((moved - 0.003) / 0.017, 0.0, 1.0));
            for (int pj = pj0 - (cv % n == 0 ? 1 : 0); pj <= pj0; ++pj) {
                for (int pi = pi0 - (cu % n == 0 ? 1 : 0); pi <= pi0; ++pi) {
                    if (pi < 0 || pj < 0 || pi > max_pi || pj > max_pj)
                        continue;
                    Patch& patch = PatchAt(pi, pj);
                    const int c = int(cu - long(pi) * n), r = int(cv - long(pj) * n);
                    patch.z[size_t(r) * (n + 1) + c] = node.z;
                    float& pd = patch.d[size_t(r) * (n + 1) + c];
                    if (dist > pd) {
                        pd = dist;
                        patch.albedo_dirty = true;
                    }
                    patch.dirty = true;
                    const bool albedo = patch.albedo_dirty;
                    for (int dj = (r <= 1 ? -1 : 0); dj <= (r >= n - 1 ? 1 : 0); ++dj) {
                        for (int di = (c <= 1 ? -1 : 0); di <= (c >= n - 1 ? 1 : 0); ++di) {
                            if (di == 0 && dj == 0)
                                continue;
                            const auto it = g_patches.find(PatchKey(pi + di, pj + dj));
                            if (it == g_patches.end())
                                continue;
                            it->second.dirty = true;
                            it->second.albedo_dirty |= albedo;
                        }
                    }
                }
            }
        }
    }

    bool SoilNode(const Patch& p, int c, int r, double& dz, double& d) const {
        const int n = g_patch_n;
        const Patch* q = &p;
        if (c < 0 || r < 0 || c > n || r > n) {
            const int di = c < 0 ? -1 : (c > n ? 1 : 0), dj = r < 0 ? -1 : (r > n ? 1 : 0);
            const auto it = g_patches.find(PatchKey(p.pi + di, p.pj + dj));
            if (it == g_patches.end()) {
                dz = d = 0.0;
                return false;
            }
            q = &it->second;
            c -= di * n;
            r -= dj * n;
        }
        const size_t k = size_t(r) * (n + 1) + c;
        dz = double(q->z[k]) - q->base[k];
        d = q->d[k];
        return true;
    }

    void PatchGeometry(const Patch& p, std::vector<br::Float3>& points, std::vector<br::Float3>& normals) const {
        const int n = g_patch_n;
        const double x0 = -g_size / 2 + p.pi * g_patch_m, y0 = g_size / 2 - p.pj * g_patch_m;
        auto dz = [&](int c, int r) {
            double h, d;
            SoilNode(p, c, r, h, d);
            return h;
        };
        points.clear();
        normals.clear();
        for (int r = 0; r <= n; ++r) {
            for (int c = 0; c <= n; ++c) {
                const size_t k = size_t(r) * (n + 1) + c;
                points.push_back({float(x0 + c * g_patch_d), float(y0 - r * g_patch_d), p.z[k]});
                const double gx = p.gx[k] + (dz(c + 1, r) - dz(c - 1, r)) / (2 * g_patch_d);
                const double gy = p.gy[k] + (dz(c, r - 1) - dz(c, r + 1)) / (2 * g_patch_d);
                const double len = std::sqrt(gx * gx + gy * gy + 1);
                normals.push_back({float(-gx / len), float(-gy / len), float(1 / len)});
            }
        }
        auto vid = [n](int c, int r) { return size_t(r) * (n + 1) + c; };
        auto skirt = [&](auto edge_vertex) {
            for (int k = 0; k <= n; ++k) {
                br::Float3 q = points[edge_vertex(k)];
                q.z -= 0.3f;
                points.push_back(q);
                normals.push_back(normals[edge_vertex(k)]);
            }
        };
        skirt([&](int k) { return vid(k, 0); });
        skirt([&](int k) { return vid(k, n); });
        skirt([&](int k) { return vid(0, k); });
        skirt([&](int k) { return vid(n, k); });
    }

    std::vector<br::Primvar> PatchPrimvars(const Patch& p) const {
        const int n = g_patch_n;
        std::vector<br::Float2> st;
        st.reserve(size_t(n + 1) * (n + 1) + 4 * (n + 1));
        for (int r = 0; r <= n; ++r) {
            for (int c = 0; c <= n; ++c) {
                const double pxl = p.pi * g_patch_px + c * g_patch_d / g_dx;
                const double pyl = p.pj * g_patch_px + r * g_patch_d / g_dy;
                st.push_back({float(pxl / (g_nx - 1)), float(1.0 - pyl / (g_ny - 1))});
            }
        }
        auto vid = [n](int c, int r) { return size_t(r) * (n + 1) + c; };
        auto edge = [&](auto vertex) {
            for (int k = 0; k <= n; ++k)
                st.push_back(st[vertex(k)]);
        };
        edge([&](int k) { return vid(k, 0); });
        edge([&](int k) { return vid(k, n); });
        edge([&](int k) { return vid(0, k); });
        edge([&](int k) { return vid(n, k); });
        return {br::Primvar::Create("st", br::Interpolation::Vertex, st)};
    }

    std::string WritePatchAlbedo(Patch& p) {
        const int n = g_patch_n, m = n + 1;
        static const std::filesystem::path dir = [] {
            auto d = std::filesystem::temp_directory_path() / ("amd_uw_soil_" + std::to_string(::getpid()));
            std::filesystem::create_directories(d);
            return d;
        }();
        std::vector<unsigned char> px(size_t(m) * m * 3);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < m; ++c) {
                double sum = 0, wsum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        double h, dd;
                        if (!SoilNode(p, c + dc, r + dr, h, dd) && (c + dc < 0 || r + dr < 0 || c + dc > n || r + dr > n))
                            continue;
                        const double w = (dr == 0 ? 2 : 1) * (dc == 0 ? 2 : 1);
                        sum += w * dd;
                        wsum += w;
                    }
                }
                const double d = sum / wsum;
                const double a = SiteAlbedo(p.pi * g_patch_px + c * g_patch_d / g_dx, p.pj * g_patch_px + r * g_patch_d / g_dy);
                const auto v = (unsigned char)std::lround(255.0 * std::clamp(a * (1.0 - settings.soil_darkening * d), 0.0, 1.0));
                for (int ch = 0; ch < 3; ++ch)
                    px[(size_t(r) * m + c) * 3 + ch] = v;
            }
        }
        const std::string file = (dir / ("p" + std::to_string(p.pi) + "_" + std::to_string(p.pj) + "_" +
                                         std::to_string(p.version++) + ".png")).string();
        stbi_write_png(file.c_str(), m, m, 3, px.data(), m * 3);
        return file;
    }

    void DefinePatch(Patch& p) {
        const int n = g_patch_n;
        br::Mesh::Desc desc;
        std::string look = "/Looks/Regolith";
        if (soil_look) {
            const int m = n + 1;
            const double u0 = p.pi * g_patch_px / double(g_nx - 1);
            const double du = g_patch_d / g_dx / double(g_nx - 1);
            const double v0 = 1.0 - p.pj * g_patch_px / double(g_ny - 1);
            const double dv = g_patch_d / g_dy / double(g_ny - 1);
            PatchLook pl;
            pl.file = WritePatchAlbedo(p);
            pl.uv_scale = {float(1.0 / (du * m)), float(1.0 / (dv * m))};
            pl.uv_offset = {float((0.5 - u0 / du) / m), float(1.0 - (v0 / dv + 0.5) / m)};
            pl.texture = &p.albedo;
            look = "/Looks/Soil/p" + std::to_string(p.pi) + "_" + std::to_string(p.pj);
            DefineGround(look, soil_site, &pl);
            p.albedo_dirty = false;
        }
        desc.materialBinding = {look};
        desc.subdivisionScheme = br::SubdivisionScheme::None;
        desc.normalsInterpolation = br::Interpolation::Vertex;
        PatchGeometry(p, desc.points, desc.normals);
        auto vid = [n](int c, int r) { return int32_t(r * (n + 1) + c); };
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                const int32_t a = vid(c, r), b = vid(c + 1, r), cc = vid(c, r + 1), d = vid(c + 1, r + 1);
                desc.faceVertexIndices.insert(desc.faceVertexIndices.end(), {a, cc, b, b, cc, d});
                desc.faceVertexCounts.insert(desc.faceVertexCounts.end(), {3, 3});
            }
        }
        int32_t base = int32_t((n + 1) * (n + 1));
        auto skirt = [&](auto edge_vertex) {
            for (int k = 0; k < n; ++k) {
                const int32_t e0 = edge_vertex(k), e1 = edge_vertex(k + 1);
                const int32_t s0 = base + k, s1 = base + k + 1;
                desc.faceVertexIndices.insert(desc.faceVertexIndices.end(), {e0, s0, e1, e1, s0, s1});
                desc.faceVertexCounts.insert(desc.faceVertexCounts.end(), {3, 3});
            }
            base += n + 1;
        };
        skirt([&](int k) { return vid(k, 0); });
        skirt([&](int k) { return vid(k, n); });
        skirt([&](int k) { return vid(0, k); });
        skirt([&](int k) { return vid(n, k); });
        desc.primvars = PatchPrimvars(p);
        p.prim = scene->Define<br::Mesh>("/World/Soil/p" + std::to_string(p.pi) + "_" + std::to_string(p.pj), desc);
    }

    void FlushGround() {
        std::vector<br::Float3> points, normals;
        for (size_t k = 0; k < g_dirty.size(); ++k) {
            if (!g_dirty[k])
                continue;
            g_dirty[k] = 0;
            TileGeometry(g_tiles[k], points, normals);
            g_tiles[k].prim.Set(br::Mesh::kPoints, points);
            g_tiles[k].prim.Set(br::Mesh::kNormals, normals);
        }
        for (auto& [key, patch] : g_patches) {
            if (!patch.dirty)
                continue;
            patch.dirty = false;
            if (!patch.defined) {
                patch.defined = true;
                if (!soil_scope) {
                    scene->Define<br::Scope>("/World/Soil");
                    if (soil_look)
                        scene->Define<br::Scope>("/Looks/Soil");
                    soil_scope = true;
                }
                DefinePatch(patch);
                continue;
            }
            PatchGeometry(patch, points, normals);
            patch.prim.Set(br::Mesh::kPoints, points);
            patch.prim.Set(br::Mesh::kNormals, normals);
            if (soil_look && patch.albedo_dirty) {
                patch.albedo_dirty = false;
                patch.albedo.Set(br::UsdUVTexture::kFile, WritePatchAlbedo(patch));
            }
        }
    }
    bool soil_scope = false;
    bool soil_look = false;
    LunarSiteDesc soil_site;

    void BuildTerrain(const LunarSiteDesc& site) {
        STB image;
        if (!image.ReadFromFile(site.heightmap, 1))
            throw std::runtime_error("BatchRenderView: cannot read heightmap " + site.heightmap);
        const int nx = image.GetWidth();
        const int ny = image.GetHeight();
        const double range = image.GetRange();
        const double dx = site.size_m / (nx - 1);
        const double dy = site.size_m / (ny - 1);
        const double hscale = (site.height_max_m - site.height_min_m) / range;
        g_nx = nx;
        g_ny = ny;
        g_dx = dx;
        g_dy = dy;
        g_size = site.size_m;
        g_heights.resize(size_t(nx) * ny);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                g_heights[size_t(j) * nx + i] = float(site.height_min_m + image.Gray(i, j) * hscale);

        scene->Define<br::Scope>("/Looks");
        if (settings.terrain_hapke) {
            DefineGround("/Looks/Regolith", site);
            soil_look = true;
            soil_site = site;
            if (!site.albedo.empty() && settings.site_albedo_strength > 0) {
                g_albedo = std::make_unique<STB>();
                if (!g_albedo->ReadFromFile(site.albedo, 1))
                    g_albedo.reset();
            }
        } else {
            const br::Prim material = scene->Define<br::Material>("/Looks/Regolith");
            const br::Prim surface = DefineShader("/Looks/Regolith/Surface", "UsdPreviewSurface");
            surface.Set(br::UsdPreviewSurface::kDiffuseColor, br::Float3{0.12f, 0.12f, 0.12f});
            surface.Set(br::UsdPreviewSurface::kRoughness, 1.0f);
            material.Connect("surface", surface, "surface");
        }

        int tiles = 16;
        while (tiles > 1 && (nx - 1) % tiles != 0)
            --tiles;
        const int tile_px = (nx - 1) / tiles;
        const int tiles_y = std::max(1, (ny - 1) / tile_px);
        g_tile_px = tile_px;
        g_tiles_x = tiles;
        size_t total_tris = 0;
        for (int ty = 0; ty < tiles_y; ++ty) {
            for (int tx = 0; tx < tiles; ++tx) {
                const int i0 = tx * tile_px;
                const int j0 = ty * tile_px;
                const double cx = -site.size_m / 2 + (i0 + tile_px / 2.0) * dx;
                const double cy = site.size_m / 2 - (j0 + tile_px / 2.0) * dy;
                const double dist = std::hypot(cx, cy);
                int step = dist < 160 ? 1 : dist < 300 ? 2 : dist < 450 ? 4 : 8;
                while (step > 1 && (step * dx > 2.0 || tile_px % step != 0))
                    step /= 2;
                const int n = tile_px / step;
                const Tile tile{br::Prim(), i0, j0, step, n};

                br::Mesh::Desc desc;
                desc.materialBinding = {"/Looks/Regolith"};
                desc.subdivisionScheme = br::SubdivisionScheme::None;
                desc.normalsInterpolation = br::Interpolation::Vertex;
                std::vector<br::Float2> st;
                const size_t grid = size_t(n + 1) * size_t(n + 1);
                desc.points.reserve(grid + 4 * (n + 1));
                desc.normals.reserve(grid + 4 * (n + 1));
                st.reserve(grid + 4 * (n + 1));
                TileGeometry(tile, desc.points, desc.normals);
                for (int r = 0; r <= n; ++r)
                    for (int c = 0; c <= n; ++c)
                        st.push_back({float((i0 + c * step) / double(nx - 1)), float(1.0 - (j0 + r * step) / double(ny - 1))});
                auto vid = [n](int c, int r) { return int32_t(r * (n + 1) + c); };
                for (int r = 0; r < n; ++r) {
                    for (int c = 0; c < n; ++c) {
                        const int32_t a = vid(c, r), b = vid(c + 1, r), cc = vid(c, r + 1), d = vid(c + 1, r + 1);
                        desc.faceVertexIndices.insert(desc.faceVertexIndices.end(), {a, cc, b, b, cc, d});
                        desc.faceVertexCounts.insert(desc.faceVertexCounts.end(), {3, 3});
                    }
                }
                int32_t base = int32_t((n + 1) * (n + 1));
                auto skirt = [&](auto edge_vertex) {
                    for (int k = 0; k <= n; ++k)
                        st.push_back(st[edge_vertex(k)]);
                    for (int k = 0; k < n; ++k) {
                        const int32_t e0 = edge_vertex(k), e1 = edge_vertex(k + 1);
                        const int32_t s0 = base + k, s1 = base + k + 1;
                        desc.faceVertexIndices.insert(desc.faceVertexIndices.end(), {e0, s0, e1, e1, s0, s1});
                        desc.faceVertexCounts.insert(desc.faceVertexCounts.end(), {3, 3});
                    }
                    base += n + 1;
                };
                skirt([&](int k) { return vid(k, 0); });
                skirt([&](int k) { return vid(k, n); });
                skirt([&](int k) { return vid(0, k); });
                skirt([&](int k) { return vid(n, k); });
                desc.primvars.push_back(br::Primvar::Create("st", br::Interpolation::Vertex, st));
                total_tris += desc.faceVertexCounts.size();
                Tile placed = tile;
                placed.prim = scene->Define<br::Mesh>("/World/Terrain/t" + std::to_string(ty) + "_" + std::to_string(tx), desc);
                g_tiles.push_back(placed);
            }
        }
        std::cout << "[BatchRenderView] terrain " << nx << "x" << ny << " px from " << site.heightmap << ": "
                  << tiles * tiles_y << " tiles, " << total_tris / 1000 << "k triangles"
                  << (site.albedo.empty() ? "" : ", site albedo map") << ", regolith " << ground_note
                  << "\n";
    }

    void BuildScene() {
        scene = br::Scene::Create();
        scene->Define<br::Scope>("/World");
        scene->Define<br::Scope>("/World/Bodies");
        scene->Define<br::Scope>("/World/Terrain");

        const double aperture = 36.0;
        const double focal = 0.5 * aperture / std::tan(0.5 * settings.horizontal_fov);
        const br::Double3 eye = ToDouble3(settings.camera_position);
        camera = scene->Define<br::Camera>("/World/GlobalCamera",
                                  {.translate = eye,
                                   .orient = br::LookAt(eye, ToDouble3(settings.camera_target), {0, 0, 1}),
                                   .focalLength = float(focal),
                                   .horizontalAperture = float(aperture),
                                   .verticalAperture = float(aperture * settings.height / settings.width),
                                   .clippingRange = {0.1f, 4.0e5f},
                                   .exposure = float(settings.exposure)});

        const br::Prim sun = scene->Define<br::DistantLight>(
            "/World/Sun", {.orient = br::FromAzimuthElevation(settings.sun_azimuth_deg, settings.sun_elevation_deg)});
        sun.Set(br::DistantLight::kIntensity, float(settings.sun_lux));
        sun.Set(br::DistantLight::kAngle, 0.53f);

        scene->Define<br::ColorBackground>("/World/Black", {.color = {0, 0, 0}});

        scene->Define<br::Scope>("/Render");
        scene->Define<br::RenderVar>("/Render/Color", {.sourceName = "LdrColor"});
        const br::Prim product = scene->Define<br::RenderProduct>(
            kProduct, {.camera = {"/World/GlobalCamera"},
                       .resolution = {settings.width, settings.height},
                       .orderedVars = {"/Render/Color"}});
        product.Set(br::RenderProduct::kRenderMode, br::RenderMode::RealTime);
        product.Set(br::RenderProduct::kPixelSamples, int32_t(settings.pixel_samples));
        product.Set(br::BackgroundAPI::kBackground, std::vector<std::string>{"/World/Black"});
    }

#ifdef AMD_UW_BATCH_RENDER_VIEWER
    void OpenViewer() {
        br::app::ViewerDesc desc;
        desc.product = kProduct;
        desc.title = "AMD-UW Lunar Construction (Chrono Batch Render)";
        desc.width = 1600;
        desc.height = 900;
        viewer = std::make_unique<br::app::Viewer>(scene, desc);
    }
#endif

    static void FlattenOnBlack(const std::filesystem::path& file) {
        int w = 0, h = 0, n = 0;
        unsigned char* rgb = stbi_load(file.string().c_str(), &w, &h, &n, 3);
        if (!rgb)
            return;
        if (n == 4)
            stbi_write_png(file.string().c_str(), w, h, 3, rgb, w * 3);
        stbi_image_free(rgb);
    }

    void Render() {
#ifdef AMD_UW_BATCH_RENDER_VIEWER
        if (viewer) {
            viewer->Frame();
            if (!viewer->Open())
                done = true;
            return;
        }
#endif
        if (!renderer)
            renderer = std::make_unique<br::Renderer>(scene);
        br::RenderOutput output = renderer->Step(kProduct);
        output.Wait();
        if (!settings.frame_dir.empty()) {
            char name[64];
            std::snprintf(name, sizeof(name), "frame_%05d.png", frames_written);
            const std::filesystem::path file = std::filesystem::path(settings.frame_dir) / name;
            br::WriteRenderVar(file, output[kProduct].frames.at(0).Source("LdrColor"));
            FlattenOnBlack(file);
            ++frames_written;
            if (settings.max_frames >= 0 && frames_written >= settings.max_frames)
                done = true;
        }
    }
};

BatchRenderView::BatchRenderView(const BatchRenderSettings& settings) : m(std::make_unique<Impl>()) {
    m->settings = settings;
    m->next_frame_time = settings.start_time;
    m->BuildScene();
    if (!settings.frame_dir.empty())
        std::filesystem::create_directories(settings.frame_dir);
}

BatchRenderView::~BatchRenderView() = default;

void BatchRenderView::SetTerrain(const LunarSiteDesc& site) {
    m->BuildTerrain(site);
}

void BatchRenderView::Update(chrono::ChSystem& system, double time) {
    if (m->done || time + 1e-9 < m->next_frame_time)
        return;
    m->next_frame_time = time + 1.0 / std::max(1e-3, m->settings.frame_rate);
    m->SyncBodies(system);
    m->FlushGround();
    m->scene->Advance(1.0 / m->settings.frame_rate);
#ifdef AMD_UW_BATCH_RENDER_VIEWER
    if (!m->viewer && m->settings.viewer && m->settings.frame_dir.empty())
        m->OpenViewer();
#endif
    m->Render();
}

void BatchRenderView::DeformGround(const std::vector<GroundNode>& nodes, double spacing) {
    m->DeformGround(nodes, spacing);
}

void BatchRenderView::ReserveGround(const std::vector<GroundNode>& nodes, double spacing) {
    m->DeformGround(nodes, spacing, true);
}

size_t BatchRenderView::NumSoilPatches() const {
    return m->g_patches.size();
}

void BatchRenderView::SetCamera(const chrono::ChVector3d& eye, const chrono::ChVector3d& target) {
    const br::Double3 e = ToDouble3(eye);
    m->camera.Set(br::Xformable::kTranslate, e);
    m->camera.Set(br::Xformable::kOrient, br::LookAt(e, ToDouble3(target), {0, 0, 1}));
}

void BatchRenderView::SetFov(double horizontal_fov) {
    const double aperture = 36.0;
    const double fov = std::clamp(horizontal_fov, 1e-3, 3.1);
    m->camera.Set(br::Camera::kFocalLength, float(0.5 * aperture / std::tan(0.5 * fov)));
}

void BatchRenderView::Hold(chrono::ChSystem& system) {
#ifdef AMD_UW_BATCH_RENDER_VIEWER
    if (!m->settings.viewer || !m->settings.frame_dir.empty())
        return;
    m->SyncBodies(system);
    if (!m->viewer)
        m->OpenViewer();
    std::cout << "[BatchRenderView] simulation stopped at t = " << system.GetChTime()
              << " s; close the viewer to exit\n";
    while (!m->done) {
        m->viewer->Frame();
        if (!m->viewer->Open())
            m->done = true;
    }
#else
    (void)system;
#endif
}

bool BatchRenderView::IsOk() const {
    return !m->done;
}

}
