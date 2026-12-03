
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <unordered_set>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "chrono/assets/ChVisualShapeBox.h"
#include "chrono/assets/ChVisualShapeCylinder.h"
#include "chrono/assets/ChVisualShapeSphere.h"
#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono_thirdparty/rapidjson/document.h"

#include "BatchRenderView.h"
#include "MaterialUtils.h"
#include "LunarSite.h"

namespace fs = std::filesystem;
using chrono::ChVector3d;
using chrono::ChQuaterniond;

namespace {

struct Options {
    std::string dir;
    std::string frame_dir;
    std::string heightmap;
    double from = 0.0;
    double to = -1.0;
    double fps = 30.0;
    unsigned width = 1920, height = 1080;
    double fov_deg = 60.0;
    ChVector3d eye{-80, -14, 6}, target{-58, 0, 3};
    std::string follow;
    ChVector3d follow_offset{-12, -8, 5};
    double sun_azimuth = 135.0, sun_elevation = 18.0, exposure = 0.0;
    int pixel_samples = 4;
    double ground_tile = 6.0;
    bool hex_tiling = true;
    double soil_darken = 0.6;
    std::string times;
    bool soil = true;
    std::string camera_path;
    double hold = 0.0;
    double track_smooth = 0.2;
    bool track_still = true;
};

void Usage() {
    std::cout <<
        "usage: replay_batch_render <recording dir> [options]\n"
        "  --frames DIR          write frame_<n>.png here (default: open the viewer and play)\n"
        "  --from S --to S       recorded time range, s (default: all)\n"
        "  --fps F               frames per recorded second (default 30)\n"
        "  --size W,H            image size (default 1920,1080)\n"
        "  --fov DEG             horizontal field of view (default 60)\n"
        "  --camera ex,ey,ez,tx,ty,tz   fixed camera (default -80,-14,6,-58,0,3)\n"
        "  --follow PART         keep the camera on the first body whose part name contains PART\n"
        "  --follow_offset dx,dy,dz     camera offset from that body (default -12,-8,5)\n"
        "  --heightmap FILE      terrain relative to data/ (default: the recording's)\n"
        "  --sun_azimuth DEG --sun_elevation DEG --exposure STOPS --pixel_samples N\n"
        "  --ground_tile M --no_hex_tiling\n"
        "  --soil_darken F       albedo drop of soil the wheels disturbed, 0..1 (default 0.6)\n"
        "  --times FILE          render exactly these recorded times, one per line, increasing\n"
        "                        (a retimed shot's frames, rather than every frame at --fps)\n"
        "  --no_soil             leave out the recorded SCM deformation (ruts, dumped soil)\n"
        "  --camera_path FILE    keyframed camera (JSON, see CameraPath in ReplayMain.cpp)\n"
        "  --hold S              freeze the recording at --from; the camera path runs S seconds\n"
        "  --track_smooth S      average the builders' tracks and wheels over +-S s in the hull's\n"
        "                        frame, hiding the chain's chatter (default 0.2, 0 = off)\n"
        "  --track_moving        let the builders' track shoes move (by default they are held where\n"
        "                        they first sit on the hull, the chain drawn as one rigid piece)\n";
}

std::vector<double> Numbers(const std::string& text) {
    std::vector<double> out;
    std::stringstream s(text);
    std::string item;
    while (std::getline(s, item, ','))
        out.push_back(std::stod(item));
    return out;
}

bool Parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            Usage();
            return false;
        } else if (a == "--frames") {
            o.frame_dir = next();
        } else if (a == "--from") {
            o.from = std::stod(next());
        } else if (a == "--to") {
            o.to = std::stod(next());
        } else if (a == "--fps") {
            o.fps = std::stod(next());
        } else if (a == "--size") {
            const auto v = Numbers(next());
            o.width = unsigned(v.at(0));
            o.height = unsigned(v.at(1));
        } else if (a == "--fov") {
            o.fov_deg = std::stod(next());
        } else if (a == "--camera") {
            const auto v = Numbers(next());
            o.eye = {v.at(0), v.at(1), v.at(2)};
            o.target = {v.at(3), v.at(4), v.at(5)};
        } else if (a == "--follow") {
            o.follow = next();
        } else if (a == "--follow_offset") {
            const auto v = Numbers(next());
            o.follow_offset = {v.at(0), v.at(1), v.at(2)};
        } else if (a == "--heightmap") {
            o.heightmap = next();
        } else if (a == "--sun_azimuth") {
            o.sun_azimuth = std::stod(next());
        } else if (a == "--sun_elevation") {
            o.sun_elevation = std::stod(next());
        } else if (a == "--exposure") {
            o.exposure = std::stod(next());
        } else if (a == "--pixel_samples") {
            o.pixel_samples = std::stoi(next());
        } else if (a == "--ground_tile") {
            o.ground_tile = std::stod(next());
        } else if (a == "--soil_darken") {
            o.soil_darken = std::stod(next());
        } else if (a == "--times") {
            o.times = next();
        } else if (a == "--no_hex_tiling") {
            o.hex_tiling = false;
        } else if (a == "--camera_path") {
            o.camera_path = next();
        } else if (a == "--track_moving") {
            o.track_still = false;
        } else if (a == "--track_smooth") {
            o.track_smooth = std::stod(next());
        } else if (a == "--hold") {
            o.hold = std::stod(next());
        } else if (a == "--no_soil") {
            o.soil = false;
        } else if (!a.empty() && a[0] == '-') {
            throw std::runtime_error("unknown option " + a);
        } else {
            o.dir = a;
        }
    }
    if (o.dir.empty()) {
        Usage();
        return false;
    }
    return true;
}

rapidjson::Document ReadJson(const std::string& text) {
    rapidjson::Document d;
    d.Parse(text.c_str(), text.size());
    if (d.HasParseError())
        throw std::runtime_error("bad JSON (rapidjson error " + std::to_string(int(d.GetParseError())) + " at " +
                                 std::to_string(d.GetErrorOffset()) + " of " + std::to_string(text.size()) +
                                 ", ends \"" + text.substr(text.size() > 40 ? text.size() - 40 : 0) + "\"): " +
                                 text.substr(0, 80));
    return d;
}

ChVector3d Vec(const rapidjson::Value& v) {
    return {v[0].GetDouble(), v[1].GetDouble(), v[2].GetDouble()};
}

ChQuaterniond Quat(const rapidjson::Value& v) {
    return {v[0].GetDouble(), v[1].GetDouble(), v[2].GetDouble(), v[3].GetDouble()};
}

std::string Reroot(const std::string& file) {
    if (file.empty() || fs::exists(file))
        return file;
    const size_t at = file.rfind("/data/");
    if (at == std::string::npos)
        return "";
    const std::string tail = file.substr(at + 6);
    for (const fs::path root : {fs::path(UW_AMD_DATA_DIR), fs::path(CHRONO_DATA_DIR)}) {
        const fs::path candidate = root / tail;
        if (fs::exists(candidate))
            return candidate.string();
    }
    return "";
}

class MeshCache {
  public:
    std::shared_ptr<chrono::ChTriangleMeshConnected> Get(const std::string& file, const ChVector3d& scale,
                                                         const rapidjson::Value* amin, const rapidjson::Value* amax) {
        std::ostringstream key;
        key << file << '|' << scale.x() << ',' << scale.y() << ',' << scale.z();
        if (amin && amax)
            key << '|' << Vec(*amin).x() << ',' << Vec(*amin).y() << ',' << Vec(*amin).z() << '|' << Vec(*amax).x()
                << ',' << Vec(*amax).y() << ',' << Vec(*amax).z();
        auto found = m_meshes.find(key.str());
        if (found != m_meshes.end())
            return found->second;
        auto source = Source(file);
        std::shared_ptr<chrono::ChTriangleMeshConnected> mesh;
        if (source) {
            mesh = chrono_types::make_shared<chrono::ChTriangleMeshConnected>(*source);
            auto& verts = mesh->GetCoordsVertices();
            for (auto& v : verts)
                v = ChVector3d(v.x() * scale.x(), v.y() * scale.y(), v.z() * scale.z());
            if (amin && amax && !verts.empty()) {
                ChVector3d lo = verts[0], hi = verts[0];
                for (const auto& v : verts) {
                    lo = ChVector3d(std::min(lo.x(), v.x()), std::min(lo.y(), v.y()), std::min(lo.z(), v.z()));
                    hi = ChVector3d(std::max(hi.x(), v.x()), std::max(hi.y(), v.y()), std::max(hi.z(), v.z()));
                }
                const ChVector3d want_lo = Vec(*amin), want_hi = Vec(*amax);
                double k[3], off[3];
                for (int i = 0; i < 3; ++i) {
                    const double raw = hi[i] - lo[i], want = want_hi[i] - want_lo[i];
                    k[i] = raw > 1e-9 && want > 1e-9 ? want / raw : 1.0;
                    off[i] = want_lo[i] - lo[i] * k[i];
                }
                for (auto& v : verts)
                    v = ChVector3d(v.x() * k[0] + off[0], v.y() * k[1] + off[1], v.z() * k[2] + off[2]);
                for (auto& n : mesh->GetCoordsNormals()) {
                    const ChVector3d t(n.x() / k[0], n.y() / k[1], n.z() / k[2]);
                    const double len = t.Length();
                    if (len > 0)
                        n = t / len;
                }
            }
        }
        m_meshes.emplace(key.str(), mesh);
        return mesh;
    }

  private:
    std::shared_ptr<chrono::ChTriangleMeshConnected> Source(const std::string& file) {
        auto found = m_sources.find(file);
        if (found != m_sources.end())
            return found->second;
        auto mesh = chrono::ChTriangleMeshConnected::CreateFromWavefrontFile(file, true, true);
        if (!mesh)
            std::cerr << "[replay] cannot read mesh " << file << "\n";
        m_sources.emplace(file, mesh);
        return mesh;
    }

    std::map<std::string, std::shared_ptr<chrono::ChTriangleMeshConnected>> m_sources;
    std::map<std::string, std::shared_ptr<chrono::ChTriangleMeshConnected>> m_meshes;
};

class PoseStream {
  public:
    struct Pose {
        uint32_t index;
        float p[3];
        float q[4];
    };
    static_assert(sizeof(Pose) == 32);

    bool Open(const fs::path& file) {
        m_in.open(file, std::ios::binary);
        char magic[8];
        uint32_t version = 0;
        double step = 0;
        if (!m_in.read(magic, 8) || std::memcmp(magic, "AMDUWTRJ", 8) != 0)
            return false;
        m_in.read(reinterpret_cast<char*>(&version), 4);
        m_in.read(reinterpret_cast<char*>(&m_rank), 4);
        m_in.read(reinterpret_cast<char*>(&m_rate), 8);
        m_in.read(reinterpret_cast<char*>(&step), 8);
        Fill();
        return !Done();
    }

    void SetSmoothing(uint32_t reference, std::vector<uint32_t> parts, int half,
                      const std::vector<uint32_t>& still = {}) {
        m_reference = reference;
        m_parts = std::move(parts);
        m_half = m_parts.empty() ? 0 : std::max(still.empty() ? 0 : 1, half);
        m_still.clear();
        for (uint32_t i : still)
            m_still[i];
        Fill();
    }
    double Rate() const { return m_rate; }

    template <class F>
    void AdvanceTo(double time, F&& apply) {
        while (!Done() && m_buf[m_cur].t <= time + 1e-9) {
            apply(Smoothed());
            m_last_time = m_buf[m_cur].t;
            ++m_cur;
            while (m_cur > size_t(m_half)) {
                m_buf.pop_front();
                --m_cur;
            }
            Fill();
        }
    }

    bool Done() const { return m_cur >= m_buf.size(); }
    double NextTime() const { return Done() ? 0.0 : m_buf[m_cur].t; }
    double LastTime() const { return m_last_time; }
    uint32_t Rank() const { return m_rank; }

  private:
    struct Frame {
        double t = 0;
        std::vector<Pose> poses;
        std::vector<int> slot;
        const Pose* Find(uint32_t index) const {
            return index < slot.size() && slot[index] >= 0 ? &poses[size_t(slot[index])] : nullptr;
        }
    };

    void Fill() {
        while (!m_eof && m_buf.size() < m_cur + 1 + size_t(m_half)) {
            Frame f;
            if (ReadFrame(f))
                m_buf.push_back(std::move(f));
            else
                m_eof = true;
        }
    }

    bool ReadFrame(Frame& f) {
        uint32_t magic = 0, count = 0;
        if (!m_in.read(reinterpret_cast<char*>(&magic), 4) || magic != 0x544A5246)
            return false;
        if (!m_in.read(reinterpret_cast<char*>(&f.t), 8) || !m_in.read(reinterpret_cast<char*>(&count), 4))
            return false;
        f.poses.resize(count);
        if (!m_in.read(reinterpret_cast<char*>(f.poses.data()), std::streamsize(count) * sizeof(Pose)))
            return false;
        for (size_t i = 0; i < f.poses.size(); ++i) {
            if (f.poses[i].index >= f.slot.size())
                f.slot.resize(f.poses[i].index + 1, -1);
            f.slot[f.poses[i].index] = int(i);
        }
        return true;
    }

    static ChVector3d P(const Pose& p) { return ChVector3d(p.p[0], p.p[1], p.p[2]); }
    static ChQuaterniond Q(const Pose& p) { return ChQuaterniond(p.q[0], p.q[1], p.q[2], p.q[3]); }

    const std::vector<Pose>& Smoothed() {
        const Frame& c = m_buf[m_cur];
        const Pose* ref = c.Find(m_reference);
        if (m_half == 0 || !ref)
            return c.poses;
        m_out = c.poses;
        const size_t lo = m_cur >= size_t(m_half) ? m_cur - size_t(m_half) : 0;
        const size_t hi = std::min(m_buf.size() - 1, m_cur + size_t(m_half));
        ChVector3d ref_p(0, 0, 0);
        double ref_q[4] = {0, 0, 0, 0};
        int ref_n = 0;
        for (size_t k = lo; k <= hi; ++k) {
            const Pose* r = m_buf[k].Find(m_reference);
            if (!r)
                continue;
            ref_p += P(*r);
            const double sign = r->q[0] * ref->q[0] + r->q[1] * ref->q[1] + r->q[2] * ref->q[2] +
                                r->q[3] * ref->q[3] < 0 ? -1.0 : 1.0;
            for (int i = 0; i < 4; ++i)
                ref_q[i] += sign * r->q[i];
            ++ref_n;
        }
        ChQuaterniond ref_rot(ref_q[0], ref_q[1], ref_q[2], ref_q[3]);
        ref_rot.Normalize();
        ref_p /= double(ref_n);
        {
            Pose& out = m_out[size_t(c.slot[m_reference])];
            for (int i = 0; i < 3; ++i)
                out.p[i] = float(ref_p[i]);
            out.q[0] = float(ref_rot.e0());
            out.q[1] = float(ref_rot.e1());
            out.q[2] = float(ref_rot.e2());
            out.q[3] = float(ref_rot.e3());
        }
        for (uint32_t part : m_parts) {
            const Pose* now = c.Find(part);
            if (!now)
                continue;
            auto still = m_still.find(part);
            if (still != m_still.end() && still->second.set) {
                Place(m_out[size_t(c.slot[part])], ref_p + ref_rot.Rotate(still->second.p), ref_rot * still->second.q);
                continue;
            }
            const ChQuaterniond centre = Q(*ref).GetConjugate() * Q(*now);
            ChVector3d sum_p(0, 0, 0);
            double sum_q[4] = {0, 0, 0, 0};
            int n = 0;
            for (size_t k = lo; k <= hi; ++k) {
                const Pose* r = m_buf[k].Find(m_reference);
                const Pose* b = m_buf[k].Find(part);
                if (!r || !b)
                    continue;
                sum_p += Q(*r).RotateBack(P(*b) - P(*r));
                ChQuaterniond lq = Q(*r).GetConjugate() * Q(*b);
                const double dot = lq.e0() * centre.e0() + lq.e1() * centre.e1() + lq.e2() * centre.e2() +
                                   lq.e3() * centre.e3();
                const double sign = dot < 0 ? -1.0 : 1.0;
                sum_q[0] += sign * lq.e0();
                sum_q[1] += sign * lq.e1();
                sum_q[2] += sign * lq.e2();
                sum_q[3] += sign * lq.e3();
                ++n;
            }
            if (n < 2)
                continue;
            ChQuaterniond lq(sum_q[0], sum_q[1], sum_q[2], sum_q[3]);
            lq.Normalize();
            if (still != m_still.end())
                still->second = {true, sum_p / double(n), lq};
            Place(m_out[size_t(c.slot[part])], ref_p + ref_rot.Rotate(sum_p / double(n)), ref_rot * lq);
        }
        return m_out;
    }

    static void Place(Pose& out, const ChVector3d& p, const ChQuaterniond& q) {
        for (int i = 0; i < 3; ++i)
            out.p[i] = float(p[i]);
        out.q[0] = float(q.e0());
        out.q[1] = float(q.e1());
        out.q[2] = float(q.e2());
        out.q[3] = float(q.e3());
    }

    std::ifstream m_in;
    uint32_t m_rank = 0;
    double m_rate = 0;
    bool m_eof = false;
    double m_last_time = 0;
    std::deque<Frame> m_buf;
    size_t m_cur = 0;
    uint32_t m_reference = 0;
    std::vector<uint32_t> m_parts;
    int m_half = 0;
    struct Fixed {
        bool set = false;
        ChVector3d p;
        ChQuaterniond q;
    };
    std::map<uint32_t, Fixed> m_still;
    std::vector<Pose> m_out;
};

class ScmStream {
  public:
    bool Open(const fs::path& file) {
        m_in.open(file, std::ios::binary);
        char magic[8];
        uint32_t version = 0, rank = 0;
        double rate = 0, plane[7];
        int32_t nx = 0, ny = 0;
        if (!m_in.read(magic, 8) || std::memcmp(magic, "AMDUWSCM", 8) != 0)
            return false;
        m_in.read(reinterpret_cast<char*>(&version), 4);
        m_in.read(reinterpret_cast<char*>(&rank), 4);
        m_in.read(reinterpret_cast<char*>(&rate), 8);
        m_in.read(reinterpret_cast<char*>(&m_delta), 8);
        m_in.read(reinterpret_cast<char*>(plane), sizeof(plane));
        m_in.read(reinterpret_cast<char*>(&nx), 4);
        m_in.read(reinterpret_cast<char*>(&ny), 4);
        m_origin = ChVector3d(plane[0], plane[1], plane[2]);
        if (std::abs(plane[3] - 1.0) > 1e-9 || plane[4] != 0 || plane[5] != 0 || plane[6] != 0)
            std::cerr << "[replay] " << file << ": rotated SCM plane, drawn as if level\n";
        return ReadNext();
    }

    void AdvanceTo(double time, std::vector<amd_uw::GroundNode>& out) {
        while (m_has_next && m_next_time <= time + 1e-9) {
            for (const Node& n : m_next)
                out.push_back({m_origin.x() + n.i * m_delta, m_origin.y() + n.j * m_delta, float(m_origin.z() + n.z)});
            ReadNext();
        }
    }

    double Delta() const { return m_delta; }
    bool Done() const { return !m_has_next; }

  private:
    struct Node {
        int32_t i, j;
        float z;
    };
    static_assert(sizeof(Node) == 12);

    bool ReadNext() {
        uint32_t magic = 0, count = 0;
        m_has_next = false;
        if (!m_in.read(reinterpret_cast<char*>(&magic), 4) || magic != 0x4D435353)
            return false;
        if (!m_in.read(reinterpret_cast<char*>(&m_next_time), 8) || !m_in.read(reinterpret_cast<char*>(&count), 4))
            return false;
        m_next.resize(count);
        if (!m_in.read(reinterpret_cast<char*>(m_next.data()), std::streamsize(count) * sizeof(Node)))
            return false;
        m_has_next = true;
        return true;
    }

    std::ifstream m_in;
    double m_delta = 0.1;
    ChVector3d m_origin;
    bool m_has_next = false;
    double m_next_time = 0;
    std::vector<Node> m_next;
};

struct Replay {
    Options options;
    chrono::ChSystemNSC system;
    MeshCache meshes;
    std::shared_ptr<chrono::ChVisualMaterial> rock_material = amd_uw::CreateRockHapkeMaterial();
    std::map<std::pair<uint32_t, uint32_t>, std::shared_ptr<chrono::ChBody>> bodies;
    std::map<std::pair<uint32_t, uint32_t>, std::string> parts;
    std::map<uint32_t, uint32_t> hull;
    std::map<uint32_t, std::vector<uint32_t>> running_gear;
    std::map<uint32_t, std::vector<uint32_t>> track_shoes;
    std::shared_ptr<chrono::ChBody> followed;
    int skipped_shapes = 0;

    static bool IsRockFile(const std::string& file) {
        const std::string name = fs::path(file).filename().string();
        return name.rfind("rock", 0) == 0 && name.size() > 4 && std::isdigit(static_cast<unsigned char>(name[4]));
    }

    std::shared_ptr<chrono::ChBody> Build(const rapidjson::Value& o) {
        auto body = chrono_types::make_shared<chrono::ChBody>();
        body->SetFixed(true);
        body->EnableCollision(false);
        body->SetName(o["part"].GetString());
        const std::string group = o["group"].GetString();
        for (const auto& sh : o["shapes"].GetArray()) {
            const std::string type = sh["type"].GetString();
            const chrono::ChFramed frame(Vec(sh["pos"]), Quat(sh["rot"]));
            chrono::ChColor color(0.7f, 0.7f, 0.7f);
            if (sh.HasMember("color"))
                color = chrono::ChColor(float(sh["color"][0].GetDouble()), float(sh["color"][1].GetDouble()),
                                        float(sh["color"][2].GetDouble()));
            std::shared_ptr<chrono::ChVisualShape> shape;
            if (type == "trimesh") {
                std::string file = sh.HasMember("file") ? sh["file"].GetString() : "";
                bool fit = sh.HasMember("aabb_min") && sh.HasMember("aabb_max");
                if (fs::path(file).filename() == "Polaris_tire.obj") {
                    file = (fs::path(UW_AMD_DATA_DIR) / "vehicle/LRV/meshes/LRVtire_red_m.obj").string();
                    fit = false;
                }
                file = Reroot(file);
                if (file.empty()) {
                    ++skipped_shapes;
                    continue;
                }
                const ChVector3d scale = sh.HasMember("scale") ? Vec(sh["scale"]) : ChVector3d(1, 1, 1);
                rapidjson::Document box(rapidjson::kArrayType);
                const rapidjson::Value* amin = fit ? &sh["aabb_min"] : nullptr;
                const rapidjson::Value* amax = fit ? &sh["aabb_max"] : nullptr;
                rapidjson::Value narrow_min, narrow_max;
                if (fit && group == "builder" && fs::path(file).filename() == "Chassis.obj") {
                    constexpr double deck_half_width = 0.88;
                    narrow_min.CopyFrom(sh["aabb_min"], box.GetAllocator());
                    narrow_max.CopyFrom(sh["aabb_max"], box.GetAllocator());
                    narrow_min[1].SetDouble(std::max(narrow_min[1].GetDouble(), -deck_half_width));
                    narrow_max[1].SetDouble(std::min(narrow_max[1].GetDouble(), deck_half_width));
                    amin = &narrow_min;
                    amax = &narrow_max;
                }
                auto mesh = meshes.Get(file, scale, amin, amax);
                if (!mesh) {
                    ++skipped_shapes;
                    continue;
                }
                auto tm = chrono_types::make_shared<chrono::ChVisualShapeTriangleMesh>();
                tm->SetMesh(mesh);
                tm->SetMutable(false);
                if (group == "rock" || IsRockFile(file))
                    tm->AddMaterial(rock_material);
                shape = tm;
            } else if (type == "box" && sh.HasMember("size")) {
                shape = chrono_types::make_shared<chrono::ChVisualShapeBox>(Vec(sh["size"]));
            } else if (type == "cylinder" && sh.HasMember("radius")) {
                shape = chrono_types::make_shared<chrono::ChVisualShapeCylinder>(sh["radius"].GetDouble(),
                                                                                 sh["height"].GetDouble());
            } else if (type == "sphere" && sh.HasMember("radius")) {
                shape = chrono_types::make_shared<chrono::ChVisualShapeSphere>(sh["radius"].GetDouble());
            } else {
                ++skipped_shapes;
                continue;
            }
            shape->SetColor(color);
            body->AddVisualShape(shape, frame);
        }
        return body;
    }

    static std::vector<std::string> Lines(const fs::path& file) {
        std::vector<std::string> lines;
        std::ifstream in(file);
        std::string line;
        while (std::getline(in, line))
            if (!line.empty())
                lines.push_back(line);
        return lines;
    }

    void BuildStatic(const amd_uw::LunarSiteDesc& site, const amd_uw::BoulderFilter& keep = {}) {
        int placed = 0;
        for (const std::string& line : Lines(fs::path(options.dir) / "static_props.jsonl")) {
            const rapidjson::Document o = ReadJson(line);
            const std::string part = o["part"].GetString();
            if (part.rfind("site_boulder", 0) == 0 || part.find("_ring_") != std::string::npos ||
                part.rfind("work_circle_50m", 0) == 0 || part.rfind("builder_path_", 0) == 0 ||
                part.rfind("center_pad_", 0) == 0)
                continue;
            auto body = Build(o);
            if (body->GetVisualModel() == nullptr || body->GetVisualModel()->GetShapeInstances().empty())
                continue;
            body->SetPos(Vec(o["first_pos"]));
            body->SetRot(Quat(o["first_rot"]));
            system.AddBody(body);
            ++placed;
        }
        if (!site.boulders.empty())
            amd_uw::AddSiteBoulders(&system, site.boulders, nullptr, 0.0, keep);
        std::cout << "[replay] " << placed << " static props\n";
    }

    void BuildRank(uint32_t rank) {
        for (const std::string& line : Lines(fs::path(options.dir) / ("rank_" + std::to_string(rank) + "_objects.jsonl"))) {
            const rapidjson::Document o = ReadJson(line);
            const auto key = std::make_pair(rank, uint32_t(o["index"].GetUint()));
            bodies[key] = Build(o);
            parts[key] = o["part"].GetString();
            const std::string group = o["group"].GetString();
            if (group == "builder" && parts[key] == "Chassis body")
                hull[rank] = key.second;
            else if (group == "builder" || group == "builder_arm")
                running_gear[rank].push_back(key.second);
            if (group == "builder" && parts[key].find("TrackShoe") != std::string::npos)
                track_shoes[rank].push_back(key.second);
            if (!followed && !options.follow.empty() && parts[key].find(options.follow) != std::string::npos)
                followed = bodies[key];
        }
    }

    std::shared_ptr<chrono::ChBody> Find(const std::string& spec) const {
        unsigned rank = 0;
        int end = 0;
        std::string text = spec;
        if (std::sscanf(spec.c_str(), "rank%u:%n", &rank, &end) == 1 && end > 0)
            text = spec.substr(size_t(end));
        for (const auto& [key, part] : parts)
            if ((end == 0 || key.first == rank) && part.find(text) != std::string::npos)
                return bodies.at(key);
        return nullptr;
    }

    void Apply(uint32_t rank, const std::vector<PoseStream::Pose>& frame) {
        for (const auto& p : frame) {
            auto it = bodies.find({rank, p.index});
            if (it == bodies.end())
                continue;
            auto& body = it->second;
            body->SetPos(ChVector3d(p.p[0], p.p[1], p.p[2]));
            body->SetRot(ChQuaterniond(p.q[0], p.q[1], p.q[2], p.q[3]));
            if (!body->GetSystem())
                system.AddBody(body);
        }
    }
};

}

class CameraPath {
  public:
    struct Key {
        double t = 0, fov = 60;
        ChVector3d eye, target;
        std::shared_ptr<chrono::ChBody> eye_body, target_body;
    };

    template <class Find>
    bool Load(const std::string& file, Find&& find) {
        std::ifstream in(file);
        if (!in) {
            std::cerr << "[replay] cannot read camera path " << file << "\n";
            return false;
        }
        std::stringstream text;
        text << in.rdbuf();
        const std::string json = text.str();
        rapidjson::Document d;
        d.Parse(json.c_str(), json.size());
        if (d.HasParseError() || !d.IsObject() || !d.HasMember("keys") || !d["keys"].IsArray()) {
            std::cerr << "[replay] " << file << ": expected {\"keys\": [...]}\n";
            return false;
        }
        auto vec = [](const rapidjson::Value& v) { return ChVector3d(v[0].GetDouble(), v[1].GetDouble(), v[2].GetDouble()); };
        for (const auto& k : d["keys"].GetArray()) {
            Key key;
            key.t = k["t"].GetDouble();
            key.eye = vec(k["eye"]);
            key.target = vec(k["target"]);
            if (k.HasMember("fov"))
                key.fov = k["fov"].GetDouble();
            for (auto [name, slot] : {std::pair{"eye_body", &key.eye_body}, std::pair{"target_body", &key.target_body}}) {
                if (!k.HasMember(name))
                    continue;
                *slot = find(std::string(k[name].GetString()));
                if (!*slot) {
                    std::cerr << "[replay] " << file << ": no body matches \"" << k[name].GetString() << "\"\n";
                    return false;
                }
            }
            m_keys.push_back(key);
        }
        std::sort(m_keys.begin(), m_keys.end(), [](const Key& a, const Key& b) { return a.t < b.t; });
        std::cout << "[replay] camera path " << file << ": " << m_keys.size() << " keys, t " << m_keys.front().t
                  << " .. " << m_keys.back().t << "\n";
        return !m_keys.empty();
    }

    void Evaluate(double t, ChVector3d& eye, ChVector3d& target, double& fov_deg) const {
        const size_t n = m_keys.size();
        size_t i = 0;
        while (i + 1 < n && m_keys[i + 1].t <= t)
            ++i;
        const size_t j = std::min(i + 1, n - 1);
        const double span = m_keys[j].t - m_keys[i].t;
        const double u = span > 0 ? std::clamp((t - m_keys[i].t) / span, 0.0, 1.0) : 0.0;
        const Key& k0 = m_keys[i > 0 ? i - 1 : i];
        const Key& k1 = m_keys[i];
        const Key& k2 = m_keys[j];
        const Key& k3 = m_keys[std::min(j + 1, n - 1)];
        auto at = [](const Key& k, bool is_eye) {
            const auto& body = is_eye ? k.eye_body : k.target_body;
            const ChVector3d& p = is_eye ? k.eye : k.target;
            return body ? body->GetPos() + p : p;
        };
        auto spline = [u](auto p0, auto p1, auto p2, auto p3) {
            const double u2 = u * u, u3 = u2 * u;
            return 0.5 * ((2.0 * p1) + (p2 - p0) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 +
                          (3.0 * p1 - p0 - 3.0 * p2 + p3) * u3);
        };
        eye = spline(at(k0, true), at(k1, true), at(k2, true), at(k3, true));
        target = spline(at(k0, false), at(k1, false), at(k2, false), at(k3, false));
        fov_deg = std::clamp(spline(k0.fov, k1.fov, k2.fov, k3.fov), 1.0, 170.0);
    }

  private:
    std::vector<Key> m_keys;
};

class Footprint {
  public:
    static constexpr double kCell = 0.5;

    void Add(const fs::path& dir, uint32_t rank) {
        std::unordered_set<uint32_t> vehicle;
        std::ifstream objects(dir / ("rank_" + std::to_string(rank) + "_objects.jsonl"));
        std::string line;
        while (std::getline(objects, line)) {
            if (line.empty())
                continue;
            rapidjson::Document o;
            o.Parse(line.c_str(), line.size());
            if (o.HasParseError() || !o.HasMember("group") || !o.HasMember("index"))
                continue;
            const std::string group = o["group"].GetString();
            if (group.rfind("builder", 0) == 0 || group.rfind("collector", 0) == 0)
                vehicle.insert(o["index"].GetUint());
        }
        PoseStream stream;
        if (!stream.Open(dir / ("rank_" + std::to_string(rank) + "_frames.bin")))
            return;
        double next = 0;
        stream.AdvanceTo(1e300, [&](const std::vector<PoseStream::Pose>& frame) {
            if (stream.NextTime() < next)
                return;
            next = stream.NextTime() + 0.33;
            for (const auto& pose : frame)
                if (vehicle.count(pose.index))
                    m_cells.insert(Key(Cell(pose.p[0]), Cell(pose.p[1])));
        });
    }

    bool Clear(double x, double y, double r, double margin) const {
        const double reach = r + margin;
        for (long i = Cell(x - reach); i <= Cell(x + reach); ++i)
            for (long j = Cell(y - reach); j <= Cell(y + reach); ++j)
                if (m_cells.count(Key(i, j)) &&
                    std::hypot((i + 0.5) * kCell - x, (j + 0.5) * kCell - y) <= reach + kCell)
                    return false;
        return true;
    }

    size_t Size() const { return m_cells.size(); }

  private:
    static long Cell(double v) { return long(std::floor(v / kCell)); }
    static uint64_t Key(long i, long j) { return (uint64_t(uint32_t(int32_t(i))) << 32) | uint32_t(int32_t(j)); }
    std::unordered_set<uint64_t> m_cells;
};

int main(int argc, char** argv) {
    Replay replay;
    Options& o = replay.options;
    try {
        if (!Parse(argc, argv, o))
            return 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        Usage();
        return 1;
    }

    std::vector<uint32_t> ranks;
    std::string heightmap = o.heightmap;
    for (const auto& entry : fs::directory_iterator(o.dir)) {
        const std::string name = entry.path().filename().string();
        unsigned rank = 0;
        int end = 0;
        auto matches = [&](const char* pattern) {
            end = 0;
            return std::sscanf(name.c_str(), pattern, &rank, &end) == 1 && end == int(name.size());
        };
        if (matches("rank_%u_frames.bin%n"))
            ranks.push_back(rank);
        if (heightmap.empty() && matches("rank_%u_meta.json%n")) {
            std::ifstream in(entry.path());
            std::stringstream text;
            text << in.rdbuf();
            const rapidjson::Document meta = ReadJson(text.str());
            if (meta.HasMember("terrain") && meta["terrain"].HasMember("heightmap"))
                heightmap = meta["terrain"]["heightmap"].GetString();
        }
    }
    if (ranks.empty()) {
        std::cerr << o.dir << ": no rank_<r>_frames.bin\n";
        return 1;
    }
    amd_uw::LunarSiteDesc site;
    if (!amd_uw::LoadLunarSiteDesc((fs::path(UW_AMD_DATA_DIR) / heightmap).string(), site))
        std::cerr << "[replay] " << heightmap << " has no TerrainGen sidecar; using its default height range\n";

    Footprint footprint;
    for (uint32_t rank : ranks)
        footprint.Add(o.dir, rank);
    std::cout << "[replay] vehicle footprint " << footprint.Size() * Footprint::kCell * Footprint::kCell << " m2\n";
    replay.BuildStatic(site, [&](double x, double y, double r) { return footprint.Clear(x, y, r, 1.5); });
    std::vector<std::unique_ptr<PoseStream>> streams;
    std::vector<std::unique_ptr<ScmStream>> soils;
    for (uint32_t rank : ranks) {
        const fs::path scm = fs::path(o.dir) / ("rank_" + std::to_string(rank) + "_scm.bin");
        if (o.soil && fs::exists(scm)) {
            auto soil = std::make_unique<ScmStream>();
            if (soil->Open(scm))
                soils.push_back(std::move(soil));
        }
        replay.BuildRank(rank);
        auto stream = std::make_unique<PoseStream>();
        if (stream->Open(fs::path(o.dir) / ("rank_" + std::to_string(rank) + "_frames.bin"))) {
            if ((o.track_smooth > 0 || o.track_still) && replay.hull.count(rank))
                stream->SetSmoothing(replay.hull[rank], replay.running_gear[rank],
                                     int(std::lround(o.track_smooth * stream->Rate())),
                                     o.track_still ? replay.track_shoes[rank] : std::vector<uint32_t>{});
            streams.push_back(std::move(stream));
        }
        else
            std::cerr << "[replay] rank " << rank << ": empty or unreadable pose stream\n";
    }
    if (!o.follow.empty() && !replay.followed)
        std::cerr << "[replay] no part name contains \"" << o.follow << "\"; the camera stays fixed\n";
    std::cout << "[replay] " << replay.bodies.size() << " bodies over " << streams.size() << " ranks"
              << (soils.empty() ? ", no soil deformation" : ", soil deformation from " + std::to_string(soils.size()) + " ranks")
              << " from " << o.dir
              << ", terrain " << heightmap << (replay.skipped_shapes ? ", " : "")
              << (replay.skipped_shapes ? std::to_string(replay.skipped_shapes) + " shapes without geometry skipped" : "")
              << "\n";

    amd_uw::BatchRenderSettings settings;
    settings.width = o.width;
    settings.height = o.height;
    settings.horizontal_fov = o.fov_deg * chrono::CH_PI / 180.0;
    settings.camera_position = o.eye;
    settings.camera_target = o.target;
    settings.frame_rate = o.fps;
    settings.start_time = o.from;
    settings.frame_dir = o.frame_dir;
    settings.sun_azimuth_deg = o.sun_azimuth;
    settings.sun_elevation_deg = o.sun_elevation;
    settings.exposure = o.exposure;
    settings.pixel_samples = o.pixel_samples;
    settings.ground_tile_m = o.ground_tile;
    settings.ground_hex_tiling = o.hex_tiling;
    settings.soil_darkening = float(o.soil_darken);
    amd_uw::BatchRenderView view(settings);
    view.SetTerrain(site);

    const double dt = 1.0 / o.fps;
    int frames = 0;
    std::vector<amd_uw::GroundNode> nodes;
    for (uint32_t rank : ranks) {
        const fs::path scm = fs::path(o.dir) / ("rank_" + std::to_string(rank) + "_scm.bin");
        ScmStream all;
        if (!o.soil || !fs::exists(scm) || !all.Open(scm))
            continue;
        std::vector<amd_uw::GroundNode> chunk;
        for (double t = 0; !all.Done(); t += 10.0) {
            chunk.clear();
            all.AdvanceTo(t, chunk);
            view.ReserveGround(chunk, all.Delta());
        }
    }
    std::cout << "[replay] " << view.NumSoilPatches() << " soil patches reserved\n";

    CameraPath path;
    if (!o.camera_path.empty() && !path.Load(o.camera_path, [&](const std::string& spec) { return replay.Find(spec); }))
        return 1;
    const bool keyed = !o.camera_path.empty();
    std::vector<double> times;
    if (!o.times.empty()) {
        std::ifstream in(o.times);
        for (double v; in >> v;)
            times.push_back(v);
        if (times.empty()) {
            std::cerr << o.times << ": no times\n";
            return 1;
        }
        std::cout << "[replay] " << times.size() << " listed times, " << times.front() << " to " << times.back() << " s\n";
    }
    for (long k = 0; view.IsOk(); ++k) {
        if (!times.empty() && k >= long(times.size()))
            break;
        const double t = !times.empty() ? times[k] : (o.hold > 0 ? o.from : o.from + k * dt);
        const double camera_time = o.hold > 0 ? k * dt : t;
        if (o.hold > 0 && camera_time > o.hold + 1e-9)
            break;
        const double reach = !times.empty() ? t + 1.0 / 60.0 : t + 0.5 * dt;
        nodes.clear();
        for (auto& soil : soils)
            soil->AdvanceTo(reach, nodes);
        if (!nodes.empty())
            view.DeformGround(nodes, soils.front()->Delta());
        bool live = false;
        for (auto& stream : streams) {
            stream->AdvanceTo(reach, [&](const std::vector<PoseStream::Pose>& frame) { replay.Apply(stream->Rank(), frame); });
            live = live || !stream->Done();
        }
        if (times.empty() && o.hold <= 0 && ((o.to >= 0 && t > o.to + 1e-9) || !live))
            break;
        if (keyed) {
            ChVector3d eye, target;
            double fov = o.fov_deg;
            path.Evaluate(camera_time, eye, target, fov);
            view.SetCamera(eye, target);
            view.SetFov(fov * chrono::CH_PI / 180.0);
        } else if (replay.followed) {
            const ChVector3d at = replay.followed->GetPos();
            view.SetCamera(at + o.follow_offset, at);
        }
        replay.system.SetChTime(t);
        view.Update(replay.system, o.from + k * dt);
        ++frames;
        if (!o.frame_dir.empty() && frames % 30 == 0)
            std::cout << "[replay] t = " << t << " s, camera " << camera_time << " s, " << frames << " frames\n";
    }
    std::cout << "[replay] " << frames << " frames" << (o.frame_dir.empty() ? "" : " written to " + o.frame_dir) << "\n";
    if (o.frame_dir.empty() && view.IsOk())
        view.Hold(replay.system);
    return 0;
}
