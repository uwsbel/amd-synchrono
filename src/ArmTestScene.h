#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "chrono/core/ChDataPath.h"
#include "LrvArm.h"
#include "MaterialUtils.h"
#include "LunarSoil.h"

#include "RockField.h"
#include "chrono/core/ChRealtimeStep.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/collision/ChCollisionModel.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/collision/ChCollisionShapeTriangleMesh.h"
#include "chrono/physics/ChMassProperties.h"
#include "chrono/solver/ChSolverBB.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"
#include "chrono_vsg/ChVisualSystemVSG.h"
#ifdef AMD_UW_ENABLE_ROS2
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#endif

namespace amd_uw {

// Practice-scene IK only: same link dimensions and FK convention as the
// Python solver, with the tool pointing down and the elbow bent upward.
inline bool SolveArmTestPose(const chrono::ChVector3d& local, std::array<double, 4>& angles) {
    constexpr double a1 = 0.32516, a2 = 1.27, a3 = 1.143, a4 = 0.3577;
    const double pitch = -chrono::CH_PI_2;  // Downward-facing claw; zero turns it sideways.
    const double radius = std::hypot(local.x(), local.y());
    const double wrist_r = radius - a4 * std::cos(pitch);
    const double wrist_z = local.z() - a1 - a4 * std::sin(pitch);
    const double cosine = (wrist_r * wrist_r + wrist_z * wrist_z - a2 * a2 - a3 * a3) / (2 * a2 * a3);
    if (!std::isfinite(cosine) || cosine < -1 || cosine > 1)
        return false;
    const double elbow = -std::acos(cosine);
    const double shoulder = std::atan2(wrist_z, wrist_r) -
        std::atan2(a3 * std::sin(elbow), a2 + a3 * std::cos(elbow));
    angles = {std::atan2(local.y(), local.x()), shoulder, elbow, pitch - shoulder - elbow};
    return true;
}

// Arm-test rock options (--arm_test_rocks, --arm_test_seed, --arm_test_scale_min/max).
struct ArmTestOptions {
    int rocks = 2;
    unsigned seed = 1;
    // Rock size relative to the full simulation's (RockFieldConfig::mesh_scale). The
    // claw's inside is 0.31 m; at 1.0 the widest rock is 0.28 m across, so above ~1.1
    // some rocks no longer fit at every orientation.
    double scale_min = 0.8;
    double scale_max = 1.1;
};

struct ArmTestRock {
    std::shared_ptr<chrono::ChBodyAuxRef> body;
    std::string shape;
    double scale = 1.0;
    chrono::ChVector3d size;  // bounding box after scaling (x, y, height)
};

// Rocks for the arm test: random shape (rock1-3), random size in [scale_min, scale_max],
// random yaw, scattered within the rover arm's reach (1.5-2.2 m from the pedestal) on all
// sides except the trailer's, at least min_spacing apart so the open claw does not foul a
// neighbour. Same seed -> same rocks.
inline std::vector<ArmTestRock> MakeArmTestRocks(chrono::ChSystem& system, chrono::vehicle::SCMTerrain& ground,
                                                 const std::shared_ptr<chrono::ChContactMaterial>& material,
                                                 const std::string& chrono_path, const std::string& data_path,
                                                 const RockFieldConfig& config, const ArmTestOptions& opts) {
    using namespace chrono;
    const std::array<std::string, 3> names = {"rock1", "rock2", "rock3"};
    constexpr double min_spacing = 0.7;
    std::mt19937 rng(opts.seed);
    std::uniform_int_distribution<int> pick_shape(0, 2);
    std::uniform_real_distribution<double> pick_scale(std::min(opts.scale_min, opts.scale_max),
                                                      std::max(opts.scale_min, opts.scale_max));
    std::uniform_real_distribution<double> pick_radius(1.5, 2.2);
    // Trailer is at -x (180 deg); keep 50 deg either side of it clear.
    std::uniform_real_distribution<double> pick_angle(-CH_PI * 130.0 / 180.0, CH_PI * 130.0 / 180.0);
    std::uniform_real_distribution<double> pick_yaw(-CH_PI, CH_PI);
    auto vis_mat = CreateLunarHapkeMaterial();

    std::vector<ArmTestRock> rocks;
    for (int i = 0; i < opts.rocks; ++i) {
        ChVector3d xy;
        bool placed = false;
        for (int attempt = 0; attempt < 200 && !placed; ++attempt) {
            const double r = pick_radius(rng), a = pick_angle(rng);
            xy = {r * std::cos(a), r * std::sin(a), 0.0};
            placed = std::none_of(rocks.begin(), rocks.end(), [&](const ArmTestRock& o) {
                const auto q = o.body->GetFrameRefToAbs().GetPos();
                return std::hypot(q.x() - xy.x(), q.y() - xy.y()) < min_spacing;
            });
        }
        if (!placed) {
            std::cerr << "[arm_test] Only room for " << rocks.size() << " rocks within reach at "
                      << min_spacing << " m spacing; asked for " << opts.rocks << ".\n";
            break;
        }
        const int shape = pick_shape(rng);
        const double scale = pick_scale(rng);
        const double yaw = pick_yaw(rng);
        auto visual = LoadRockMesh(chrono_path + "robot/curiosity/rocks/" + names[shape] + ".obj", true,
                                   config.mesh_scale * scale);
        auto hull = LoadRockMesh(data_path + "rocks/curiosity_hulls/" + names[shape] + "_hull.obj", false,
                                 config.mesh_scale * scale);
        double mass;
        ChVector3d cog;
        ChMatrix33<> inertia, principal_rot;
        ChVector3d principal;
        hull->ComputeMassProperties(true, mass, cog, inertia);
        ChInertiaUtils::PrincipalInertia(inertia, principal, principal_rot);

        auto body = chrono_types::make_shared<ChBodyAuxRef>();
        body->SetName("arm_test_rock_" + std::to_string(i));
        body->SetSleepingAllowed(true);
        body->SetSleepTime(0.15f);
        body->SetSleepMinLinVel(0.08f);
        body->SetSleepMinAngVel(0.08f);
        body->SetMass(config.density * mass);
        body->SetInertiaXX(config.density * principal);
        body->SetFrameCOMToRef(ChFrame<>(cog, principal_rot));
        const double surface = ground.GetHeight({xy.x(), xy.y(), 10.0});
        body->SetFrameRefToAbs(ChFrame<>({xy.x(), xy.y(), surface + config.surface_clearance}, QuatFromAngleZ(yaw)));
        body->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(
            material, hull, /*is_static=*/false, /*is_convex=*/true, /*radius=*/0.005));
        body->EnableCollision(true);
        auto shape_vis = chrono_types::make_shared<ChVisualShapeTriangleMesh>();
        shape_vis->SetMesh(visual);
        shape_vis->SetBackfaceCull(true);
        shape_vis->AddMaterial(vis_mat);
        body->AddVisualShape(shape_vis);
        system.AddBody(body);
        const auto box = visual->GetBoundingBox();
        rocks.push_back({body, names[shape], scale, box.max - box.min});
    }
    return rocks;
}

// A small, independent scene: no vehicle subsystems or SynChrono agents.
inline int RunArmTestScene(const std::string& data_path, const std::string& chrono_path,
                           const RockFieldConfig& config, double dt, double duration, bool visualize,
                           bool automatic = true, const ArmTestOptions& opts = {}) {
    using namespace chrono;
    ChSystemSMC system;
    system.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    system.SetGravitationalAcceleration(ChVector3d(0, 0, -1.62));
    // Same solver as the full simulation's robot ranks (main.cpp, --solver bb), so claw
    // behaviour seen here carries over.
    {
        auto solver = chrono_types::make_shared<ChSolverBB>();
        solver->SetMaxIterations(100);
        solver->SetOmega(0.8);
        solver->SetSharpnessLambda(1.0);
        system.SetSolver(solver);
        system.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    }
    auto material = MakeContactMaterial(ChContactMethod::SMC, 0.9f);
    // Use the same lunar-regolith analogue as the full rover simulation.
    // SCM models yielding soil, not brittle fracture.
    vehicle::SCMTerrain ground(&system, visualize);
    ground.SetSoilParameters(scm_bekker_kphi, scm_bekker_kc, scm_bekker_n,
                             scm_mohr_cohesion, scm_mohr_friction, scm_janosi_shear,
                             scm_elastic_k, scm_damping_r);
    ground.EnableBulldozing(true);
    ground.Initialize(8.0, 8.0, 0.04);
    ground.SetMeshWireframe(false);
    ground.SetColor(ChColor(0.45f, 0.45f, 0.45f));
    auto box = [&](const std::string& name, ChVector3d size, ChVector3d pos) {
        auto body = chrono_types::make_shared<ChBodyEasyBox>(size.x(), size.y(), size.z(),
                                                            1000, true, true, material);
        body->SetName(name);
        body->SetPos(pos);
        body->SetFixed(true);
        system.AddBody(body);
        const ChColor color = name == "arm_pedestal" ? ChColor(0.25f, 0.28f, 0.32f)
                                                    : ChColor(0.12f, 0.48f, 0.65f);
        ApplyColorToVisualShapes(body, color);
        return body;
    };
    auto pedestal = box("arm_pedestal", {0.4, 0.4, 0.65}, {0, 0, 0.325});
    // Parked wagon prop, with a real collision bed to catch released rocks.
    box("trailer_floor", {1.2, 1.2, 0.08}, {-1.8, 0, 0.55});
    box("trailer_front", {0.08, 1.2, 0.4}, {-1.24, 0, 0.79});
    box("trailer_rear", {0.08, 1.2, 0.4}, {-2.36, 0, 0.79});
    for (double side : {-1.0, 1.0}) {
        box("trailer_side", {1.2, 0.08, 0.4}, {-1.8, side * 0.56, 0.79});
        auto wheel = chrono_types::make_shared<ChBodyEasyCylinder>(ChAxis::Y, 0.4, 0.18,
                                                                  1000, true, true, material);
        wheel->SetName("trailer_wheel");
        wheel->SetPos({-1.8, side * 0.72, 0.4});
        wheel->SetFixed(true);
        system.AddBody(wheel);
        ApplyColorToVisualShapes(wheel, ChColor(0.10f, 0.11f, 0.13f));
    }
    box("trailer_drawbar", {0.6, 0.08, 0.08}, {-0.9, 0, 0.45});
    const auto test_rocks = MakeArmTestRocks(system, ground, material, chrono_path, data_path, config, opts);
    std::vector<std::shared_ptr<ChBodyAuxRef>> rocks;
    for (const auto& r : test_rocks)
        rocks.push_back(r.body);
    std::cout << "[arm_test] " << rocks.size() << " rocks (seed " << opts.seed << ", size x" << opts.scale_min
              << "-" << opts.scale_max << "):\n";
    for (size_t i = 0; i < test_rocks.size(); ++i) {
        const auto& r = test_rocks[i];
        const auto p = r.body->GetFrameRefToAbs().GetPos();
        std::cout << "[arm_test]   rock " << i << ": " << r.shape << " x" << r.scale << ", "
                  << r.size.x() << " x " << r.size.y() << " x " << r.size.z() << " m, at (" << p.x() << ", "
                  << p.y() << "), " << std::hypot(p.x(), p.y()) << " m from the pedestal\n";
    }
    LrvArm arm(&system, pedestal, data_path, {0, 0, 0.65}, QUNIT, false);
    const auto arm_bodies = arm.GetBodies();
    for (size_t i = 0; i < arm_bodies.size(); ++i) {
        const auto& body = arm_bodies[i];
        ApplyColorToVisualShapes(body, i >= 6 ? ChColor(0.95f, 0.55f, 0.12f)
                                             : ChColor(0.72f, 0.75f, 0.80f));
        if (body->IsCollisionEnabled())
            ground.AddActiveDomain(body, VNULL, ChVector3d(1.0, 1.0, 1.0));
    }
    for (size_t i = 0; i < rocks.size(); ++i) {
        static const std::array<ChColor, 4> palette = {ChColor(0.68f, 0.25f, 0.16f), ChColor(0.35f, 0.55f, 0.30f),
                                                       ChColor(0.30f, 0.40f, 0.65f), ChColor(0.70f, 0.60f, 0.25f)};
        ApplyColorToVisualShapes(rocks[i], palette[i % palette.size()]);
        ground.AddActiveDomain(rocks[i], VNULL, ChVector3d(0.6, 0.6, 0.6));
    }
    std::cout << "[arm_test] Deformable soil active; claw/soil and rock/trailer contacts enabled.\n";
    const ChVector3d place(-1.8, 0, 1.15);
    size_t next_rock = 0;
    bool automatic_inflight = false;
    double next_pick_time = 2.0;
    double pick_start_time = 0;
    bool automatic_failed = false;
    std::vector<std::string> results(rocks.size(), "not attempted");
    int delivered_count = 0;
    if (automatic)
        std::cout << "[arm_test] Automatic pickups start at t=2 s; no ROS controller needed.\n";
#ifdef AMD_UW_ENABLE_ROS2
    if (!rclcpp::ok()) {
        int argc = 0;
        rclcpp::init(argc, nullptr);
    }
    auto node = rclcpp::Node::make_shared("chrono_arm_test");
    using Msg = std_msgs::msg::Float64MultiArray;
    auto base_pub = node->create_publisher<Msg>("/robot_1/arm_base_pose", 10);
    auto rocks_pub = node->create_publisher<Msg>("/robot_1/targetPos", 10);
    auto place_pub = node->create_publisher<Msg>("/robot_1/place_target", 10);
    auto status_pub = node->create_publisher<Msg>("/robot_1/arm_status", 10);
    double last_seq = -1;
    auto command_sub = node->create_subscription<Msg>("/robot_1/arm_cmd", 10,
        [&](Msg::SharedPtr msg) {
            if (automatic || msg->data.size() < 12 || arm.IsBusy() || msg->data[0] <= last_seq)
                return;
            if (!std::isfinite(msg->data[1]) || msg->data[1] < 0 || msg->data[1] >= rocks.size())
                return;
            for (double value : msg->data)
                if (!std::isfinite(value)) return;
            const int index = static_cast<int>(msg->data[1]);
            std::array<double, 4> grab_angles, place_angles;
            std::copy_n(msg->data.begin() + 4, 4, grab_angles.begin());
            std::copy_n(msg->data.begin() + 8, 4, place_angles.begin());
            const auto p = rocks[index]->GetPos();
            arm.StartPickPlace(msg->data[0], index, rocks[index],
                               {p.x(), p.y(), p.z() + 0.05}, place, system.GetChTime(),
                               &grab_angles, &place_angles);
            last_seq = msg->data[0];
        });
#endif
    std::unique_ptr<vsg3d::ChVisualSystemVSG> visual;
    if (visualize) {
        // VSG captures the Chrono asset root in its constructor. Main normally
        // switches from vehicle assets to scene assets before creating a viewer.
        SetChronoDataPath(data_path);
        visual = std::make_unique<vsg3d::ChVisualSystemVSG>();
        visual->AttachSystem(&system);
        visual->SetWindowTitle("Arm and trailer practice scene");
        visual->SetWindowSize(1280, 800);
        visual->AddCamera({4, -6, 3.5}, {-0.6, 0, 0.6});
        visual->Initialize();
        if (!visual->IsInitialized()) {
            std::cerr << "Arm test VSG initialization failed. Asset root: " << data_path
                      << "\nCheck the VSG font assets and graphics display, or omit --vsg 0.\n";
            return 1;
        }
    }
    ChRealtimeStepTimer timer;
    double next_output = 0;
    while (system.GetChTime() < duration && (!visual || visual->Run())) {
        const double time = system.GetChTime();
#ifdef AMD_UW_ENABLE_ROS2
        rclcpp::spin_some(node);
#endif
        // The arm's own closing logic decides how far the jaws close (grip check, force
        // guard). This scene used to force full closure through the carry, which drove
        // the rigid jaws into the rock and overrode the force guard.
        arm.Update(time);
        if (automatic && !automatic_inflight && next_rock >= rocks.size())
            break;  // every rock tried
        if (automatic && automatic_inflight && !arm.IsBusy()) {
            const auto status = arm.GetStatus();
            std::cout << "[arm_test] rock " << next_rock << " pickup "
                      << (status.success ? "completed" : "failed")
                      << " (error=" << status.error_code << ") at t=" << time << "\n";
            const auto delivered = rocks[next_rock]->GetPos();
            const bool in_trailer = std::abs(delivered.x() + 1.8) < 0.52 &&
                                    std::abs(delivered.y()) < 0.52 &&
                                    delivered.z() > 0.55 && delivered.z() < 1.2;
            if (status.success && !in_trailer)
                std::cerr << "[arm_test] Arm cycle ended but rock missed the trailer: ("
                          << delivered.x() << ", " << delivered.y() << ", " << delivered.z() << ")\n";
            // Record and move on; a failed rock does not end the test.
            if (status.success && in_trailer) {
                results[next_rock] = "delivered";
                ++delivered_count;
            } else {
                results[next_rock] = status.success ? "arm finished but rock missed the trailer"
                                                    : "arm failed, error " + std::to_string(status.error_code);
                automatic_failed = true;
            }
            automatic_inflight = false;
            ++next_rock;
            next_pick_time = time + 3.0;
            if (next_rock == rocks.size())
                break;
        }
        if (automatic_inflight && time - pick_start_time > 90.0) {
            std::cerr << "[arm_test] Pickup timed out after 90 simulated seconds.\n";
            results[next_rock] = "timed out";
            automatic_failed = true;
            break;
        }
        if (automatic && !automatic_inflight && next_rock < rocks.size() && time >= next_pick_time) {
            const auto rock_pos = rocks[next_rock]->GetPos();
            // Keep the raised pickup target while preserving the downward
            // claw orientation. Tune target height independently of tool pitch.
            const double surface = ground.GetHeight({rock_pos.x(), rock_pos.y(), 10.0});
            const double grab_height = std::max(rock_pos.z() + 0.05, surface + 0.24);
            const ChVector3d grab(rock_pos.x(), rock_pos.y(), grab_height);
            // Rotate through spots on the trailer floor so rocks do not land on each other.
            static const std::array<std::array<double, 2>, 6> spots = {
                {{-1.6, -0.25}, {-1.6, 0.25}, {-2.0, -0.25}, {-2.0, 0.25}, {-1.8, 0.0}, {-2.1, 0.0}}};
            const auto& spot = spots[next_rock % spots.size()];
            const ChVector3d drop(spot[0], spot[1], place.z());
            const auto base = arm.GetIkFramePos();
            const auto rotation = arm.GetIkFrameRot();
            std::array<double, 4> grab_angles, place_angles;
            if (!SolveArmTestPose(rotation.RotateBack(grab - base), grab_angles) ||
                !SolveArmTestPose(rotation.RotateBack(drop - base), place_angles)) {
                std::cerr << "[arm_test] Rock " << next_rock << " outside practice IK reach; skipping it.\n";
                results[next_rock] = "outside IK reach";
                automatic_failed = true;
                ++next_rock;
                continue;
            }
            std::cout << "[arm_test] Picking rock " << next_rock << " at t=" << time << "\n";
            if (!arm.StartPickPlace(double(next_rock + 1), int(next_rock), rocks[next_rock],
                                    grab, drop, time, &grab_angles, &place_angles)) {
                results[next_rock] = "arm refused the target (error " + std::to_string(arm.GetStatus().error_code) + ")";
                automatic_failed = true;
                ++next_rock;
                continue;
            }
            automatic_inflight = true;
            pick_start_time = time;
        }
        if (time >= next_output) {
            next_output = time + 0.05;
#ifdef AMD_UW_ENABLE_ROS2
            Msg msg;
            const auto p = arm.GetIkFramePos();
            const auto q = arm.GetIkFrameRot();
            msg.data = {p.x(), p.y(), p.z(), q.e0(), q.e1(), q.e2(), q.e3()};
            base_pub->publish(msg);
            msg.data = {place.x(), place.y(), place.z()};
            place_pub->publish(msg);
            msg.data.clear();
            for (const auto& rock : rocks) {
                const auto r = rock->GetPos();
                msg.data.insert(msg.data.end(), {r.x(), r.y(), r.z()});
            }
            rocks_pub->publish(msg);
            const auto s = arm.GetStatus();
            msg.data = {s.command_seq, double(s.state), double(s.target_index),
                        s.success ? 1.0 : 0.0, double(s.error_code), time};
            status_pub->publish(msg);
#endif
            if (visual) {
                visual->BeginScene();
                visual->Render();
                visual->EndScene();
            }
        }
        ground.Synchronize(time);
        ground.Advance(dt);
        system.DoStepDynamics(dt);
        if (visual)
            timer.Spin(dt);  // real-time pacing only when there is a window to watch
    }
    if (automatic) {
        std::cout << "[arm_test] ===== summary: " << delivered_count << " of " << rocks.size() << " delivered =====\n";
        for (size_t i = 0; i < rocks.size(); ++i) {
            const auto& r = test_rocks[i];
            std::cout << "[arm_test]   rock " << i << " (" << r.shape << " x" << r.scale << ", " << r.size.x()
                      << " x " << r.size.y() << " x " << r.size.z() << " m): " << results[i] << "\n";
        }
        return delivered_count == static_cast<int>(rocks.size()) ? 0 : (automatic_failed ? 1 : 2);
    }
    return 0;
}
}  // namespace amd_uw
