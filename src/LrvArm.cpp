#include "LrvArm.h"

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "chrono/assets/ChVisualShapeModelFile.h"
#include "chrono/assets/ChVisualShapeBox.h"
#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/collision/ChCollisionModel.h"
#include "chrono/collision/ChCollisionShapeBox.h"
#include "chrono/core/ChFrame.h"
#include "chrono/core/ChMatrix33.h"
#include "chrono/core/ChTypes.h"
#include "chrono/functions/ChFunctionConst.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChContactMaterial.h"
#ifdef AMD_UW_USE_SOLIDWORKS_IMPORTER
#include "chrono_parsers/ChParserPython.h"
#endif

#include "MaterialUtils.h"
#include "RobotLayout.h"

namespace amd_uw {

namespace {

constexpr double approach_timeout = 16.0;
constexpr double scoop_timeout = 8.0;
constexpr double scoop_contact_dwell = 0.12;
constexpr double scoop_contact_force = 1.0;
constexpr double jaw_open_angle = 1.35;
constexpr double jaw_close_rate = 0.1;
// Hinge travel from open to fully closed. The hooks meet exactly on the centreline at
// jaw_open_angle, so this stops 0.04 rad short of it, leaving ~1 cm between each hook
// tip and the centreline (~2 cm gap; the smallest rock is 19 cm across). It used to be
// jaw_open_angle + 0.05: 0.05 rad PAST centre, so the two hook plates were driven
// through each other whenever the claw was closed. The hinge motors are rigid position
// constraints, so the solver fought them against the jaw-jaw contact for as long as the
// claw stayed shut -- the builder's claw never read as still at the slot, and in
// run_20261022_231535 it blew up from a standstill after holding a rock closed for 2 s.
constexpr double jaw_closed_travel = jaw_open_angle - 0.04;
// Claw contact diagnostic (LogClawContacts): on/off, the closure fraction above which it
// logs, and how often.
constexpr bool log_claw_contacts = true;
constexpr double claw_log_min_closure = 0.5;
constexpr double claw_log_period = 0.25;
// Claw-vs-anything-but-its-rock diagnostic (LogClawOtherContacts): runs every step in
// EVERY phase, IDLE/DONE/FAILED included, because both rover blow-ups (rank 5 t=16.19,
// rank 2 t=26.18) happened with the arm stowed and the rover driving, and the suspect is
// the stowed claw pressing on its own trailer. A new partner is logged at once, a
// persisting one every other_contact_log_period, and anything above
// other_contact_alarm_force on every step -- a blow-up takes ~25 ms, so the steps
// leading into it are the ones that matter. other_contact_log_budget caps the lines per
// arm so a claw parked against something cannot flood a 3000 s log.
constexpr bool log_claw_other_contacts = true;
constexpr double other_contact_log_period = 0.25;
constexpr double other_contact_alarm_force = 1000.0;  // N
constexpr int other_contact_log_budget = 2000;
// Inside of the closed claw, effector frame. Both the jaw-to-jaw (Y) and cheek-to-cheek
// (X) widths are 2 * claw_inner_half, centred on X = claw_center_x. The rocks are
// 0.19-0.27 m across, and the old 0.26 m pocket left them about 1 cm, so whether the
// tip hooks swung under a rock or landed on its top edge came down to its yaw. 0.31 m
// gives ~2-6 cm. Depth (roof to hook, 0.23 m) is unchanged: the tallest rock is 0.193
// m and the back plates are kept short so they clear the rover chassis.
constexpr double claw_inner_half = 0.155;
// Centred on the hinge midpoint, which is the point the grab pose aims at the rock
// (GripperCenter). At -0.075 the pocket sat 7.5 cm off the aim point along the hinge
// axis, and every rover grab in run_20261020_185042 began with the rock 9-14 cm off
// the pocket centre that way -- far enough for a cheek to land on it. The wrist is at
// X=0 directly behind the claw and the elbow on the -X side, so this moves the pocket
// away from the arm, not into it.
constexpr double claw_center_x = 0.0;
constexpr double jaw_plate_thickness = 0.02;
// Hinges sit on the outer face of each back plate.
constexpr double jaw_pivot_y = claw_inner_half + jaw_plate_thickness;
// APPROACH settle gating: judge the pose only once the gripper has actually
// arrived and quieted, then sanity-check the reach.
constexpr double approach_min_settle = 0.4;  // min time at a pose before judging it
constexpr double settle_speed_tol = 0.05;    // gripper speed (m/s) below which it's "settled"
constexpr double divergence_abort = 1.0;     // gripper this far off the target => bad pose, fail
constexpr double control_dt = 0.1;
constexpr double finger_close_pos = 0.145;
// A rock touching one jaw and the roof only counts as held once the jaws have swung
// far enough for the tip hooks to be under it. Below this, the roof is just resting on
// the rock and one jaw is grazing its side. Both jaws clamping counts at any closure.
constexpr double min_cradle_closure = 0.65 * finger_close_pos;
// Jaw force guard (ClawForceGuard), checked every physics step while a claw is closing or
// holding. The jaws are rigid position motors with no force limit; a rock wedged between
// the hooks was driven on into and fired out at 17 m/s (run_20261022_233515, t=185.17),
// and a pinch there reached 1.59 kN (t=123.5). Normal grips and carries in that run stayed
// at 0-170 N. While closing, on any step past squeeze_force_limit the jaws hold still for
// that step and carry on closing once it drops back -- so they close as far as they can
// without squeezing harder than the limit. (A one-shot freeze stopped them at 9-29%
// closure on a first-touch spike, and the builder lifted empty claws or dropped loosely
// held rocks: run_20261023_033028.) Roof-on-rock force is not counted: that is the arm
// pressing the claw onto the rock, not the jaws squeezing it. While holding, past hold_force_limit
// they ease open by hold_backoff_closure (~0.01 rad of hinge), at most once per
// hold_backoff_interval and hold_backoff_max (~0.05 rad) in all, so the rock is not dropped.
constexpr double squeeze_force_limit = 300.0;
constexpr double hold_force_limit = 500.0;
// The guard above only sees the TARGET rock. In the first run with the claw-other log
// (rank 2, t=384-388.8) builder_2's jaw1 and roof closed on a NEIGHBOUR rock lying 0.4 m from the
// target: 1-2 kN for 0.4 s, then 8 kN, 44 kN, 719 kN in three steps and a NaN rank. So
// while closing, any claw contact with something other than the target past
// other_squeeze_force_limit abandons this closure (Regrasp: open, re-approach, and fail
// the pick once the retries are spent). Ordinary brushes during a scoop stay at 50-460 N.
constexpr double other_squeeze_force_limit = 1000.0;
constexpr double hold_backoff_closure = 0.0011;
constexpr double hold_backoff_max = 0.0055;
constexpr double hold_backoff_interval = 0.05;
// Settled gripper-to-grab-target distance below which the claw is allowed to close, at
// geometry_scale 1. Kept under the 0.30 m pivot gap so the rock is actually between the
// jaws. The fingers are 1x everywhere, but the miss is a TIP POSITION error and grows
// with link length: the 2x builder arm settles 0.17-0.24 m off its targets, so this
// scales with m_geometry_scale like divergence_abort does.
constexpr double grab_accept_dist = 0.15;
// Grip check during LIFTING: once the end effector has risen grip_check_rise, the rock
// must have risen at least grip_follow_ratio of that, or the claw came up empty.
constexpr double grip_check_rise = 0.10;
constexpr double grip_follow_ratio = 0.5;
constexpr int max_grasp_retries = 1;
constexpr double lift_theta2 = chrono::CH_PI / 2.8;
// HOVER is the grab pose with the shoulder this much higher (wrist compensated, as in
// LIFTING), so LOWER brings the claw down onto the rock from above rather than in from
// the side. About 0.4 m of clearance on the rover's ~2 m reach, 0.6 m on the builder's.
constexpr double hover_lift = 0.2;
// The same for the drop: the shoulder this much above the place pose. The bed is close
// to the arm, so this is ~0.2-0.4 m at the claw -- enough for a rock hanging ~0.25 m
// below the claw centre to clear the 0.3 m bed walls on the way in.
constexpr double place_hover_lift = 0.3;
// Joint rate and acceleration while carrying a rock to the bed (all PLACING stages but
// the final lowering), well under joint_slew_rate / joint_accel_rate: a carried rock
// swung at full rate is what hits things, and the reaction is what shoves the trailer
// round its hitch.
constexpr double carry_slew_rate = 0.6;
constexpr double carry_accel_rate = 1.0;
constexpr double lift_speed = 0.5;
constexpr double lift_delay = 1.5;
constexpr double place_tol = 0.15;
constexpr double place_min_settle = 0.4;
constexpr double place_timeout = 6.0;
constexpr double release_backoff_timeout = 2.0;
constexpr double release_hold_time = 1.0;
constexpr double stow_hold_time = 2.0;
// The arm folds up IN PLACE before it swings away, and these bound that first stage: it is
// finished when every joint but the base yaw is within retract_tol of its stow value, and
// abandoned after retract_timeout so a stuck joint cannot strand the arm over the bed.
constexpr double retract_tol = 0.05;
constexpr double retract_timeout = 4.0;
// Covers a full builder cycle (~36 s with the staged approach) plus one regrasp. The
// builder controller gives a command 90 s of sim time (command_timeout_sim_s).
constexpr double total_timeout = 60.0;
// A failure that happens with the rock possibly in the claw is not reported until the
// jaws are open and the rock has been out of contact this long. The builder's bridge
// freezes the rock (SetFixed) the moment it sees FAILED, wherever it is; frozen inside a
// closed, moving claw it is an immovable body the rigid motors drive straight into,
// which is what blew the builder arm apart in run_20261020_205818 at t=24.33.
constexpr double abort_clear_time = 0.5;
// After abort_timeout the arm folds up to pull the claw off a rock that is still in
// it; after abort_hard_timeout the failure is reported regardless.
constexpr double abort_timeout = 3.0;
constexpr double abort_hard_timeout = 8.0;
// Max rate any joint's COMMANDED angle may change, rad/s. The largest pose change
// in the sequence is roughly pi rad (rest/stow to a grab pose), so ~2 s to cross it
// -- comfortably inside close_timeout (8 s) and place_timeout (6 s), and slower
// than LIFTING's own 0.5 rad/s ramp so that phase is unaffected.
// Reach envelope for an accepted grab target, measured in the arm-base frame --
// the same frame the Python solver works in (world_to_arm_base_local there is
// GetIkFrameRot().RotateBack(target - GetIkFramePos()) here).
//
// The Python IK is an UNCONSTRAINED BFGS minimisation of the FK residual: no joint
// limits, no reach limits. So it will happily return a pose for a point underneath
// the arm's own base by folding the arm back through the rover, and report
// fk_err = 0.0000 -- which only ever meant "this pose is self-consistent", never
// "this pose is legal". Nothing downstream checked either, and the six actuators
// are CONSTRAINT motors (ChLinkMotorRotationAngle / ChLinkMotorLinearPosition):
// they have no torque limit, so the solver drives the collision-enabled fingers
// into the chassis with whatever force it takes, and that reaction goes straight
// into the ChLinkLockLock welding the arm base to the chassis.
//
// Observed in the 3 h run: rank 4 was handed local_target = (-0.177, -0.324,
// -0.541), i.e. the gripper commanded to a point 0.37 m from its own base, behind
// it and half a metre down. Every one of the 30 legitimate grabs in that run sat
// between 1.39 m and 2.22 m of horizontal reach, so the two populations do not
// overlap and this bound does not cost a single good grab.
//
// The arm spans ~2.72 m from base origin to fingertip at geometry_scale 1, so the
// upper bound is just inside full extension: a target beyond it can only be
// reached by a solution that is straight-armed and singular.
//
// All three are LENGTHS, so they scale with the arm. The builder's arm is the same
// model at geometry_scale 2.0: its links are twice as long, it spans 5.44 m instead of
// 2.72 m, and it works a heap 3.5 m from its base. Left unscaled these bounds reject
// every legitimate builder grab (3.5 > 2.6) with error_code 5 -- the arm would refuse
// every rock it was parked next to. divergence_abort is the same kind of quantity (a
// gripper position error) and scales for the same reason. The FINGER constants below do
// NOT scale: finger geometry stays 1x on the builder (see BuilderRig).
constexpr double min_grab_reach_xy = 1.0;
constexpr double max_grab_reach_xy = 2.6;
constexpr double min_grab_local_z = -1.2;
constexpr double joint_slew_rate = 1.5;
constexpr double scoop_approach_rate = 0.12;
// Max rate at which a joint's commanded RATE may change, rad/s^2.
//
// Bounding the commanded angle's rate was only half the job. A slew limiter alone still
// steps the commanded VELOCITY from 0 to joint_slew_rate in the first step after a new
// target arrives, and back to 0 in the step it arrives -- and these are constraint
// motors, so the solver realises that step exactly. A velocity discontinuity is an
// infinite acceleration, and the torque it takes is bounded only by the inertia behind
// the joint.
//
// For joint 0 that inertia is the whole arm plus its rock swinging about a vertical
// axis: ~52 kg of arm over a 2.7 m span plus a ~16 kg rock at ~2 m of reach is roughly
// 140 kg m^2. Stepping it to 1.5 rad/s inside one 5e-4 s step is 3000 rad/s^2, i.e. of
// order 4e5 N m, delivered as a single impulse and reacted straight through the
// ChLinkLockLock welding the arm base to the chassis. The rover weighs 1068 kg with its
// trailer and stands on lunar gravity, so the wheels can resist maybe 1e3 N m before
// they slide. They slide: a fully braked rover was logged at 0.29 m/s
// (cmd str/thr/brk = 0/0/1) with every other braked sample reading -0.01 to 0.00, and
// its placed rocks landed 0.56 m and 0.34 m from target against 0.10-0.38 m for the
// builder, which is the same arm on a vehicle 10.6x heavier.
//
// None of that torque is needed to MOVE the arm. A yaw axis carries no gravity moment,
// so holding 1.5 rad/s costs nothing; the entire spike is the 0 -> 1.5 transition. At
// 3.0 rad/s^2 the same joint needs ~420 N m, under the ~1e3 N m the wheels can hold,
// and reaches full slew in 0.5 s. The largest pose change is ~pi rad, so a trapezoidal
// profile crosses it in ~2.6 s against ~2.1 s before -- still well inside close_timeout
// (8 s) and place_timeout (6 s).
constexpr double joint_accel_rate = 3.0;
constexpr double scoop_approach_accel = 0.3;
// Slew the normalized claw closure command so the hinged jaws do not strike and
// launch a rock when they first make contact.
constexpr double finger_slew_rate = jaw_close_rate;
constexpr std::array<double, 4> stow_theta = {-chrono::CH_PI, chrono::CH_PI / 5.0, chrono::CH_PI / 4.0, 0.0};

struct BodySpec {
    const char* name;
    const char* mesh;
    chrono::ChVector3d pos;
    chrono::ChQuaternion<> rot;
    double mass;
    chrono::ChVector3d inertia_xx;
    chrono::ChVector3d inertia_xy;
    chrono::ChVector3d com;
    bool finger = false;
};

struct FrameSpec {
    chrono::ChVector3d pos;
    chrono::ChQuaternion<> rot;
};

struct BucketContactState {
        bool bucket = false;
        bool jaw_1 = false;
        bool jaw_2 = false;
        bool AnyJaw() const { return jaw_1 || jaw_2; }
};

class RockContactPartners final : public chrono::ChContactContainer::ReportContactCallback {
  public:
    explicit RockContactPartners(const chrono::ChContactable* target) : m_target(target) {}

    bool OnReportContact(const chrono::ChVector3d&,
                         const chrono::ChVector3d&,
                         const chrono::ChMatrix33<>&,
                         double,
                         double,
                         const chrono::ChVector3d&,
                         const chrono::ChVector3d&,
                         chrono::ChContactable* contact_a,
                         chrono::ChContactable* contact_b,
                         int) override {
        auto* other = contact_a == m_target ? contact_b : (contact_b == m_target ? contact_a : nullptr);
        if (other) {
            auto* item = other->GetPhysicsItem();
            partners.insert(item && !item->GetName().empty() ? item->GetName() : "<unnamed>");
        }
        return true;
    }

    std::set<std::string> partners;

  private:
    const chrono::ChContactable* m_target;
};

// Diagnostic: every contact among the two jaws, the end effector (roof) and the target
// rock, plus the rock against anything else. Logged by LogClawContacts while the claw is
// closing or closed, to show whether the jaws are driven into each other (jaw1-jaw2,
// jaw-roof) and what is pushing on the rock.
class ClawContactReport final : public chrono::ChContactContainer::ReportContactCallback {
  public:
    struct Pair {
        int count = 0;
        double max_force = 0.0;        // largest |reaction force| over the pair's contacts, N
        double max_penetration = 0.0;  // largest overlap (negative contact distance), m
        void Add(double force, double distance) {
            ++count;
            max_force = std::max(max_force, force);
            max_penetration = std::max(max_penetration, -distance);
        }
    };

    ClawContactReport(const chrono::ChBodyAuxRef* jaw_1, const chrono::ChBodyAuxRef* jaw_2,
                      const chrono::ChBodyAuxRef* roof, const chrono::ChBodyAuxRef* rock)
        : m_jaw_1(jaw_1), m_jaw_2(jaw_2), m_roof(roof), m_rock(rock) {}

    bool OnReportContact(const chrono::ChVector3d&,
                         const chrono::ChVector3d&,
                         const chrono::ChMatrix33<>&,
                         double distance,
                         double,
                         const chrono::ChVector3d& reaction_force,
                         const chrono::ChVector3d&,
                         chrono::ChContactable* contact_a,
                         chrono::ChContactable* contact_b,
                         int) override {
        const int a = Role(contact_a), b = Role(contact_b);
        if (a < 0 && b < 0)
            return true;
        const double force = reaction_force.Length();
        const auto is = [&](int x, int y) { return (a == x && b == y) || (a == y && b == x); };
        if (is(kJaw1, kJaw2))
            jaw_jaw.Add(force, distance);
        else if (is(kJaw1, kRoof) || is(kJaw2, kRoof))
            jaw_roof.Add(force, distance);
        else if (is(kRock, kJaw1))
            rock_jaw_1.Add(force, distance);
        else if (is(kRock, kJaw2))
            rock_jaw_2.Add(force, distance);
        else if (is(kRock, kRoof))
            rock_roof.Add(force, distance);
        else if (a == kRock || b == kRock) {
            rock_other.Add(force, distance);
            auto* other = a == kRock ? contact_b : contact_a;
            auto* item = other ? other->GetPhysicsItem() : nullptr;
            if (force >= rock_other_top_force) {
                rock_other_top_force = force;
                rock_other_top = item && !item->GetName().empty() ? item->GetName() : "<unnamed>";
            }
        }
        return true;
    }

    Pair jaw_jaw, jaw_roof, rock_jaw_1, rock_jaw_2, rock_roof, rock_other;
    std::string rock_other_top;  // the non-claw body pushing hardest on the rock
    double rock_other_top_force = 0.0;

  private:
    enum { kJaw1, kJaw2, kRoof, kRock };
    int Role(const chrono::ChContactable* c) const {
        if (c == static_cast<const chrono::ChContactable*>(m_jaw_1)) return kJaw1;
        if (c == static_cast<const chrono::ChContactable*>(m_jaw_2)) return kJaw2;
        if (c == static_cast<const chrono::ChContactable*>(m_roof)) return kRoof;
        if (m_rock && c == static_cast<const chrono::ChContactable*>(m_rock)) return kRock;
        return -1;
    }
    const chrono::ChBodyAuxRef* m_jaw_1;
    const chrono::ChBodyAuxRef* m_jaw_2;
    const chrono::ChBodyAuxRef* m_roof;
    const chrono::ChBodyAuxRef* m_rock;
};

// Diagnostic: every contact between a claw part (jaw 1, jaw 2, the end effector's roof)
// and anything that is NOT a claw part or the target rock -- the trailer bed and gate,
// other rocks, the other machine. Grouped by partner name. Logged by LogClawOtherContacts.
class ClawOtherContactReport final : public chrono::ChContactContainer::ReportContactCallback {
  public:
    struct Partner {
        int count = 0;
        double max_force = 0.0;        // N
        double max_penetration = 0.0;  // m
        std::set<std::string> claw_parts;
    };

    ClawOtherContactReport(const chrono::ChBodyAuxRef* jaw_1, const chrono::ChBodyAuxRef* jaw_2,
                           const chrono::ChBodyAuxRef* roof, const chrono::ChBodyAuxRef* rock)
        : m_jaw_1(jaw_1), m_jaw_2(jaw_2), m_roof(roof), m_rock(rock) {}

    bool OnReportContact(const chrono::ChVector3d&,
                         const chrono::ChVector3d&,
                         const chrono::ChMatrix33<>&,
                         double distance,
                         double,
                         const chrono::ChVector3d& reaction_force,
                         const chrono::ChVector3d&,
                         chrono::ChContactable* contact_a,
                         chrono::ChContactable* contact_b,
                         int) override {
        const char* part_a = ClawPart(contact_a);
        const char* part_b = ClawPart(contact_b);
        // Exactly one side must be the claw; claw-claw is LogClawContacts' business.
        if ((part_a == nullptr) == (part_b == nullptr))
            return true;
        auto* other = part_a ? contact_b : contact_a;
        if (m_rock && other == static_cast<const chrono::ChContactable*>(m_rock))
            return true;
        auto* item = other ? other->GetPhysicsItem() : nullptr;
        auto& p = partners[item && !item->GetName().empty() ? item->GetName() : "<unnamed>"];
        ++p.count;
        p.max_force = std::max(p.max_force, reaction_force.Length());
        p.max_penetration = std::max(p.max_penetration, -distance);
        p.claw_parts.insert(part_a ? part_a : part_b);
        return true;
    }

    std::map<std::string, Partner> partners;

  private:
    const char* ClawPart(const chrono::ChContactable* c) const {
        if (c == static_cast<const chrono::ChContactable*>(m_jaw_1)) return "jaw1";
        if (c == static_cast<const chrono::ChContactable*>(m_jaw_2)) return "jaw2";
        if (c == static_cast<const chrono::ChContactable*>(m_roof)) return "roof";
        return nullptr;
    }
    const chrono::ChBodyAuxRef* m_jaw_1;
    const chrono::ChBodyAuxRef* m_jaw_2;
    const chrono::ChBodyAuxRef* m_roof;
    const chrono::ChBodyAuxRef* m_rock;
};

void PrintRockDiagnostic(chrono::ChSystem* system, const chrono::ChBodyAuxRef* rock,
                         const std::string& tag, double time) {
    if (!system || !rock)
        return;
    auto callback = chrono_types::make_shared<RockContactPartners>(rock);
    system->GetContactContainer()->ReportAllContacts(callback);
    std::cout << "[LrvArm " << tag << "] rock diagnostic t=" << time
              << " z=" << rock->GetFrameRefToAbs().GetPos().z()
              << " v=" << rock->GetPosDt().Length() << " w=" << rock->GetAngVelParent().Length()
              << " contact_partners=[";
    const char* separator = "";
    for (const auto& name : callback->partners) {
        std::cout << separator << name;
        separator = ", ";
    }
    std::cout << "]\n";
}

class BucketTargetContact final : public chrono::ChContactContainer::ReportContactCallback {
  public:
        BucketTargetContact(const chrono::ChBodyAuxRef* bucket,
                                                const chrono::ChBodyAuxRef* jaw_1,
                                                const chrono::ChBodyAuxRef* jaw_2,
                                                const chrono::ChBodyAuxRef* target)
                : m_bucket(static_cast<const chrono::ChContactable*>(bucket)),
                    m_jaw_1(static_cast<const chrono::ChContactable*>(jaw_1)),
                    m_jaw_2(static_cast<const chrono::ChContactable*>(jaw_2)),
                    m_target(static_cast<const chrono::ChContactable*>(target)) {}

    bool OnReportContact(const chrono::ChVector3d&,
                         const chrono::ChVector3d&,
                         const chrono::ChMatrix33<>&,
                         double,
                         double,
                         const chrono::ChVector3d& reaction_force,
                         const chrono::ChVector3d&,
                         chrono::ChContactable* contact_a,
                         chrono::ChContactable* contact_b,
                         int) override {
        if (std::abs(reaction_force.x()) < scoop_contact_force)
            return true;
        const bool target_a = contact_a == m_target;
        const bool target_b = contact_b == m_target;
        if (!target_a && !target_b)
            return true;
        const auto other = target_a ? contact_b : contact_a;
        if (other == m_bucket)
            state.bucket = true;
        else if (other == m_jaw_1)
            state.jaw_1 = true;
        else if (other == m_jaw_2)
            state.jaw_2 = true;
        return true;
    }

    BucketContactState state;

  private:
    const chrono::ChContactable* m_bucket;
    const chrono::ChContactable* m_jaw_1;
    const chrono::ChContactable* m_jaw_2;
    const chrono::ChContactable* m_target;
};

BucketContactState GetBucketContactState(chrono::ChSystem* system,
                                         const chrono::ChBodyAuxRef* bucket,
                                         const chrono::ChBodyAuxRef* jaw_1,
                                         const chrono::ChBodyAuxRef* jaw_2,
                                         const chrono::ChBodyAuxRef* target) {
    if (!system || !bucket || !target)
        return {};
    auto callback = chrono_types::make_shared<BucketTargetContact>(bucket, jaw_1, jaw_2, target);
    system->GetContactContainer()->ReportAllContacts(callback);
    return callback->state;
}

const std::array<BodySpec, 8> arm_bodies = {{
    {"endeffector-1", "body_1_1.obj", {-2.667, -8.70558992690816e-15, 0.325155513123522},
     {0.707106781186548, -1.20712009714022e-16, -0.707106781186547, 1.99216632648211e-16},
     0.626524227569578, {0.0026237186559956, 0.000502977063197131, 0.00238484258461985},
     {-9.6347345014623e-19, 9.62218303335903e-21, 2.8538491491407e-19},
     {7.02339112983057e-18, -1.20943926376326e-17, 0.023329601404936}},
    {"bicep-1", "body_2_1.obj", {-8.07010409222406e-17, 1.50119809845186e-16, 0.325155513123522},
     {-0.5, 0.5, -0.5, -0.5}, 10.0188345607749,
     {1.85127451103256, 1.82217210560919, 0.0315263121628376},
     {-1.11658003282484e-16, -1.25599415755622e-15, -3.04765594934145e-12},
     {-1.8504257992554e-14, 0.559895724862395, -2.67581948957994e-17}},
    {"base-1", "body_3_1.obj", {-3.75783253987686e-62, -2.15904213877361e-78, 0.0762000000000001},
     {0, -2.77555756156289e-17, 1, 0}, 8.00691853432187,
     {0.180051635759179, 0.180051635759179, 0.35121838172002},
     {-9.44741569709806e-17, -5.5851666924261e-18, 3.68087073319269e-18},
     {-6.34810319695294e-17, -2.61923103410295e-17, 0.0383731639052751}},
    {"shoulder-1", "body_4_1.obj", {-5.74189588383473e-19, 7.96390791413929e-18, 0.127},
     {-2.05721257448836e-17, -0.707106781186548, 0.707106781186548, -2.37690812695503e-17},
     17.3090829245461, {0.329102703458248, 0.359738630712971, 0.19573561096493},
     {-3.87519269175668e-08, -0.000888607344128861, 1.45843140654102e-08},
     {1.41950080889034e-09, -0.000931439058273036, -0.0142042923840082}},
    {"elbow-1", "body_5_1.obj", {-1.27, -8.49769687811631e-17, 0.325155513123522},
     {1.54074395550979e-33, 2.77555756156289e-17, 3.08148791101958e-33, 1}, 14.504670859222,
     {0.04629602603643, 2.96037800858872, 2.94728758334825},
     {6.40049612112032e-10, 4.61982454463747e-08, 2.19159727148393e-09},
     {0.571499998917816, 1.58835288481593e-09, 5.43151898041859e-08}},
    {"wrist-1", "body_6_1.obj", {-2.413, -8.23262472967057e-16, 0.325155513123523},
     {-9.81307786677359e-17, -9.81307786677358e-17, 0.707106781186548, 0.707106781186547},
     1.49908324319661, {0.00191172422781849, 0.0108644156852781, 0.00979181706223904},
     {2.61753783284415e-19, -2.6367345673623e-18, -1.35562279998041e-19},
     {0.10734177092476, -2.26013585595982e-18, 4.96127502994239e-18}},
    {"finger-2", "body_7_1.obj", {-2.7178, -0.101600000000009, 0.325155513123521},
     {0.707106781186547, -4.35788199605262e-32, 3.92523114670944e-17, 0.707106781186548},
     0.204687843355227, {0.000246140040298663, 0.000981000417461611, 0.0012051310562571},
     {-0.000226453080722204, -1.40752695675067e-19, -7.90586859128437e-21},
     {-0.0923087540409708, 0.0524076781696285, -2.18495338472112e-19}, true},
    {"finger-1", "body_7_1.obj", {-2.7178, 0.101599999999991, 0.325155513123523},
     {9.13822863364739e-34, 0.707106781186548, -0.707106781186547, 3.92523114670944e-17},
     0.204687843355227, {0.000246140040298663, 0.00098100041746161, 0.0012051310562571},
     {0.000226453080722204, -1.40752695675066e-19, 7.90586859128436e-21},
     {-0.0923087540409708, 0.0524076781696285, -2.18495338472112e-19}, true},
}};

chrono::ChFramed TransformFrame(const FrameSpec& frame,
                                const chrono::ChVector3d& mount_pos,
                                const chrono::ChQuaternion<>& mount_rot,
                                double geometry_scale) {
    return chrono::ChFramed(mount_pos + mount_rot.Rotate(frame.pos * geometry_scale), mount_rot * frame.rot);
}

std::shared_ptr<chrono::ChBodyAuxRef> CreateBody(chrono::ChSystem* system,
                                                 const BodySpec& spec,
                                                 const std::string& shapes_dir,
                                                 const chrono::ChVector3d& mount_pos,
                                                 const chrono::ChQuaternion<>& mount_rot,
                                                 const std::string& name_prefix,
                                                 double geometry_scale) {
    auto body = chrono_types::make_shared<chrono::ChBodyAuxRef>();
    body->SetName(name_prefix + spec.name);
    body->SetMass(spec.mass);
    body->SetInertiaXX(spec.inertia_xx);
    body->SetInertiaXY(spec.inertia_xy);
    const chrono::ChVector3d com = spec.finger ? spec.com : spec.com * geometry_scale;
    body->SetFrameCOMToRef(chrono::ChFramed(com, chrono::QUNIT));

    // Match arm_model.py::_apply_scale exactly. Link bodies and their reference
    // positions scale about the model origin. The two fingers stay 1x but their
    // midpoint is carried to the scaled gripper tip.
    const chrono::ChVector3d finger_mid =
        0.5 * (arm_bodies[6].pos + arm_bodies[7].pos);
    chrono::ChVector3d model_pos = spec.pos;
    if (spec.finger)
        model_pos += finger_mid * (geometry_scale - 1.0);
    else
        model_pos *= geometry_scale;
    const chrono::ChVector3d ref_pos =
        spec.name == std::string("base-1") ? mount_pos : mount_pos + mount_rot.Rotate(model_pos);
    body->SetFrameRefToAbs(chrono::ChFramed(ref_pos, mount_rot * spec.rot));
    body->SetFixed(false);

    // One visual path for every arm body: a triangle mesh we load ourselves.
    // ChVisualShapeModelFile cannot be coloured in the sensor view -- ChOptixEngine
    // reloads the OBJ into a fresh shape and discards its materials -- so owning the
    // mesh is what lets both renderers read the same material.
    auto mesh = chrono::ChTriangleMeshConnected::CreateFromWavefrontFile(
        shapes_dir + spec.mesh, true, true);
    if (!mesh)
        throw std::runtime_error("Cannot load arm mesh: " + shapes_dir + spec.mesh);
    if (!spec.finger && geometry_scale != 1.0)
        mesh->Transform(chrono::VNULL, chrono::ChMatrix33<>(geometry_scale));

    auto visual = chrono_types::make_shared<chrono::ChVisualShapeTriangleMesh>();
    visual->SetMesh(mesh);
    visual->SetMutable(false);
    // Colour is applied once at the end of the constructor; see the GetBodies() loop.
    body->AddVisualShape(visual, chrono::ChFramed(chrono::VNULL, chrono::QUNIT));

    body->EnableCollision(false);

    system->AddBody(body);
    return body;
}

template <class LinkT>
std::shared_ptr<LinkT> AddLink(chrono::ChSystem* system,
                               std::shared_ptr<chrono::ChBody> body_1,
                               std::shared_ptr<chrono::ChBody> body_2,
                               const chrono::ChFramed& frame) {
    auto link = chrono_types::make_shared<LinkT>();
    link->Initialize(body_1, body_2, frame);
    system->AddLink(link);
    return link;
}

std::shared_ptr<chrono::ChBodyAuxRef> RequireBody(chrono::ChSystem* system, const std::string& name) {
    auto body = std::dynamic_pointer_cast<chrono::ChBodyAuxRef>(system->SearchBody(name));
    if (!body)
        throw std::runtime_error("Imported LRV arm is missing body: " + name);
    return body;
}

}  // namespace

LrvArm::LrvArm(chrono::ChSystem* system,
               std::shared_ptr<chrono::ChBody> chassis_body,
               const std::string& amd_uw_data_path,
               const chrono::ChVector3d& mount_pos,
               const chrono::ChQuaternion<>& mount_rot,
               bool import_solidworks,
               const std::string& name_prefix,
               const std::string& arm_model_relative_path,
               const std::string& shapes_relative_path,
               bool parked_rigid,
               double geometry_scale)
    : m_system(system),
      m_chassis_body(std::move(chassis_body)),
      m_geometry_scale(geometry_scale),
      // Every rank writes to one stdout, so an untagged "[LrvArm]" line cannot be
      // attributed to a machine. Four builders interleaving grab diagnostics in one
      // file is how a 0.76 m miss on one of them gets read as a property of another.
      m_log_tag(name_prefix.empty() ? std::string("rover") : name_prefix) {
    if (m_geometry_scale <= 0.0)
        throw std::invalid_argument("Arm geometry scale must be positive.");
    if (m_chassis_body)
        m_mount_rot_chassis = m_chassis_body->GetRot().GetConjugate() * mount_rot;

    std::string data_path = amd_uw_data_path;
    if (!data_path.empty() && data_path.back() != '/')
        data_path += "/";
    const std::string shapes_dir = data_path + shapes_relative_path;
    bool imported = false;
#ifdef AMD_UW_USE_SOLIDWORKS_IMPORTER
    std::string arm_file;
    if (import_solidworks && m_geometry_scale == 1.0) {
        arm_file = data_path + arm_model_relative_path;

        {
            chrono::parsers::ChPythonEngine importer;
#ifdef PYCHRONO_MODULE_DIR
            // The exported SolidWorks file does `import pychrono`. The embedded
            // interpreter only finds it if the Chrono build's python bindings are on
            // sys.path, so add the build-configured location (idempotent if the
            // environment already exports it via PYTHONPATH).
            importer.Run(std::string("import sys\n"
                                     "p = r'") + PYCHRONO_MODULE_DIR + "'\n"
                         "if p not in sys.path:\n"
                         "    sys.path.insert(0, p)\n");
#endif
            importer.ImportSolidWorksSystem(arm_file, *system);
        }

        m_end_effector = RequireBody(system, "endeffector-1");
        m_biceps = RequireBody(system, "bicep-1");
        m_base = RequireBody(system, "base-1");
        m_shoulder = RequireBody(system, "shoulder-1");
        m_elbow = RequireBody(system, "elbow-1");
        m_wrist = RequireBody(system, "wrist-1");
        m_finger_2 = RequireBody(system, "finger-2");
        m_finger_1 = RequireBody(system, "finger-1");

        // Place imported bodies at exactly the manual-construction poses before
        // building joints from the shared mount-based frames below.
        {
            const std::array<std::shared_ptr<chrono::ChBodyAuxRef>, 8> imported_bodies = {
                m_end_effector, m_biceps, m_base, m_shoulder, m_elbow, m_wrist, m_finger_2, m_finger_1};
            for (size_t i = 0; i < imported_bodies.size(); ++i) {
                const auto& spec = arm_bodies[i];
                const chrono::ChVector3d P =
                    (std::string(spec.name) == "base-1") ? mount_pos : mount_pos + mount_rot.Rotate(spec.pos);
                const chrono::ChQuaternion<> R = mount_rot * spec.rot;
                imported_bodies[i]->SetFixed(false);
                imported_bodies[i]->SetFrameRefToAbs(chrono::ChFramed(P, R));
            }
        }
        imported = true;
    }
#endif
    if (!imported) {
        m_end_effector =
            CreateBody(system, arm_bodies[0], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
        m_biceps =
            CreateBody(system, arm_bodies[1], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
        m_base =
            CreateBody(system, arm_bodies[2], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
        m_shoulder =
            CreateBody(system, arm_bodies[3], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
        m_elbow =
            CreateBody(system, arm_bodies[4], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
        m_wrist =
            CreateBody(system, arm_bodies[5], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
        m_finger_2 =
            CreateBody(system, arm_bodies[6], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
        m_finger_1 =
            CreateBody(system, arm_bodies[7], shapes_dir, mount_pos, mount_rot, name_prefix, m_geometry_scale);
    }

    // A solid cap stays on the end effector behind the hinged jaws.
    const auto scoop_mat = MakeContactMaterial(system->GetContactMethod(), 0.9f);
    scoop_mat->SetRollingFriction(0.5f);
    // End-effector local X is vertical and local +Z points out toward the rock.
    m_end_effector->EnableCollision(true);

    // Close the opening under the claw joint, on the proximal (-Z) side of
    // the pocket. Attach to the end effector, not the rotating jaw cheeks.
    // Jaw plates start at effector Z=0.08 when closed; the cap ends at 0.07.
    // Spans the full pocket in X and reaches 0.01 past each hinge in Y, as before.
    const chrono::ChVector3d roof_size(2.0 * jaw_pivot_y, 2.0 * (jaw_pivot_y + 0.01), jaw_plate_thickness);
    const chrono::ChFramed roof_frame(chrono::ChVector3d(claw_center_x, 0.0, 0.06), chrono::QUNIT);
    m_end_effector->AddVisualShape(
        chrono_types::make_shared<chrono::ChVisualShapeBox>(roof_size.x(), roof_size.y(), roof_size.z()),
        roof_frame);
    m_end_effector->AddCollisionShape(
        chrono_types::make_shared<chrono::ChCollisionShapeBox>(scoop_mat, roof_size.x(), roof_size.y(), roof_size.z()),
        roof_frame);

    const auto effector_frame = m_end_effector->GetFrameRefToAbs();
    const std::array<std::shared_ptr<chrono::ChBodyAuxRef>, 2> jaws = {m_finger_1, m_finger_2};
    const std::array<double, 2> jaw_side = {1.0, -1.0};
    for (size_t i = 0; i < jaws.size(); ++i) {
        const double side = jaw_side[i];
        const chrono::ChVector3d pivot_local(0.0, side * jaw_pivot_y, 0.05);
        const chrono::ChVector3d pivot_world = effector_frame.TransformPointLocalToParent(pivot_local);
        const auto open_rot = effector_frame.GetRot() * chrono::QuatFromAngleX(-side * jaw_open_angle);
        jaws[i]->SetFrameRefToAbs(chrono::ChFramed(pivot_world, open_rot));
        jaws[i]->SetMass(1.0);
        jaws[i]->SetFrameCOMToRef(chrono::ChFramed(chrono::VNULL, chrono::QUNIT));
        jaws[i]->SetInertiaXX(chrono::ChVector3d(0.01, 0.02, 0.015));
        jaws[i]->SetInertiaXY(chrono::VNULL);
        jaws[i]->EnableCollision(true);
        SetVisualShapesVisible(jaws[i], false);

        // Four moving plates per jaw; the cap above stays on the end effector.
        // Hook and cheeks run from the back plate's inner face to the claw centreline.
        const double plate_width_x = 2.0 * jaw_pivot_y;
        const double inward_y = -side * 0.5 * (jaw_pivot_y + 0.5 * jaw_plate_thickness);
        const double inward_len = jaw_pivot_y - 0.5 * jaw_plate_thickness;
        const double cheek_x = claw_inner_half + 0.5 * jaw_plate_thickness;
        const std::array<std::array<double, 6>, 4> jaw_parts = {{
            // 1. Main back plate (shortened in Z so it doesn't hit the rover chassis)
            {{claw_center_x, -side * 0.5 * jaw_plate_thickness, 0.15, plate_width_x, jaw_plate_thickness, 0.24}},

            // 2. Tip hook (angles 90 deg inward to meet exactly in the middle)
            // Reaches inward to close the gap between the hinge pivots.
            {{claw_center_x, inward_y, 0.26, plate_width_x, inward_len, jaw_plate_thickness}},

            // 3. Left Cheek (side wall to keep rocks from sliding out)
            {{claw_center_x - cheek_x, inward_y, 0.15, jaw_plate_thickness, inward_len, 0.24}},

            // 4. Right Cheek (side wall to keep rocks from sliding out)
            {{claw_center_x + cheek_x, inward_y, 0.15, jaw_plate_thickness, inward_len, 0.24}},
        }};
        for (const auto& part : jaw_parts) {
            const chrono::ChVector3d center(part[0], part[1], part[2]);
            jaws[i]->AddVisualShape(chrono_types::make_shared<chrono::ChVisualShapeBox>(part[3], part[4], part[5]),
                                    chrono::ChFramed(center, chrono::QUNIT));
            jaws[i]->AddCollisionShape(
                chrono_types::make_shared<chrono::ChCollisionShapeBox>(scoop_mat, part[3], part[4], part[5]),
                chrono::ChFramed(center, chrono::QUNIT));
        }
    }

    // One grey for every arm, applied here because this is the only point both
    // construction paths reach: the SolidWorks importer builds its own visual shapes,
    // and the LRV arm takes that path. See ArmGrey.
    for (const auto& arm_body : GetBodies())
        ApplyColorToVisualShapes(arm_body, ArmGrey());

    if (parked_rigid) {
        const std::array<std::shared_ptr<chrono::ChBodyAuxRef>, 8> parked_bodies = {
            m_end_effector, m_biceps, m_base, m_shoulder, m_elbow, m_wrist, m_finger_2, m_finger_1};
        for (const auto& body : parked_bodies) {
            body->EnableCollision(false);
            body->SetFixed(true);
        }
        return;
    }

    // Both builds now place the arm bodies at the same mount-based poses before
    // this point, so the joints use identical mount-based frames.
    const auto joint_base_shoulder =
        TransformFrame({{-5.74189588383473e-19, 7.96390791413929e-18, 0.127}, chrono::QUNIT},
                       mount_pos, mount_rot, m_geometry_scale);
    const auto joint_shoulder_biceps =
        TransformFrame({{-8.07010409222406e-17, 1.5234866438078e-16, 0.325155513123522},
                        {1.17756934401283e-16, -1.17756934401283e-16, 0.707106781186548, -0.707106781186547}},
                       mount_pos, mount_rot, m_geometry_scale);
    const auto joint_biceps_elbow =
        TransformFrame({{-1.27, -2.66188598930217e-16, 0.325155513123522},
                        {0.707106781186548, -0.707106781186547, -1.17756934401283e-16, 1.17756934401283e-16}},
                       mount_pos, mount_rot, m_geometry_scale);
    const auto joint_elbow_effector =
        TransformFrame({{-2.413, -0.0190500000000001, 0.325155513123522},
                        {0.707106781186548, -0.707106781186547, -2.17894099802631e-33, 2.17894099802631e-33}},
                       mount_pos, mount_rot, m_geometry_scale);
    const auto joint_effector =
        TransformFrame({{-2.6924, -9.00811551237124e-16, 0.325155513123523},
                        {-3.92523114670944e-17, 3.92523114670943e-17, -0.707106781186547, 0.707106781186548}},
                       mount_pos, mount_rot, m_geometry_scale);

    m_wrist_lock = AddLink<chrono::ChLinkLockLock>(system, m_end_effector, m_wrist, joint_effector);
    m_motor_base_shoulder =
        AddLink<chrono::ChLinkMotorRotationAngle>(system, m_base, m_shoulder, joint_base_shoulder);
    m_motor_shoulder_biceps =
        AddLink<chrono::ChLinkMotorRotationAngle>(system, m_shoulder, m_biceps, joint_shoulder_biceps);
    m_motor_biceps_elbow = AddLink<chrono::ChLinkMotorRotationAngle>(system, m_biceps, m_elbow, joint_biceps_elbow);
    m_motor_elbow_effector =
        AddLink<chrono::ChLinkMotorRotationAngle>(system, m_elbow, m_end_effector, joint_elbow_effector);
    const chrono::ChQuaternion<> hinge_rot = effector_frame.GetRot() * chrono::QuatFromAngleY(chrono::CH_PI_2);
    const std::array<chrono::ChVector3d, 2> jaw_pivots = {
        effector_frame.TransformPointLocalToParent({0.0, jaw_pivot_y, 0.05}),
        effector_frame.TransformPointLocalToParent({0.0, -jaw_pivot_y, 0.05}),
    };
    m_motor_finger_1 = AddLink<chrono::ChLinkMotorRotationAngle>(
        system, m_end_effector, m_finger_1, chrono::ChFramed(jaw_pivots[0], hinge_rot));
    m_motor_finger_2 = AddLink<chrono::ChLinkMotorRotationAngle>(
        system, m_end_effector, m_finger_2, chrono::ChFramed(jaw_pivots[1], hinge_rot));
    const std::array<std::shared_ptr<chrono::ChLinkMotorRotationAngle>, 2> finger_motors = {
        m_motor_finger_1, m_motor_finger_2};
    for (int i = 0; i < 2; ++i) {
        m_finger_fn[i] = chrono_types::make_shared<chrono::ChFunctionSetpoint>();
        m_finger_fn[i]->SetSetpointAndDerivatives(0.0, 0.0, 0.0);
        finger_motors[i]->SetAngleFunction(m_finger_fn[i]);
    }

    // One setpoint function per joint, attached once and then mutated in place by
    // AdvanceJointCommands. Attaching a freshly allocated function every step would
    // also work but allocates four shared_ptrs per arm per 5e-4 s step.
    //
    // The motors are built at angle 0, which in theta[] terms is {-pi, 0, 0, 0} --
    // the same value m_cmd_theta / m_applied_theta are initialised to, so the arm
    // starts already at its commanded pose and the first step demands nothing.
    const std::array<std::shared_ptr<chrono::ChLinkMotorRotationAngle>, 4> joint_motors = {
        m_motor_base_shoulder, m_motor_shoulder_biceps, m_motor_biceps_elbow, m_motor_elbow_effector};
    for (int i = 0; i < 4; ++i) {
        m_joint_fn[i] = chrono_types::make_shared<chrono::ChFunctionSetpoint>();
        m_joint_fn[i]->SetSetpointAndDerivatives(MotorAngleForJoint(i, m_applied_theta[i]), 0.0, 0.0);
        joint_motors[i]->SetAngleFunction(m_joint_fn[i]);
    }

    m_chassis_lock =
        AddLink<chrono::ChLinkLockLock>(system, m_chassis_body, m_base, chrono::ChFramed(mount_pos, mount_rot));

#ifdef AMD_UW_USE_SOLIDWORKS_IMPORTER
    if (imported)
        std::cout << "[LrvArm " + m_log_tag + "] imported SolidWorks arm via ChPythonEngine: " << arm_file << "\n";
#endif
}

bool LrvArm::StartPickPlace(double command_seq,
                            int target_index,
                            std::shared_ptr<chrono::ChBodyAuxRef> rock,
                            const chrono::ChVector3d& grab_target_world,
                            const chrono::ChVector3d& place_target_world,
                            double time,
                            const std::array<double, 4>* grab_theta_override,
                            const std::array<double, 4>* place_theta_override) {
    if (!rock) {
        m_target_rock.reset();
        m_status.command_seq = command_seq;
        m_status.target_index = target_index;
        FinishFailed(1);
        return false;
    }

    OpenGripper();

    m_status.command_seq = command_seq;
    m_status.target_index = target_index;
    m_status.state = 1;
    m_status.success = false;
    m_status.error_code = 0;
    m_target_rock = std::move(rock);
    // Keep the target dynamic and collidable for the whole grasp and carry. The
    // jaws must support it through contact, not through a fixed-body shortcut.
    m_target_rock->SetFixed(false);
    m_target_rock->EnableCollision(true);
    m_grab_target_world = grab_target_world;
    m_place_target_world = place_target_world;
    m_start_time = time;
    m_phase_time = time;
    m_next_tick = time;
    m_close_pos = 0.0;
    m_contact_since = -1.0;
    m_hold_backoff_total = 0.0;
    m_grip_checked = false;
    m_grasp_retries = 0;
    m_bent_arm = false;
    m_fail_after_stow = false;
    m_fail_raising = false;

    // Python is the sole IK authority: both the grab and place poses must arrive
    // in the arm_cmd. The C++ IK and closed-loop reach correction have been
    // removed, so a command that is missing a solved pose fails cleanly instead
    // of silently self-solving with a different solver/frame.
    if (!grab_theta_override) {
        std::cout << "[LrvArm " + m_log_tag + "] no grab theta in command -> failing (C++ IK removed)\n";
        FinishFailed(2);
        return false;
    }
    if (!place_theta_override) {
        std::cout << "[LrvArm " + m_log_tag + "] no place theta in command -> failing (C++ IK removed)\n";
        FinishFailed(2);
        return false;
    }
    // Reject a pose the arm cannot legally hold BEFORE commanding the motors to it.
    // The existing divergence_abort check in APPROACH is too late: it measures the
    // gripper error only after the arm has already swung to the pose, which for a
    // target inside the rover means after the fingers have been driven into the
    // chassis. See min_grab_reach_xy.
    {
        const double min_reach = min_grab_reach_xy * m_geometry_scale;
        const double max_reach = max_grab_reach_xy * m_geometry_scale;
        const double min_local_z = min_grab_local_z * m_geometry_scale;
        const chrono::ChVector3d local = GetIkFrameRot().RotateBack(grab_target_world - GetIkFramePos());
        const double reach_xy = std::hypot(local.x(), local.y());
        if (reach_xy < min_reach || reach_xy > max_reach || local.z() < min_local_z) {
            std::cout << "[LrvArm " + m_log_tag + "] grab target OUT OF ENVELOPE: local=(" << local.x() << ", " << local.y()
                      << ", " << local.z() << ") reach_xy=" << reach_xy << " m, allowed [" << min_reach
                      << ", " << max_reach << "] and z >= " << min_local_z << " (geometry_scale "
                      << m_geometry_scale
                      << "). The vehicle is parked wrong for this rock; refusing to fold the arm through "
                         "itself to reach it.\n";
            FinishFailed(5);
            return false;
        }
    }

    m_grab_theta = *grab_theta_override;
    m_place_theta = *place_theta_override;

    std::cout << "[LrvArm " + m_log_tag + "] grab_theta=(" << m_grab_theta[0] << "," << m_grab_theta[1] << ","
              << m_grab_theta[2] << "," << m_grab_theta[3] << ") -> starting APPROACH\n";

    // Stage 0 of the approach: fold up in place before anything swings. See
    // ApproachStage.
    m_approach_stage = ApproachStage::RAISE;
    CommandJointAngles(RaisedPose());
    m_phase = Phase::APPROACH;
    return true;
}

void LrvArm::Update(double time) {
    // Before the phase early-out: the slew has to keep running in IDLE/DONE/FAILED
    // too. STOWING calls FinishDone() after stow_hold_time, and the arm may still be
    // travelling to the stow pose at that moment -- stopping the slew there would
    // freeze it mid-swing and leave the motors holding a pose they never reached.
    AdvanceJointCommands(time);
    // Also before the early-out: see log_claw_other_contacts.
    LogClawOtherContacts(time);

    if (m_phase == Phase::IDLE || m_phase == Phase::DONE || m_phase == Phase::FAILED)
        return;

    LogClawContacts(time);
    ClawForceGuard(time);

    if (m_phase == Phase::ABORTING) {
        // Jaws are opening on a rock the claw may still hold; joint commands are left
        // alone so the arm finishes its current move smoothly. Report the failure only
        // once the rock is out of contact with the claw AND at rest, because the
        // builder's bridge freezes it in place the moment it sees FAILED: frozen in the
        // claw it is an immovable body the motors drive into, and frozen mid-fall it is
        // left hanging in the air.
        if (m_abort_wait_stop) {
            if (JointCommandError() >= 0.01 && time - m_phase_time < abort_timeout)
                return;  // still braking
            m_abort_wait_stop = false;
            OpenGripper();
            m_phase_time = time;  // the clear/timeout windows start once the jaws open
            m_contact_since = time;
        }
        const auto contact = GetBucketContactState(
            m_system, m_end_effector.get(), m_finger_1.get(), m_finger_2.get(), m_target_rock.get());
        if (contact.AnyJaw() || contact.bucket || m_target_rock->GetPosDt().Length() > settle_speed_tol)
            m_contact_since = time;  // last time the rock was touching the claw or moving
        const bool clear = m_applied_close_pos <= 0.005 && time - m_contact_since >= abort_clear_time;
        const double elapsed = time - m_phase_time;
        // Still held after abort_timeout: fold the arm up in place to pull the open
        // claw off the rock, the same move RETRACTING makes. Issued once.
        if (!clear && elapsed > abort_timeout && !m_abort_folding) {
            m_abort_folding = true;
            std::cout << "[LrvArm " + m_log_tag + "] ABORTING: rock still in the claw after " << elapsed
                      << " s; raising the arm to shed it\n";
            CommandJointAngles(RaisedPose());
        }
        if (clear || elapsed > abort_hard_timeout) {
            std::cout << "[LrvArm " + m_log_tag + "] ABORTING->FAILED t=" << time << " error_code=" << m_abort_error
                      << (clear ? " (rock at rest, clear of the claw)" : " (timeout, rock may still touch the claw)")
                      << "\n";
            FailAfterStow(time, m_abort_error);
        }
        return;
    }

    // Not while a failed pick is stowing: Abort from there would restart the stow forever.
    if (!m_fail_after_stow && time - m_start_time > total_timeout) {
        Abort(time, 4);
        return;
    }

    if (m_target_rock && m_phase >= Phase::APPROACH && m_phase <= Phase::PLACING) {
        // Launched means fast in the world AND relative to the claw. World speed alone
        // flags a rock carried in the builder's claw, which legitimately moves at 5+ m/s
        // (the 2x arm's tip at 1.5 rad/s joint slew; run_20261020_205818, t=24.0).
        // Relative speed alone flags a rock lying still while the claw swings past it
        // during the approach (run_20261022_180153: every grab aborted with the rock at
        // v=0 and the claw at 5-8 m/s).
        const double v_abs = m_target_rock->GetPosDt().Length();
        const double w_abs = m_target_rock->GetAngVelParent().Length();
        const double v_rel = (m_target_rock->GetPosDt() - m_end_effector->GetPosDt()).Length();
        const double w_rel = (m_target_rock->GetAngVelParent() - m_end_effector->GetAngVelParent()).Length();
        if ((v_abs > 5.0 && v_rel > 5.0) || (w_abs > 40.0 && w_rel > 40.0)) {
            PrintRockDiagnostic(m_system, m_target_rock.get(), m_log_tag, time);
            std::cout << "[LrvArm " + m_log_tag + "] rock launched (v=" << v_abs << " v_rel=" << v_rel
                      << " w=" << w_abs << " w_rel=" << w_rel << ") t=" << time << " -> aborting grab\n";
            m_target_rock->SetPosDt(chrono::VNULL);
            m_target_rock->SetAngVelParent(chrono::VNULL);
            Abort(time, 6);
            return;
        }
    }

    if (m_phase == Phase::APPROACH) {
        const double elapsed = time - m_phase_time;
        // Each stage starts only once the previous one has ARRIVED (the slewed setpoint
        // has reached its command; the motors track it exactly). Base yaw used to swing
        // together with the shoulder while the elbow straightened, so the open claw swept
        // sideways at working height and could strike the target or a frozen neighbour
        // in the heap side-on (run_20261020_205818). Now the arm raises, turns to face the
        // rock, moves to a hover pose above it, and only then lowers onto it.
        //
        // No stage straightens the elbow while the shoulder is low. (Coming from stow,
        // HOVER does pass the elbow through 0, but with the shoulder still ~45 deg up, so
        // the claw is metres above the ground.) Folding to the stow elbow angle straight
        // from a grab pose swept the claw 1.5 m outward through the heap: it flung
        // seed_rock_b0_2 5 m and every later grab came down where the rock used to be
        // (run_20261022_182328, t=165). A straight arm at the grab shoulder angle puts the
        // builder's claw 5.1 m out over a target 2.9 m away, and lowering from there drags
        // it inward across the pile.
        if (!m_bent_arm) {
            if (JointCommandError() >= 0.01)
                return;
            switch (m_approach_stage) {
                case ApproachStage::RAISE: {
                    m_approach_stage = ApproachStage::YAW;
                    auto yawed = m_cmd_theta;  // the raised pose, now arrived
                    yawed[0] = m_grab_theta[0];
                    CommandJointAngles(yawed);
                    break;
                }
                case ApproachStage::YAW:
                    m_approach_stage = ApproachStage::HOVER;
                    CommandJointAngles({m_grab_theta[0], m_grab_theta[1] + hover_lift, m_grab_theta[2],
                                        m_grab_theta[3] - hover_lift});
                    break;
                case ApproachStage::HOVER:
                    // Lowering runs at scoop_approach_rate; see AdvanceJointCommands.
                    m_approach_stage = ApproachStage::LOWER;
                    CommandJointAngles(m_grab_theta);
                    m_bent_arm = true;
                    m_phase_time = time;  // begin settle window for the first correction
                    break;
                case ApproachStage::LOWER:
                    break;
            }
            std::cout << "[LrvArm " + m_log_tag + "] approach stage " << static_cast<int>(m_approach_stage)
                      << " t=" << time << "\n";
            return;
        }
        // A jaw touching the rock on the way down only short-cuts to closure when the
        // claw is already close to the grab target and the jaws are fully open (on a
        // regrasp they may still be opening). Otherwise the rock is beside the claw,
        // and closing there just pushes it away.
        const auto approach_contact = GetBucketContactState(
            m_system, m_end_effector.get(), m_finger_1.get(), m_finger_2.get(), m_target_rock.get());
        const double approach_err = (m_grab_target_world - GripperCenter()).Length();
        if (approach_contact.AnyJaw() && approach_err <= grab_accept_dist * m_geometry_scale &&
            m_applied_close_pos <= 0.005) {
            std::cout << "[LrvArm " + m_log_tag + "] BUCKET CONTACT during approach t=" << time
                      << " |gripper-target|=" << approach_err << "; holding pose and closing claw\n";
            // Stop where the contact happened instead of shoving the rock the rest of
            // the way, and lift from this pose rather than the original grab pose.
            m_grab_theta = m_applied_theta;
            CommandJointAngles(m_grab_theta);
            m_phase = Phase::SCOOPING;
            m_phase_time = time;
            m_next_tick = time;
            m_contact_since = -1.0;
                    m_hold_backoff_total = 0.0;
            return;
        }
        // Opposite finger velocities can cancel while the wrist rotates, so test each
        // body's speed independently and require the joint command profile to finish.
        double joint_pose_error = 0.0;
        double max_joint_rate = 0.0;
        for (size_t i = 0; i < m_cmd_theta.size(); ++i) {
            joint_pose_error = std::max(joint_pose_error, std::abs(m_cmd_theta[i] - m_applied_theta[i]));
            max_joint_rate = std::max(max_joint_rate, std::abs(m_applied_rate[i]));
        }
        const double tool_speed = ToolSpeed();
        const bool settled = joint_pose_error < 0.01 && max_joint_rate < 0.01 && tool_speed < settle_speed_tol;
        if (elapsed < approach_min_settle)
            return;
        if (!settled) {
            if (elapsed < approach_timeout)
                return;
            std::cout << "[LrvArm " + m_log_tag + "] approach did not settle after " << elapsed
                      << " s: joint_error=" << joint_pose_error << " rad max_joint_rate=" << max_joint_rate
                      << " rad/s tool_speed=" << tool_speed << " m/s -> failing\n";
            FailAfterStow(time, 2);
            return;
        }

        // Measure the actual settled gripper error against the true rock target.
        const auto gc = GripperCenter();
        const double err = (m_grab_target_world - gc).Length();

        // A grab pose Python solved should settle near the rock. A gross miss means
        // the pose was bad (unreachable / wrong frame); fail cleanly instead of
        // clamping the fingers onto empty space.
        if (err > divergence_abort * m_geometry_scale) {
            std::cout << "[LrvArm " + m_log_tag + "] grab pose diverged err=" << err << " (limit "
                      << divergence_abort * m_geometry_scale << ") -> failing\n";
            FailAfterStow(time, 2);
            return;
        }

        // A solved target only gets the scoop into position. Pickup is confirmed later
        // by the solver's actual bucket-to-rock contact force, never by target distance.
        if (err > grab_accept_dist * m_geometry_scale) {
            std::cout << "[LrvArm " + m_log_tag + "] settled grab pose missed target: err=" << err
                      << " m (accept " << grab_accept_dist * m_geometry_scale << " m) -> failing\n";
            FailAfterStow(time, 2);
            return;
        }

        const auto rref = m_target_rock ? m_target_rock->GetFrameRefToAbs().GetPos() : chrono::VNULL;
        std::cout << "[LrvArm " + m_log_tag + "] APPROACH->SCOOPING t=" << time
                  << " |gripper-target|=" << err
                  << " |gripper-rockREF|xy=" << std::hypot(gc.x() - rref.x(), gc.y() - rref.y()) << "\n";
        m_phase = Phase::SCOOPING;
        m_phase_time = time;
        m_next_tick = time;
        m_contact_since = -1.0;
            m_hold_backoff_total = 0.0;
        return;
    }

    if (time < m_next_tick)
        return;
    m_next_tick = time + control_dt;

    if (m_phase == Phase::SCOOPING) {
        // Read the contact sensors on the jaws and the bucket (roof)
        const auto contact = GetBucketContactState(
            m_system, m_end_effector.get(), m_finger_1.get(), m_finger_2.get(), m_target_rock.get());

        // Held if both jaws clamp it, or one jaw and the roof once the jaws are closed
        // far enough to cradle it. The roof alone resting on the rock while one jaw
        // grazes its side is the common false positive, so that needs the closure.
        const bool clamped = contact.jaw_1 && contact.jaw_2;
        const bool cradled = contact.AnyJaw() && contact.bucket && m_applied_close_pos >= min_cradle_closure;
        // A single 0.1 s contact snapshot is not a grip; require it to persist, and HOLD
        // the jaws while it does. Closing on through the dwell drove each jaw another
        // ~5.5 deg (~2.5 cm at the tip) into a rock the rigid motors cannot yield to, and
        // spun it up to 40-55 rad/s (run_20261022_182328: four "rock launched" aborts, all
        // with both jaws in contact). If the contact goes away, closing resumes.
        if (clamped || cradled) {
            if (m_contact_since < 0.0)
                m_contact_since = time;
            m_close_pos = m_applied_close_pos;
            CommandFingerPosition(m_close_pos);
        } else {
            m_contact_since = -1.0;
        }
        const bool snug = m_contact_since >= 0.0 && time - m_contact_since >= scoop_contact_dwell;

        if (snug) {
            std::cout << "[LrvArm " + m_log_tag + "] CLAW SNUG t=" << time << " jaw_closure=" << m_applied_close_pos
                      << (clamped ? " (clamped)" : " (cradled)") << "; locking jaws and beginning lift\n";
            m_lift_angle = m_grab_theta[1];
            m_phase = Phase::LIFTING;
            m_phase_time = time;
            m_lift_rock_z = m_target_rock->GetPos().z();
            m_lift_tool_z = m_end_effector->GetPos().z();
            m_grip_checked = false;

            // Freeze the jaws where they are. The command runs up to one tick ahead of
            // the slewed closure, so holding the command would keep squeezing. Backing
            // off (the old -0.005) released a clamp outright and dropped the rock.
            m_close_pos = m_applied_close_pos;
            CommandFingerPosition(m_close_pos);
            return;
        }

        // Keep rotating the jaws inward since we haven't secured the rock yet.
        if (m_contact_since >= 0.0)
            return;  // holding through the dwell
        m_close_pos = std::min(m_close_pos + jaw_close_rate * control_dt, finger_close_pos);
        CommandFingerPosition(m_close_pos);

        // Closed all the way without a confirmed grip. The rock may still be loosely
        // cradled, so lift anyway and let the grip check in LIFTING decide.
        if (m_applied_close_pos >= finger_close_pos - 1e-6) {
            std::cout << "[LrvArm " + m_log_tag + "] CLAW CLOSED FULLY t=" << time << "; beginning lift\n";
            m_lift_angle = m_grab_theta[1];
            m_phase = Phase::LIFTING;
            m_phase_time = time;
            m_lift_rock_z = m_target_rock->GetPos().z();
            m_lift_tool_z = m_end_effector->GetPos().z();
            m_grip_checked = false;
            return;
        }
        if (time - m_phase_time > scoop_timeout) {
            std::cout << "[LrvArm " + m_log_tag + "] claw closure timed out t=" << time << "\n";
            Regrasp(time, "closure timed out");
            return;
        }
        return;
    }

    if (m_phase == Phase::LIFTING) {
        if (time - m_phase_time < lift_delay)
            return;

        // Confirm the rock is coming up with the claw before carrying it to the bed.
        // Checked once at grip_check_rise and again at the top of the lift.
        const double tool_rise = m_end_effector->GetPos().z() - m_lift_tool_z;
        if (!m_grip_checked && tool_rise >= grip_check_rise) {
            m_grip_checked = true;
            if (!RockRisingWithClaw(tool_rise)) {
                Regrasp(time, "rock did not rise with the claw");
                return;
            }
        }

        const double diff = lift_theta2 - m_lift_angle;
        if (std::abs(diff) <= lift_speed * control_dt) {
            if (!RockRisingWithClaw(tool_rise)) {
                Regrasp(time, "rock not in the claw at the top of the lift");
                return;
            }
            // Carry in stages, like the approach: swing round at full lift height first,
            // then bring the claw in over the bed, then down. See CarryStage.
            m_carry_stage = CarryStage::SWING;
            auto swung = m_cmd_theta;  // the top-of-lift pose
            swung[0] = m_place_theta[0];
            CommandJointAngles(swung);
            m_phase = Phase::PLACING;
            m_phase_time = time;
            std::cout << "[LrvArm " + m_log_tag + "] carry stage 0 (swing at lift height) t=" << time << "\n";
            return;
        }

        m_lift_angle += std::copysign(lift_speed * control_dt, diff);
        
        // Counter-rotate the wrist to keep the claw level relative to the ground. 
        // This prevents the arm from levering the rock into the dirt as the shoulder arcs up.
        double shoulder_delta = m_lift_angle - m_grab_theta[1];
        CommandJointAngles({m_grab_theta[0], m_lift_angle, m_grab_theta[2], m_grab_theta[3] - shoulder_delta});
        return;
    }

    if (m_phase == Phase::PLACING) {
        // One joint-space move from the top of the lift to the place pose swung the base
        // and lowered the arm at the same time, so the claw came down diagonally over a
        // bed wall. In run_20261022_182328 (t=195.8) the rock clipped the side wall and
        // the uncapped motors shoved the trailer 30 deg round its hitch; the bed slid out
        // from under the place target and the rock was dropped onto the wall and rolled
        // off. Now: swing at lift height, tuck in over the bed with the shoulder still
        // up, come down to a hover pose above the drop point, then lower slowly onto it.
        // All but the last stage run at carry_slew_rate; see AdvanceJointCommands.
        if (m_carry_stage != CarryStage::LOWER) {
            if (JointCommandError() >= 0.01)
                return;
            const double hover_shoulder = m_place_theta[1] + place_hover_lift;
            switch (m_carry_stage) {
                case CarryStage::SWING: {
                    m_carry_stage = CarryStage::TUCK;
                    // Elbow and wrist to their place values with the shoulder held at
                    // whichever is higher, lift height or hover height; wrist compensated
                    // for the extra shoulder so the claw keeps the place attitude.
                    const double shoulder = std::max(m_cmd_theta[1], hover_shoulder);
                    CommandJointAngles({m_place_theta[0], shoulder, m_place_theta[2],
                                        m_place_theta[3] - (shoulder - m_place_theta[1])});
                    break;
                }
                case CarryStage::TUCK:
                    // Shoulder down to hover height. A pure shoulder rotation, so the claw
                    // only descends along its arc and never dips below the hover height.
                    m_carry_stage = CarryStage::HOVER;
                    CommandJointAngles({m_place_theta[0], hover_shoulder, m_place_theta[2],
                                        m_place_theta[3] - place_hover_lift});
                    break;
                case CarryStage::HOVER:
                    m_carry_stage = CarryStage::LOWER;
                    CommandJointAngles(m_place_theta);
                    m_phase_time = time;  // the release settle/timeout window starts here
                    break;
                case CarryStage::LOWER:
                    break;
            }
            std::cout << "[LrvArm " + m_log_tag + "] carry stage " << static_cast<int>(m_carry_stage)
                      << " t=" << time << "\n";
            return;
        }

        const double elapsed = time - m_phase_time;
        const double place_err = (GripperCenter() - m_place_target_world).Length();
        const double gripper_speed = ToolSpeed();
        const bool settled = gripper_speed < settle_speed_tol;
        // Release ONLY once the arm has actually come to rest at the place pose.
        // The rigid single-shot motors snap fast through the place pose (~1.4 m/s),
        // so releasing on proximity (place_err < place_tol) fires mid-swing and
        // FLINGS the rock off the bed (seen as |rock-place|~1.8 with the rock
        // launched a meter away). Waiting for `settled` drops it straight down.
        if ((elapsed >= place_min_settle && settled) || elapsed > place_timeout) {
            std::cout << "[LrvArm " + m_log_tag + "] PLACING->RELEASING t=" << time << " elapsed=" << elapsed
                      << " |gripper-place|=" << place_err << " gripper_speed=" << gripper_speed
                      << (elapsed > place_timeout ? " (timeout)" : "") << "\n";
            // Start opening while the rock remains a dynamic body in contact with the jaws.
            m_close_pos = 0.0;
            CommandFingerPosition(0.0);
            m_phase = Phase::OPENING;
            m_phase_time = time;
        }
        return;
    }

    // The rock stays dynamic and collidable during opening. Once the jaws have backed
    // away, the arm can retract and gravity/contact settle the rock into the bed or wall.
    if (m_phase == Phase::OPENING) {
        const bool jaws_open = m_applied_close_pos <= 0.005;
        if (jaws_open || time - m_phase_time > release_backoff_timeout) {
            std::cout << "[LrvArm " + m_log_tag + "] OPENING->RELEASING t=" << time
                      << " jaw_closure=" << m_applied_close_pos << " (open at <=0.005)"
                      << (jaws_open ? "" : " (timeout)") << "\n";
            m_phase = Phase::RELEASING;
            m_phase_time = time;
        }
        return;
    }

    // STOW IN TWO STAGES: fold up first, swing second.
    //
    // A single CommandJointAngles(stow_theta) from the place pose is a straight line in
    // JOINT space, and a straight line in joint space is a curved, DIPPING arc in Cartesian
    // space. Measured off a recording, the gripper left the drop point at bed-frame
    // (x=-0.056, z=+0.515), sagged to z=+0.226 while sweeping back to x=-0.402, and only
    // then climbed -- which put it through the tailgate standing at (x=-0.515, z=+0.090).
    // The gripper bounced off it, and the reaction threw the whole rover 74 mm into the air
    // (chassis z 3.603 -> 3.677, peak 0.365 m/s) on a vehicle that was fully braked.
    //
    // Nothing about that is specific to where the rock was dropped. The old 4x4 place grid
    // never released on the bed centreline, so the arc happened to miss the tailgate; aiming
    // at the bed centre moved the arc onto it. The dipping stow was always a hazard, it just
    // had not hit anything yet.
    //
    // ORDER MATTERS, and it is: elbow and wrist first, shoulder and yaw second.
    //
    // The shoulder is the joint the whole arm hangs off. Move it while the arm is still
    // extended over the bed and the gripper swings on the full length of the forearm --
    // 1.5 m of travel for a fraction of a radian at the shoulder -- which is the flick that
    // catches the tailgate. Folding the elbow and wrist FIRST brings the gripper in toward
    // the shoulder while the shoulder itself does not move, so the gripper leaves the bed
    // on a short arc under its own joints. Only then, with the arm compact, do the shoulder
    // and the base yaw run.
    //
    // Two orders were tried before this one and both failed the same way, by moving a joint
    // that swings the gripper before the arm was folded:
    //   * all of shoulder+elbow+wrist to stow at once, base yaw held. Folded and high is
    //     where it ends up, but getting there pulls the gripper INBOARD 1.5 m and dips it
    //     to z=+0.264 in the bed frame -- straight through the tailgate. Measured no better
    //     than no fix at all: min gap 0.120 m against 0.121 m.
    //   * shoulder alone to lift_theta2, the carry angle. The place pose reaches DOWN into
    //     the bed, so its shoulder angle is past the carry angle and commanding the carry
    //     angle lowers the shoulder rather than raising it.
    if (m_phase == Phase::RELEASING) {
        if (time - m_phase_time > release_hold_time) {
            // ELBOW AND WRIST ONLY. The base yaw and the shoulder both hold exactly where
            // the place pose left them.
            CommandJointAngles({m_applied_theta[0], m_applied_theta[1],
                                stow_theta[2], stow_theta[3]});
            m_phase = Phase::RETRACTING;
            m_phase_time = time;
        }
        return;
    }

    if (m_phase == Phase::RETRACTING) {
        // A failed pick raises straight up first (see FailAfterStow), then joins the
        // normal fold from the raised pose.
        if (m_fail_raising) {
            if (JointCommandError() >= 0.01 && time - m_phase_time < retract_timeout)
                return;
            m_fail_raising = false;
            CommandJointAngles({m_applied_theta[0], m_applied_theta[1], stow_theta[2], stow_theta[3]});
            m_phase_time = time;
            return;
        }
        const bool folded = std::abs(m_applied_theta[2] - stow_theta[2]) < retract_tol
                            && std::abs(m_applied_theta[3] - stow_theta[3]) < retract_tol;
        if (folded || time - m_phase_time > retract_timeout) {
            std::cout << "[LrvArm " + m_log_tag + "] RETRACTING->STOWING t=" << time
                      << (folded ? "" : " (timeout)") << "\n";
            CommandJointAngles(stow_theta);
            m_phase = Phase::STOWING;
            m_phase_time = time;
        }
        return;
    }

    if (m_phase == Phase::STOWING && time - m_phase_time > stow_hold_time) {
        if (m_fail_after_stow) {
            m_fail_after_stow = false;
            std::cout << "[LrvArm " + m_log_tag + "] stowed after failed pick t=" << time
                      << "; reporting error_code=" << m_fail_error << "\n";
            FinishFailed(m_fail_error);
        } else {
            FinishDone();
        }
    }
}

bool LrvArm::IsBusy() const {
    return m_phase == Phase::APPROACH || m_phase == Phase::SCOOPING || m_phase == Phase::LIFTING || m_phase == Phase::RETRACTING ||
           m_phase == Phase::PLACING || m_phase == Phase::OPENING || m_phase == Phase::RELEASING || m_phase == Phase::STOWING ||
           m_phase == Phase::ABORTING;
}

ArmStatusSnapshot LrvArm::GetStatus() const {
    return m_status;
}

const char* LrvArm::GetPhaseName() const {
    switch (m_phase) {
        case Phase::IDLE: return "IDLE";
        case Phase::APPROACH: return "APPROACH";
        case Phase::SCOOPING: return "SCOOPING";
        case Phase::LIFTING: return "LIFTING";
        case Phase::PLACING: return "PLACING";
        case Phase::OPENING: return "OPENING";
        case Phase::RELEASING: return "RELEASING";
        case Phase::RETRACTING: return "RETRACTING";
        case Phase::STOWING: return "STOWING";
        case Phase::DONE: return "DONE";
        case Phase::FAILED: return "FAILED";
        case Phase::ABORTING: return "ABORTING";
    }
    return "?";
}

chrono::ChVector3d LrvArm::GetIkFramePos() const {
    return m_base ? m_base->GetPos() : chrono::VNULL;
}

double LrvArm::BaseOffsetFromChassis() const {
    if (!m_base || !m_chassis_body)
        return 0.0;
    return (m_base->GetPos() - m_chassis_body->GetPos()).Length();
}

chrono::ChQuaternion<> LrvArm::GetIkFrameRot() const {
    return m_chassis_body ? m_chassis_body->GetRot() * m_mount_rot_chassis : m_mount_rot_chassis;
}

std::shared_ptr<chrono::ChBodyAuxRef> LrvArm::GetActiveRock() const {
    // Keep the target protected from distance-based collision deactivation until the
    // jaws have opened clear of it.
    if (m_phase == Phase::APPROACH || m_phase == Phase::SCOOPING || m_phase == Phase::LIFTING ||
        m_phase == Phase::PLACING || m_phase == Phase::OPENING || m_phase == Phase::ABORTING) {
        return m_target_rock;
    }
    return nullptr;
}

void LrvArm::ForgetTargetRock() {
    m_target_rock.reset();
}

void LrvArm::SetJointTargets(const std::array<double, 4>& theta) {
    CommandJointAngles(theta);
}

void LrvArm::SetFingerClosure(double close_pos) {
    m_close_pos = std::clamp(close_pos, 0.0, finger_close_pos);
    CommandFingerPosition(m_close_pos);
}

ArmActuatorSnapshot LrvArm::GetActuatorSnapshot() const {
    ArmActuatorSnapshot snapshot;
    snapshot.joint_angles = {
        -m_motor_base_shoulder->GetMotorAngle() - chrono::CH_PI,
        m_motor_shoulder_biceps->GetMotorAngle(),
        -m_motor_biceps_elbow->GetMotorAngle(),
        -m_motor_elbow_effector->GetMotorAngle()};
    snapshot.finger_positions = {
        finger_close_pos * (1.0 - std::abs(m_motor_finger_1->GetMotorAngle()) / jaw_open_angle),
        finger_close_pos * (1.0 - std::abs(m_motor_finger_2->GetMotorAngle()) / jaw_open_angle)};
    snapshot.end_effector_position = m_end_effector->GetPos();
    return snapshot;
}

void LrvArm::SetClawCollisionFamily(int family) {
    for (const auto& body : {m_end_effector, m_finger_1, m_finger_2}) {
        if (body && body->GetCollisionModel())
            body->GetCollisionModel()->SetFamily(family);
    }
}

std::vector<std::shared_ptr<chrono::ChBodyAuxRef>> LrvArm::GetBodies() const {
    return {
        m_end_effector,
        m_biceps,
        m_base,
        m_shoulder,
        m_elbow,
        m_wrist,
        m_finger_2,
        m_finger_1,
    };
}

// Sign/offset convention between the theta[] used everywhere in this file and the
// raw motor angles. GetActuatorSnapshot inverts exactly this.
double LrvArm::MotorAngleForJoint(int joint, double theta) {
    switch (joint) {
        case 0: return -theta - chrono::CH_PI;
        case 1: return theta;
        default: return -theta;
    }
}

double LrvArm::MotorRateForJoint(int joint, double theta_rate) {
    return (joint == 1) ? theta_rate : -theta_rate;
}

// Record the TARGET pose only. Never write the motors here.
//
// These are ChLinkMotorRotationAngle: the function value IS the commanded joint
// position, so swapping in a new constant is a position discontinuity -- the same
// hazard as the rack-pinion steering and the trailer bed, both of which were given
// bounded slew rates for exactly this reason. Here the steps are large: rest or
// stow (-pi) to a grab pose near -1.2 rad is ~1.9 rad demanded in a single 5e-4 s
// step, i.e. a commanded ~3900 rad/s, while ChFunctionConst reports a derivative of
// zero so the velocity-level constraint simultaneously says "hold still". The
// solver absorbs that contradiction as an impulse, it reacts through the base into
// the ChLinkLockLock welding the arm to the chassis, and that is the arm-base
// divergence to NaN. The PLACING phase already documented the visible half of this
// ("the rigid single-shot motors snap fast through the place pose (~1.4 m/s)").
void LrvArm::CommandJointAngles(const std::array<double, 4>& theta) {
    m_cmd_theta = theta;

    // Base yaw takes the SHORT way round.
    //
    // theta[0] arrives from the Python IK, which is exact (fk_err = 0) but returns
    // the angle in (-pi, pi]. Mapped through -theta - pi, a solution of -1.2 rad
    // becomes a motor angle of -1.94 rad while +1.2 rad becomes -4.34 rad -- the
    // same physical pose 2*pi away, but 249 degrees of travel instead of 111, and
    // in the same rotational direction, so the arm sweeps the long way round
    // through its own chassis and trailer instead of straight out to the side.
    //
    // Which one the IK returns depends only on which side of the rover the rock
    // ended up (rock_side_offset_m puts local_target.y at -2 or +2), so a rank
    // approaching from the mirrored side had every grab fail: the arm either
    // diverged en route (err 1.9 m) or arrived late and closed on empty air 0.4 m
    // short. Ranks that happened to approach from the other side worked perfectly
    // with an identical solver, which is what made it look like a per-rank fault.
    //
    // Only joint 0 is wrapped. It is a full revolute, so every 2*pi-equivalent is
    // the same pose; the shoulder/elbow/wrist are not, and wrapping those would
    // silently select a folded-back configuration rather than a shorter path.
    const double delta = m_cmd_theta[0] - m_applied_theta[0];
    m_cmd_theta[0] = m_applied_theta[0] + std::remainder(delta, chrono::CH_2PI);
}

void LrvArm::AdvanceJointCommands(double time) {
    const double dt = (m_last_cmd_time >= 0.0) ? (time - m_last_cmd_time) : 0.0;
    m_last_cmd_time = time;
    if (dt <= 0.0)
        return;

    for (int i = 0; i < 4; ++i) {
        const double diff = m_cmd_theta[i] - m_applied_theta[i];

        // Trapezoidal velocity profile: ramp up at joint_accel_rate, cruise at
        // joint_slew_rate, ramp down so the joint ARRIVES at zero rate rather than
        // stopping dead. sqrt(2*a*|diff|) is the fastest speed from which the joint can
        // still brake to rest within the distance left, so taking the smaller of the two
        // starts the deceleration at exactly the right moment and cannot overshoot.
        // Slow for the last few tenths of a radian onto the rock or into the bed; carry
        // speed while the claw holds the rock; full speed otherwise.
        const bool slow_final_approach = (m_phase == Phase::APPROACH && m_bent_arm) ||
                                         (m_phase == Phase::PLACING && m_carry_stage == CarryStage::LOWER);
        const bool carrying = m_phase == Phase::PLACING && !slow_final_approach;
        const double max_rate =
            slow_final_approach ? scoop_approach_rate : (carrying ? carry_slew_rate : joint_slew_rate);
        const double accel_rate =
            slow_final_approach ? scoop_approach_accel : (carrying ? carry_accel_rate : joint_accel_rate);
        const double brake_limited = std::sqrt(2.0 * accel_rate * std::abs(diff));
        const double rate_target = std::copysign(std::min(max_rate, brake_limited), diff);

        const double max_rate_step = accel_rate * dt;
        const double rate_step = std::clamp(rate_target - m_applied_rate[i], -max_rate_step, max_rate_step);
        m_applied_rate[i] += rate_step;

        double step = m_applied_rate[i] * dt;
        // Discretisation can still leave the last step longer than what remains. Land on
        // the target and stop, rather than crossing it and oscillating about it.
        if (std::abs(step) >= std::abs(diff)) {
            step = diff;
            m_applied_rate[i] = 0.0;
        }
        m_applied_theta[i] += step;

        // Hand the motor a consistent position, velocity AND acceleration. ChFunctionConst
        // always reports zero derivatives, which is what makes even a small position
        // increment inconsistent at the velocity level; leaving the second derivative at
        // zero left it inconsistent at the acceleration level for the same reason.
        m_joint_fn[i]->SetSetpointAndDerivatives(MotorAngleForJoint(i, m_applied_theta[i]),
                                                 MotorRateForJoint(i, m_applied_rate[i]),
                                                 MotorRateForJoint(i, rate_step / dt));
    }

    const double finger_diff = m_cmd_close_pos - m_applied_close_pos;
    const double finger_step = std::clamp(finger_diff, -finger_slew_rate * dt, finger_slew_rate * dt);
    m_applied_close_pos += finger_step;
    const double finger_rate = finger_step / dt;
    const double closure_fraction = std::clamp(m_applied_close_pos / finger_close_pos, 0.0, 1.0);
    const double hinge_angle = jaw_closed_travel * closure_fraction;
    const double hinge_rate = jaw_closed_travel * finger_rate / finger_close_pos;
    m_finger_fn[0]->SetSetpointAndDerivatives(-hinge_angle, -hinge_rate, 0.0);
    m_finger_fn[1]->SetSetpointAndDerivatives(hinge_angle, hinge_rate, 0.0);
}

// Target only; the slew in AdvanceJointCommands writes the motors.
void LrvArm::CommandFingerPosition(double close_pos) {
    m_cmd_close_pos = close_pos;
}

void LrvArm::OpenGripper() {
    m_close_pos = 0.0;
    CommandFingerPosition(0.0);
}

void LrvArm::Regrasp(double time, const char* reason) {
    if (m_grasp_retries >= max_grasp_retries) {
        std::cout << "[LrvArm " + m_log_tag + "] grip lost t=" << time << " (" << reason << ") after "
                  << m_grasp_retries << " regrasp(s) -> failing\n";
        Abort(time, 7);
        return;
    }
    ++m_grasp_retries;
    std::cout << "[LrvArm " + m_log_tag + "] grip lost t=" << time << " (" << reason << "); regrasp "
              << m_grasp_retries << " of " << max_grasp_retries << "\n";
    // Back to the (possibly contact-adjusted) grab pose with the jaws opening; the
    // APPROACH settle and accept checks run again before the next closure.
    OpenGripper();
    CommandJointAngles(m_grab_theta);
    m_phase = Phase::APPROACH;
    m_approach_stage = ApproachStage::LOWER;
    m_bent_arm = true;
    m_phase_time = time;
    m_contact_since = -1.0;
    m_hold_backoff_total = 0.0;
}

bool LrvArm::RockRisingWithClaw(double tool_rise) const {
    if (!m_target_rock)
        return false;
    // Too little lift to compare heights; fall back to whether anything still holds it.
    if (tool_rise < grip_check_rise) {
        const auto contact = GetBucketContactState(
            m_system, m_end_effector.get(), m_finger_1.get(), m_finger_2.get(), m_target_rock.get());
        return contact.AnyJaw() || contact.bucket;
    }
    const double rock_rise = m_target_rock->GetPos().z() - m_lift_rock_z;
    return rock_rise >= grip_follow_ratio * tool_rise;
}

chrono::ChVector3d LrvArm::GripperCenter() const {
    return 0.5 * (m_finger_1->GetPos() + m_finger_2->GetPos());
}

double LrvArm::ToolSpeed() const {
    if (!m_end_effector)
        return 0.0;
    return m_end_effector->GetPosDt().Length() + 0.5 * m_end_effector->GetAngVelLocal().Length();
}

void LrvArm::FinishDone() {
    if (m_target_rock) {
        const auto rp = m_target_rock->GetPos();
        std::cout << "[LrvArm " + m_log_tag + "] DONE rock_final=(" << rp.x() << "," << rp.y() << "," << rp.z() << ")"
                  << " place_target=(" << m_place_target_world.x() << "," << m_place_target_world.y() << ","
                  << m_place_target_world.z() << ")"
                  << " |rock-place|=" << (rp - m_place_target_world).Length() << "\n";
    }
    m_phase = Phase::DONE;
    m_status.state = 2;
    m_status.success = true;
    m_status.error_code = 0;
}

void LrvArm::ClawForceGuard(double time) {
    // See squeeze_force_limit. Runs every physics step, so it acts within 0.5 ms of a
    // squeeze instead of at the next 0.1 s control tick.
    const bool closing = m_phase == Phase::SCOOPING;
    const bool holding = m_phase == Phase::LIFTING || m_phase == Phase::PLACING;
    if ((!closing && !holding) || !m_target_rock || m_applied_close_pos <= 0.0)
        return;
    auto report = chrono_types::make_shared<ClawContactReport>(m_finger_1.get(), m_finger_2.get(),
                                                                m_end_effector.get(), m_target_rock.get());
    m_system->GetContactContainer()->ReportAllContacts(report);
    const double force = std::max({report->jaw_jaw.max_force, report->jaw_roof.max_force,
                                   report->rock_jaw_1.max_force, report->rock_jaw_2.max_force});
    if (closing) {
        // See other_squeeze_force_limit.
        auto others = chrono_types::make_shared<ClawOtherContactReport>(m_finger_1.get(), m_finger_2.get(),
                                                                         m_end_effector.get(), m_target_rock.get());
        m_system->GetContactContainer()->ReportAllContacts(others);
        std::string worst;
        double worst_force = 0.0;
        for (const auto& [name, p] : others->partners) {
            if (p.max_force > worst_force) {
                worst_force = p.max_force;
                worst = name;
            }
        }
        if (worst_force > other_squeeze_force_limit) {
            std::ostringstream reason;
            reason << "claw squeezing " << worst << " at " << worst_force << " N > " << other_squeeze_force_limit
                   << " N";
            Regrasp(time, reason.str().c_str());
            return;
        }
    }
    if (closing && force > squeeze_force_limit) {
        // Hold this step; the SCOOPING tick resumes closing, and this check stops it again
        // within one step if the force is still too high.
        m_close_pos = m_applied_close_pos;
        CommandFingerPosition(m_close_pos);
        if (time >= m_next_guard_log) {
            m_next_guard_log = time + 0.5;
            std::cout << "[LrvArm " + m_log_tag + "] jaw force guard t=" << time << ": " << force << " N > "
                      << squeeze_force_limit << " N while closing (jaw_closure=" << m_applied_close_pos
                      << ") -> holding\n";
        }
    } else if (holding && force > hold_force_limit && time >= m_next_backoff &&
               m_hold_backoff_total < hold_backoff_max) {
        const double step = std::min(hold_backoff_closure, hold_backoff_max - m_hold_backoff_total);
        m_close_pos = std::max(0.0, m_applied_close_pos - step);
        CommandFingerPosition(m_close_pos);
        m_hold_backoff_total += step;
        m_next_backoff = time + hold_backoff_interval;
        std::cout << "[LrvArm " + m_log_tag + "] jaw force guard t=" << time << ": " << force << " N > "
                  << hold_force_limit << " N while holding (" << GetPhaseName() << ") -> eased jaws to "
                  << m_close_pos << "\n";
    }
}

void LrvArm::LogClawContacts(double time) {
    // Diagnostic only. While the jaws are past claw_log_min_closure, print one line per
    // claw_log_period of every contact among the jaws, roof and target rock, so a run's
    // log shows whether the jaws are driven into each other and what pushes on the rock.
    if (!log_claw_contacts || m_applied_close_pos < claw_log_min_closure * finger_close_pos ||
        time < m_next_contact_log)
        return;
    m_next_contact_log = time + claw_log_period;
    auto report = chrono_types::make_shared<ClawContactReport>(m_finger_1.get(), m_finger_2.get(),
                                                                m_end_effector.get(), m_target_rock.get());
    m_system->GetContactContainer()->ReportAllContacts(report);
    const auto pair = [](const char* name, const ClawContactReport::Pair& p) {
        std::ostringstream s;
        s << name << "=";
        if (p.count == 0)
            s << "-";
        else
            s << p.count << "x " << std::setprecision(3) << p.max_force << "N pen=" << p.max_penetration * 1000.0
              << "mm";
        return s.str();
    };
    const double hinge_1 = m_motor_finger_1 ? m_motor_finger_1->GetMotorAngle() : 0.0;
    const double hinge_2 = m_motor_finger_2 ? m_motor_finger_2->GetMotorAngle() : 0.0;
    std::cout << "[LrvArm " + m_log_tag + "] claw contacts t=" << time << " phase=" << GetPhaseName()
              << " closure=" << std::setprecision(3) << m_applied_close_pos / finger_close_pos
              << " hinge=(" << hinge_1 << "," << hinge_2 << ")"

              << " | " << pair("jaw-jaw", report->jaw_jaw) << " " << pair("jaw-roof", report->jaw_roof)
              << " | rock: " << pair("jaw1", report->rock_jaw_1) << " " << pair("jaw2", report->rock_jaw_2) << " "
              << pair("roof", report->rock_roof) << " " << pair("other", report->rock_other)
              << (report->rock_other.count ? " [" + report->rock_other_top + "]" : "");
    if (m_target_rock)
        std::cout << " rock_v=" << m_target_rock->GetPosDt().Length()
                  << " rock_w=" << m_target_rock->GetAngVelParent().Length();
    std::cout << std::setprecision(6) << "\n";
}

void LrvArm::LogClawOtherContacts(double time) {
    if (!log_claw_other_contacts || !m_system || !m_end_effector || !m_finger_1 || !m_finger_2 ||
        m_other_contact_lines >= other_contact_log_budget)
        return;
    auto report = chrono_types::make_shared<ClawOtherContactReport>(m_finger_1.get(), m_finger_2.get(),
                                                                     m_end_effector.get(), m_target_rock.get());
    m_system->GetContactContainer()->ReportAllContacts(report);

    std::set<std::string> now;
    bool onset = false;
    double max_force = 0.0;
    for (const auto& [name, p] : report->partners) {
        now.insert(name);
        onset = onset || !m_other_contact_partners.count(name);
        max_force = std::max(max_force, p.max_force);
    }
    // A partner appearing or dropping away; `onset` is the appearing half of it.
    const bool changed = now != m_other_contact_partners;
    m_other_contact_partners = now;
    const bool alarm = max_force > other_contact_alarm_force;
    const bool periodic = !now.empty() && time >= m_next_other_contact_log;
    if (!changed && !alarm && !periodic)
        return;
    m_next_other_contact_log = time + other_contact_log_period;
    ++m_other_contact_lines;

    std::cout << "[LrvArm " + m_log_tag + "] claw-other contacts" << (alarm ? " !!" : "") << " t=" << time
              << " phase=" << GetPhaseName() << (onset ? " (new)" : (changed ? " (changed)" : "")) << " |";
    if (now.empty())
        std::cout << " none";
    for (const auto& [name, p] : report->partners) {
        std::cout << " " << name << "=" << p.count << "x " << std::setprecision(4) << p.max_force
                  << "N pen=" << p.max_penetration * 1000.0 << "mm [";
        const char* separator = "";
        for (const auto& part : p.claw_parts) {
            std::cout << separator << part;
            separator = ",";
        }
        std::cout << "]";
    }
    if (m_chassis_body)
        std::cout << " chassis_v=" << m_chassis_body->GetPosDt().Length()
                  << " chassis_w=" << m_chassis_body->GetAngVelParent().Length();
    if (m_other_contact_lines == other_contact_log_budget)
        std::cout << " (log budget spent; no more claw-other lines from this arm)";
    std::cout << std::setprecision(6) << "\n";
}

std::array<double, 4> LrvArm::StopPose() const {
    // Where each joint comes to rest if it brakes from its current rate at
    // joint_accel_rate (the rate ABORTING runs at), so the arm decelerates instead of
    // being stepped to zero velocity.
    std::array<double, 4> pose = m_applied_theta;
    for (size_t i = 0; i < pose.size(); ++i)
        pose[i] += m_applied_rate[i] * std::abs(m_applied_rate[i]) / (2.0 * joint_accel_rate);
    return pose;
}

double LrvArm::JointCommandError() const {
    double error = 0.0;
    for (size_t i = 0; i < m_cmd_theta.size(); ++i)
        error = std::max(error, std::abs(m_cmd_theta[i] - m_applied_theta[i]));
    return error;
}

std::array<double, 4> LrvArm::RaisedPose() const {
    // The LIFTING move: shoulder up to lift_theta2, wrist counter-rotated by the same
    // amount so the claw keeps its attitude, elbow untouched. It takes the claw straight
    // up off whatever it is sitting on instead of sweeping it out sideways.
    const double shoulder = std::max(m_applied_theta[1], lift_theta2);
    return {m_applied_theta[0], shoulder, m_applied_theta[2], m_applied_theta[3] - (shoulder - m_applied_theta[1])};
}

void LrvArm::Abort(double time, int error_code) {
    // Only a claw that may be holding the rock needs to let go first. Earlier phases
    // leave the rock on the ground with the jaws open.
    const bool may_hold = m_phase == Phase::SCOOPING || m_phase == Phase::LIFTING || m_phase == Phase::PLACING ||
                          m_phase == Phase::OPENING;
    if (!m_target_rock || !may_hold) {
        FailAfterStow(time, error_code);
        return;
    }
    // While the claw is carrying (LIFTING / PLACING) the arm is moving with the rock in
    // it, and opening the jaws there throws the rock: run_20261022_224944 let go at
    // 5.8 m/s mid-swing and the rock skidded across the ground. Brake to a stop first
    // (StopPose), open once stopped. In the other phases the claw is already still.
    const bool carrying = m_phase == Phase::LIFTING || m_phase == Phase::PLACING;
    std::cout << "[LrvArm " + m_log_tag + "] aborting with error_code=" << error_code << " t=" << time
              << (carrying ? "; stopping the arm, then opening the claw" : "; opening the claw")
              << " before reporting failure\n";
    m_abort_wait_stop = carrying;
    if (carrying)
        CommandJointAngles(StopPose());
    else
        OpenGripper();
    m_abort_error = error_code;
    m_phase = Phase::ABORTING;
    m_phase_time = time;
    m_contact_since = time;
    m_abort_folding = false;
}

// A pick that fails after the arm has moved must not leave it there. FinishFailed only
// opens the jaws, and the motors then hold whatever pose the arm was in: rank 5 of
// run_20261026_055749 failed at t=250 with the claw down beside its own rear-left tyre,
// and the rover drove the remaining 950 s with it hanging between wheel and trailer while
// the trailer jackknifed to 83 deg. So: raise straight up off whatever the claw is on
// (RaisedPose -- folding the elbow from a grab pose sweeps the claw outward, see the
// APPROACH stages), then the normal fold-then-swing stow, and only then report the
// failure. Status stays busy until it does, so nothing drives off with the arm out.
void LrvArm::FailAfterStow(double time, int error_code) {
    std::cout << "[LrvArm " + m_log_tag + "] pick failed with error_code=" << error_code << " t=" << time
              << "; raising and stowing the arm before reporting it\n";
    OpenGripper();
    m_fail_after_stow = true;
    m_fail_raising = true;
    m_fail_error = error_code;
    CommandJointAngles(RaisedPose());
    m_phase = Phase::RETRACTING;
    m_phase_time = time;
}

void LrvArm::FinishFailed(int error_code) {
    OpenGripper();
    m_phase = Phase::FAILED;
    m_status.state = 3;
    m_status.success = false;
    m_status.error_code = error_code;
}

}  // namespace amd_uw
