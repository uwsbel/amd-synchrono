#pragma once

#include <array>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "chrono/core/ChQuaternion.h"
#include "chrono/core/ChVector3.h"
#include "chrono/functions/ChFunctionSetpoint.h"
#include "chrono/utils/ChConstants.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChBodyAuxRef.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkMotorRotationAngle.h"
#include "chrono/physics/ChSystem.h"

namespace amd_uw {

struct ArmStatusSnapshot {
    double command_seq = 0.0;
    int state = 0;
    int target_index = -1;
    bool success = false;
    int error_code = 0;
};

struct ArmActuatorSnapshot {
    std::array<double, 4> joint_angles = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 2> finger_positions = {0.0, 0.0};
    chrono::ChVector3d end_effector_position;
};

class LrvArm {
  public:
    LrvArm(chrono::ChSystem* system,
           std::shared_ptr<chrono::ChBody> chassis_body,
           const std::string& amd_uw_data_path,
           const chrono::ChVector3d& mount_pos,
           const chrono::ChQuaternion<>& mount_rot,
           bool import_solidworks = true,
           const std::string& name_prefix = "",
           const std::string& arm_model_relative_path = "lrv_robotarm/lrv_arm.py",
           const std::string& shapes_relative_path = "lrv_robotarm/lrv_arm_shapes/",
           bool parked_rigid = false,
           double geometry_scale = 1.0);

    bool StartPickPlace(double command_seq,
                        int target_index,
                        std::shared_ptr<chrono::ChBodyAuxRef> rock,
                        const chrono::ChVector3d& grab_target_world,
                        const chrono::ChVector3d& place_target_world,
                        double time,
                        const std::array<double, 4>* grab_theta_override = nullptr,
                        const std::array<double, 4>* place_theta_override = nullptr);
    void Update(double time);
    bool IsBusy() const;
    ArmStatusSnapshot GetStatus() const;
    chrono::ChVector3d GetIkFramePos() const;
    chrono::ChQuaternion<> GetIkFrameRot() const;

    // Distance from the arm base body to the chassis it is mounted on. The mount is
    // rigid, so this is a constant; a change means the base body has drifted, and
    // the base body IS the IK frame origin published to the Python solver, so any
    // drift silently moves every IK target by the same amount.
    double BaseOffsetFromChassis() const;

    // Read-only state for the divergence tripwire. The commanded pose is what the
    // constraint motors are being asked to reach; the applied pose is where the
    // slew has got to. A large gap between them at the moment a rank blows up says
    // the arm was mid-swing; cmd_theta far outside the working range says the
    // command itself was bad.
    const char* GetPhaseName() const;
    std::array<double, 4> GetCommandedTheta() const { return m_cmd_theta; }
    std::array<double, 4> GetAppliedTheta() const { return m_applied_theta; }

    // Direct actuator interface used by the builder arm bridge and its
    // deterministic actuation test. Angles follow the same theta convention as
    // the Python IK output consumed by StartPickPlace.
    void SetJointTargets(const std::array<double, 4>& theta);
    void SetFingerClosure(double close_pos);
    ArmActuatorSnapshot GetActuatorSnapshot() const;
    std::vector<std::shared_ptr<chrono::ChBodyAuxRef>> GetBodies() const;
    // Put the claw's collision bodies (end effector roof, both jaws) in their own collision
    // family, so the owner can mask that family out of its own bodies. The rest of the arm
    // has no collision shapes.
    void SetClawCollisionFamily(int family);

    // Privileged target currently being approached or carried by bucket contact.
    // It remains dynamic and collidable throughout the pick-and-place operation.
    std::shared_ptr<chrono::ChBodyAuxRef> GetActiveRock() const;

    // Clear the target reference after the caller has placed or otherwise handled it.
    void ForgetTargetRock();

  private:
    // RETRACTING sits between RELEASING and STOWING: it lifts the gripper straight out of
    // the bed before the arm is allowed to swing away. See the note on the two-stage stow
    // in LrvArm.cpp. Phase is internal only -- the state reported over ROS is the separate
    // coarse m_status.state (0 idle / 1 busy / 2 done / 3 failed) -- so adding a value here
    // cannot shift anything a controller compares against.
    // ABORTING is last so the APPROACH..PLACING range checks in Update() exclude it.
    enum class Phase {
        IDLE, APPROACH, SCOOPING, LIFTING, PLACING, OPENING, RELEASING, RETRACTING, STOWING, DONE, FAILED, ABORTING
    };

    // APPROACH runs these in order, each once the previous one has arrived: raise the arm
    // in place, turn the base to face the rock, move to a hover pose above it, then lower
    // onto it (the only slow stage; m_bent_arm is set for it).
    enum class ApproachStage { RAISE, YAW, HOVER, LOWER };
    // Current pose with the shoulder raised to lift_theta2 and the wrist compensated.
    std::array<double, 4> RaisedPose() const;
    // PLACING runs these in order, each once the previous one has arrived: swing the base
    // round at lift height, tuck elbow and wrist in over the bed with the shoulder still
    // up, lower the shoulder to a hover pose above the drop point, then lower slowly onto
    // it. Release timing (place_min_settle / place_timeout) starts at LOWER.
    enum class CarryStage { SWING, TUCK, HOVER, LOWER };
    // Largest |commanded - slewed| joint angle; below ~0.01 rad a staged move has arrived.
    double JointCommandError() const;
    // The pose the arm reaches braking from its current joint rates; see Abort.
    std::array<double, 4> StopPose() const;
    // Diagnostic: log the contacts among the jaws, roof and target rock; see
    // log_claw_contacts in LrvArm.cpp.
    void LogClawContacts(double time);
    // Diagnostic: log the claw touching anything but its own target rock, in every phase;
    // see log_claw_other_contacts in LrvArm.cpp.
    void LogClawOtherContacts(double time);
    // Freezes or eases the jaws when they press too hard; see squeeze_force_limit.
    void ClawForceGuard(double time);

    void CommandJointAngles(const std::array<double, 4>& theta);
    void CommandFingerPosition(double close_pos);
    // Step m_applied_theta toward m_cmd_theta at a bounded rate and push the
    // result (with its velocity) into the motors. Must run every physics step,
    // in every phase, including IDLE/DONE.
    void AdvanceJointCommands(double time);
    static double MotorAngleForJoint(int joint, double theta);
    static double MotorRateForJoint(int joint, double theta_rate);
    void OpenGripper();
    // Re-open the jaws and go back to the grab pose for another closure, or fail with
    // error_code 7 once max_grasp_retries is spent.
    void Regrasp(double time, const char* reason);
    // True while the rock is still coming up with the claw during LIFTING.
    bool RockRisingWithClaw(double tool_rise) const;
    chrono::ChVector3d GripperCenter() const;
    double ToolSpeed() const;
    void FinishDone();
    // Fail, but if the claw may be holding the rock, open it and wait for the rock to
    // fall clear (Phase::ABORTING) before reporting -- see abort_clear_time.
    void Abort(double time, int error_code);
    void FinishFailed(int error_code);
    // Raise, fold and stow the arm, THEN FinishFailed; see the definition.
    void FailAfterStow(double time, int error_code);

    chrono::ChSystem* m_system;
    std::shared_ptr<chrono::ChBody> m_chassis_body;
    chrono::ChQuaternion<> m_mount_rot_chassis = chrono::QUNIT;
    double m_geometry_scale = 1.0;
    // Identifies which machine's arm a log line came from; see the constructor.
    std::string m_log_tag;
    std::shared_ptr<chrono::ChBodyAuxRef> m_base;
    std::shared_ptr<chrono::ChBodyAuxRef> m_shoulder;
    std::shared_ptr<chrono::ChBodyAuxRef> m_biceps;
    std::shared_ptr<chrono::ChBodyAuxRef> m_elbow;
    std::shared_ptr<chrono::ChBodyAuxRef> m_wrist;
    std::shared_ptr<chrono::ChBodyAuxRef> m_end_effector;
    std::shared_ptr<chrono::ChBodyAuxRef> m_finger_1;
    std::shared_ptr<chrono::ChBodyAuxRef> m_finger_2;

    std::shared_ptr<chrono::ChLinkLockLock> m_chassis_lock;
    std::shared_ptr<chrono::ChLinkLockLock> m_wrist_lock;
    std::shared_ptr<chrono::ChLinkMotorRotationAngle> m_motor_base_shoulder;
    std::shared_ptr<chrono::ChLinkMotorRotationAngle> m_motor_shoulder_biceps;
    std::shared_ptr<chrono::ChLinkMotorRotationAngle> m_motor_biceps_elbow;
    std::shared_ptr<chrono::ChLinkMotorRotationAngle> m_motor_elbow_effector;
    std::shared_ptr<chrono::ChLinkMotorRotationAngle> m_motor_finger_1;
    std::shared_ptr<chrono::ChLinkMotorRotationAngle> m_motor_finger_2;

    // Joint commands are SLEWED, never stepped -- see AdvanceJointCommands.
    // Index order matches the theta[] convention used throughout: base, shoulder,
    // elbow, wrist.
    std::array<std::shared_ptr<chrono::ChFunctionSetpoint>, 4> m_joint_fn;
    std::array<double, 4> m_cmd_theta = {-chrono::CH_PI, 0.0, 0.0, 0.0};
    std::array<double, 4> m_applied_theta = {-chrono::CH_PI, 0.0, 0.0, 0.0};
    // Current commanded joint RATE, carried across steps so it can be ramped rather than
    // stepped. See joint_accel_rate in LrvArm.cpp.
    std::array<double, 4> m_applied_rate = {0.0, 0.0, 0.0, 0.0};
    double m_last_cmd_time = -1.0;

    // The public closure command remains 0=open .. 0.145=closed. Internally it is
    // converted to opposing hinge angles for the two bucket jaws.
    std::array<std::shared_ptr<chrono::ChFunctionSetpoint>, 2> m_finger_fn;
    double m_grip_close_pos = 0.0;
    double m_cmd_close_pos = 0.0;
    double m_applied_close_pos = 0.0;

    Phase m_phase = Phase::IDLE;
    ArmStatusSnapshot m_status;
    std::shared_ptr<chrono::ChBodyAuxRef> m_target_rock;
    chrono::ChVector3d m_grab_target_world;
    chrono::ChVector3d m_place_target_world;
    std::array<double, 4> m_grab_theta = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> m_place_theta = {0.0, 0.0, 0.0, 0.0};
    double m_start_time = 0.0;
    double m_phase_time = 0.0;
    double m_next_tick = 0.0;
    double m_close_pos = 0.0;
    double m_lift_angle = 0.0;
    double m_contact_since = -1.0;
    // Rock and end-effector heights when LIFTING began, for the grip check.
    double m_lift_rock_z = 0.0;
    double m_lift_tool_z = 0.0;
    bool m_grip_checked = false;
    int m_grasp_retries = 0;
    int m_abort_error = 0;
    bool m_abort_folding = false;
    bool m_abort_wait_stop = false;
    double m_next_contact_log = 0.0;
    // LogClawOtherContacts state: partners touching on the previous step, when a
    // persisting contact may next be logged, and lines spent of the budget.
    std::set<std::string> m_other_contact_partners;
    double m_next_other_contact_log = 0.0;
    int m_other_contact_lines = 0;
    // Force guard state: how far the jaws have been eased open while holding, when they may
    // next be eased, and when the closing guard may next log.
    double m_hold_backoff_total = 0.0;
    double m_next_backoff = 0.0;
    double m_next_guard_log = 0.0;
    // FailAfterStow state: a failure is pending until the stow completes, the arm is still
    // in its straight-up raise, and the error code to report.
    bool m_fail_after_stow = false;
    bool m_fail_raising = false;
    int m_fail_error = 0;
    ApproachStage m_approach_stage = ApproachStage::RAISE;
    CarryStage m_carry_stage = CarryStage::SWING;
    bool m_bent_arm = false;
};

}  // namespace amd_uw
