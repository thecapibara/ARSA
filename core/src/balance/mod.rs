//! Active balance, state machine, and capture-point stepping controller.

mod recovery;

use glam::{Quat, Vec3};

use crate::body::RigidBody;
use crate::joint::Joint;
use crate::reflex::{StatusEffect, WoundRegion};
use crate::skeleton::{BoneId, JointId, RagdollInstance};

/// Behavioral balance state of an active ragdoll.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BehaviorState {
    Balanced = 0,
    Stumbling = 1,
    Falling = 2,
    Downed = 3,
    Passive = 4,
    Unconscious = 5,
    Recovering = 6,
}

/// Strategy selected for procedural get-up recovery based on posture, build, surface, and injuries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RecoveryStrategy {
    #[default]
    SupineAthletic,
    PronePushUp,
    HeavyQuadruped,
    OneArmSideRoll {
        healthy_left: bool,
    },
}

/// Milestone-driven stage within [`BehaviorState::Recovering`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RecoveryStage {
    /// Roll to healthy side / prone / sit-up tuck (zero vertical pelvis levitation).
    #[default]
    RollOrPrep,
    /// Hands-and-knees or deep side-prop tripod base (used by `HeavyQuadruped` & `OneArmSideRoll`).
    QuadrupedBase,
    /// Asymmetric lunge with healthy lead leg forward + forward crouch torso lean.
    HalfKneel,
    /// Extend legs & un-lean torso into upright stance.
    StandUp,
}

/// Per-ragdoll balance telemetry and capture-point stepping state.
#[derive(Debug, Clone)]
pub struct BalanceState {
    pub state: BehaviorState,
    pub com_pos: Vec3,
    pub com_vel: Vec3,
    pub capture_point: Vec3,
    pub left_foot_grounded: bool,
    pub right_foot_grounded: bool,
    pub airborne_time: f32,
    pub fallen_time: f32,
    pub downed_still_time: f32,
    pub recovery_phase: f32,
    pub recovery_prone: bool,
    pub recovery_strategy: RecoveryStrategy,
    pub recovery_stage: RecoveryStage,
    pub recovery_stage_time: f32,
    pub recovery_lead_left: bool,
    pub recovery_start_poses: [Quat; 16],
    pub recovery_foot_l: Vec3,
    pub recovery_foot_r: Vec3,
    pub recovery_foot_captured: bool,
    pub step_active: bool,
    pub swing_left: bool,
    pub step_phase: f32,
    pub step_target_xz: Vec3,
    pub step_target_ground_y: f32,
    pub idle_time: f32,
    pub teetering: bool,
    pub teeter_escape_dir: Vec3,
    pub intoxication: f32,
    pub concussion_timer: f32,
    pub desired_velocity: Vec3,
    pub gait_phase: f32,
}

impl Default for BalanceState {
    fn default() -> Self {
        Self {
            state: BehaviorState::Balanced,
            com_pos: Vec3::ZERO,
            com_vel: Vec3::ZERO,
            capture_point: Vec3::ZERO,
            left_foot_grounded: false,
            right_foot_grounded: false,
            airborne_time: 0.0,
            fallen_time: 0.0,
            downed_still_time: 0.0,
            recovery_phase: 0.0,
            recovery_prone: false,
            recovery_strategy: RecoveryStrategy::default(),
            recovery_stage: RecoveryStage::default(),
            recovery_stage_time: 0.0,
            recovery_lead_left: true,
            recovery_start_poses: [Quat::IDENTITY; 16],
            recovery_foot_l: Vec3::ZERO,
            recovery_foot_r: Vec3::ZERO,
            recovery_foot_captured: false,
            step_active: false,
            swing_left: false,
            step_phase: 0.0,
            step_target_xz: Vec3::ZERO,
            step_target_ground_y: 0.0,
            idle_time: 0.0,
            teetering: false,
            teeter_escape_dir: Vec3::ZERO,
            intoxication: 0.0,
            concussion_timer: 0.0,
            desired_velocity: Vec3::ZERO,
            gait_phase: 0.0,
        }
    }
}

/// Updates active balance state, muscle gains/targets, capture-point stepping, and
/// torque-limited virtual upright & CoM support for a humanoid ragdoll.
#[allow(clippy::too_many_arguments)]
pub fn update_ragdoll_balance(
    ragdoll: &mut RagdollInstance,
    bodies: &mut [RigidBody],
    joints: &mut [Joint],
    foot_contacts: (bool, bool),
    step_target_ground_y: f32,
    gravity_mag: f32,
    quake_mag: f32,
    floor_friction: f32,
    water_level: Option<f32>,
    dt: f32,
) {
    if dt <= 0.0 {
        return;
    }

    ragdoll.balance.intoxication = if ragdoll.balance.intoxication.is_finite() {
        ragdoll.balance.intoxication.clamp(0.0, 1.0)
    } else {
        0.0
    };
    ragdoll.balance.concussion_timer = if ragdoll.balance.concussion_timer.is_finite() {
        (ragdoll.balance.concussion_timer - 0.12 * dt).max(0.0)
    } else {
        0.0
    };
    let panic_stagger = if ragdoll.reflex.status_effect == StatusEffect::OnFire
        && ragdoll.reflex.status_intensity > 0.1
    {
        0.75 * ragdoll.reflex.status_intensity
    } else {
        0.0
    };
    let taser_lock = ragdoll.reflex.status_effect == StatusEffect::Electrocuted
        && ragdoll.reflex.status_intensity > 0.2;
    let is_electrocuted = taser_lock;
    let raw_desired = {
        let v = Vec3::new(
            ragdoll.balance.desired_velocity.x,
            0.0,
            ragdoll.balance.desired_velocity.z,
        );
        if v.is_finite() {
            let len = v.length();
            if len > 3.5 {
                v * (3.5 / len)
            } else {
                v
            }
        } else {
            Vec3::ZERO
        }
    };
    let drunk = ragdoll
        .balance
        .intoxication
        .max((ragdoll.balance.concussion_timer / 4.0).clamp(0.0, 1.0))
        .max(panic_stagger);

    // 1. Exact mass-weighted Center of Mass position & velocity across all 17 bones
    let mut total_mass = 0.0_f32;
    let mut com_pos = Vec3::ZERO;
    let mut com_vel = Vec3::ZERO;
    for &idx in &ragdoll.body_indices {
        let b = &bodies[idx];
        total_mass += b.mass;
        com_pos += b.position * b.mass;
        com_vel += b.linear_velocity * b.mass;
    }
    let ragdoll_bone_mass = total_mass;
    let max_held_mass = 0.5 * ragdoll_bone_mass;
    let mut held_body_indices = [None; 2];
    if let Some(held) = ragdoll.reflex.left_held {
        if held.body_idx < bodies.len() && bodies[held.body_idx].inv_mass > 0.0 {
            held_body_indices[0] = Some(held.body_idx);
        }
    }
    if let Some(held) = ragdoll.reflex.right_held {
        if held.body_idx < bodies.len()
            && bodies[held.body_idx].inv_mass > 0.0
            && held_body_indices[0] != Some(held.body_idx)
        {
            held_body_indices[1] = Some(held.body_idx);
        }
    }
    for b_idx in held_body_indices.into_iter().flatten() {
        let b = &bodies[b_idx];
        let eff_mass = b.mass.min(max_held_mass);
        total_mass += eff_mass;
        com_pos += b.position * eff_mass;
        com_vel += b.linear_velocity * eff_mass;
    }
    if total_mass > 1e-6 {
        com_pos /= total_mass;
        com_vel /= total_mass;
    }
    ragdoll.balance.com_pos = com_pos;
    ragdoll.balance.com_vel = com_vel;

    // 2. Foot contacts & local ground plane height
    ragdoll.balance.left_foot_grounded = foot_contacts.0;
    ragdoll.balance.right_foot_grounded = foot_contacts.1;
    let grounded_count = (foot_contacts.0 as u8) + (foot_contacts.1 as u8);

    let s_h = ragdoll.profile.height_m / 1.78;
    let s_r = ((ragdoll.profile.mass_kg / 75.0) / s_h)
        .sqrt()
        .clamp(0.72, 1.55);
    let s_w = 0.45 * s_h + 0.55 * s_r;
    let foot_half_y = 0.035 * s_h;

    let lf_pos = bodies[ragdoll.body_indices[BoneId::LeftFoot as usize]].position;
    let rf_pos = bodies[ragdoll.body_indices[BoneId::RightFoot as usize]].position;
    let foot_ground_y = match foot_contacts {
        (true, true) => 0.5 * (lf_pos.y + rf_pos.y) - foot_half_y,
        (true, false) => lf_pos.y - foot_half_y,
        (false, true) => rf_pos.y - foot_half_y,
        (false, false) => step_target_ground_y.max(0.0),
    };

    // 3. Linear Inverted Pendulum Capture Point
    let pelvis_idx = ragdoll.body_indices[BoneId::Pelvis as usize];
    let chest_idx = ragdoll.body_indices[BoneId::Chest as usize];
    let pelvis_pos = bodies[pelvis_idx].position;
    let pelvis_h = (pelvis_pos.y - foot_ground_y).max(0.25);
    let t_pend = (pelvis_h / gravity_mag.max(1.0)).sqrt();
    let cp_xz = Vec3::new(
        com_pos.x + com_vel.x * t_pend,
        foot_ground_y,
        com_pos.z + com_vel.z * t_pend,
    );
    ragdoll.balance.capture_point = cp_xz;
    ragdoll.balance.step_target_ground_y = step_target_ground_y;

    // 4. Passive or unconscious early out
    if !ragdoll.active_enabled || ragdoll.reflex.unconscious {
        ragdoll.balance.state = if !ragdoll.active_enabled {
            BehaviorState::Passive
        } else {
            BehaviorState::Unconscious
        };
        ragdoll.balance.step_active = false;
        ragdoll.balance.downed_still_time = 0.0;
        ragdoll.balance.recovery_phase = 0.0;
        ragdoll.balance.recovery_stage = RecoveryStage::RollOrPrep;
        ragdoll.balance.recovery_stage_time = 0.0;
        ragdoll.reflex.clear_status();
        for &j_idx in &ragdoll.joint_indices {
            joints[j_idx].motor_stiffness = 0.0;
            joints[j_idx].motor_damping = 0.0;
            joints[j_idx].max_torque = 0.0;
        }
        return;
    }

    // 5. Auto-scale muscle gains from anthropometric profile
    let m_ratio = ragdoll.profile.mass_kg / 75.0;
    let h_ratio = s_h;
    let mu = ragdoll.profile.muscle_ratio;
    let grav_scale = m_ratio * h_ratio * mu;
    let damp_scale = (m_ratio * h_ratio * h_ratio * mu).sqrt();

    assign_nominal_gains(ragdoll, joints, grav_scale, damp_scale);

    // 6. State transitions
    if grounded_count == 0 {
        ragdoll.balance.airborne_time += dt;
    } else {
        ragdoll.balance.airborne_time = 0.0;
    }
    ragdoll.balance.idle_time += dt;

    let up_dot = (bodies[pelvis_idx].orientation * Vec3::Y).y;
    let chest_up_dot = (bodies[chest_idx].orientation * Vec3::Y).y;
    let pelvis_rel_y = pelvis_pos.y - foot_ground_y;

    let mid_feet_xz = Vec3::new(
        0.5 * (lf_pos.x + rf_pos.x),
        foot_ground_y,
        0.5 * (lf_pos.z + rf_pos.z),
    );
    let com_vel_xz = Vec3::new(com_vel.x, 0.0, com_vel.z);
    let com_speed_xz = com_vel_xz.length();
    let cp_offset = Vec3::new(cp_xz.x - mid_feet_xz.x, 0.0, cp_xz.z - mid_feet_xz.z).length();
    let com_support_dist = support_polygon_dist_xz(com_pos, lf_pos, rf_pos, foot_contacts);
    let com_rel_h = (com_pos.y - foot_ground_y).max(0.25 * s_h);
    let body_lean_tan = com_support_dist / com_rel_h;
    let walking_intent = raw_desired.length() > 0.08 && !is_electrocuted;
    let max_lean_tan = if walking_intent || ragdoll.balance.step_active {
        0.68 // ~34 deg during active step or walk
    } else {
        0.48 // ~26 deg static lean outside support polygon
    };
    let on_ice = grounded_count > 0 && floor_friction < 0.25 && foot_ground_y < 0.05;
    let treading_water = water_level.is_some_and(|wl| pelvis_pos.y < wl)
        && !is_electrocuted
        && ragdoll.reflex.health > 18.0;

    let quake_crouch = if quake_mag >= 3.0 {
        ((quake_mag - 3.0) / 5.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let can_recover = ragdoll.auto_get_up
        && ragdoll.active_enabled
        && !ragdoll.reflex.unconscious
        && ragdoll.reflex.health > 18.0
        && !taser_lock;

    let next_state = if ragdoll.balance.state == BehaviorState::Recovering {
        if !can_recover || com_vel.length() > 2.6 {
            ragdoll.balance.recovery_phase = 0.0;
            ragdoll.balance.recovery_stage = RecoveryStage::RollOrPrep;
            ragdoll.balance.recovery_stage_time = 0.0;
            ragdoll.balance.downed_still_time = 0.0;
            ragdoll.balance.recovery_foot_captured = false;
            BehaviorState::Falling
        } else {
            recovery::advance_recovery_stage(
                ragdoll,
                pelvis_rel_y,
                chest_up_dot,
                up_dot,
                cp_offset,
                com_vel_xz,
                s_h,
                dt,
            )
        }
    } else if (!walking_intent
        && (pelvis_rel_y < 0.58 * ragdoll.standing_pelvis_y
            || chest_up_dot < 0.60
            || up_dot < 0.50
            || (grounded_count > 0 && body_lean_tan > max_lean_tan)))
        || (walking_intent
            && (pelvis_rel_y < 0.56 * ragdoll.standing_pelvis_y
                || chest_up_dot < 0.45
                || up_dot < 0.35))
    {
        ragdoll.balance.fallen_time += dt;
        if pelvis_rel_y < 0.40 * ragdoll.standing_pelvis_y && com_vel.length() < 0.6 {
            if ragdoll.balance.state == BehaviorState::Downed && com_vel.length() < 0.40 {
                ragdoll.balance.downed_still_time += dt;
            } else {
                ragdoll.balance.downed_still_time = 0.0;
            }
            let required_delay =
                if ragdoll.reflex.active_wound.is_some() || ragdoll.reflex.health < 75.0 {
                    2.8
                } else {
                    1.5
                };
            if can_recover && ragdoll.balance.downed_still_time >= required_delay {
                let (strategy, lead_left, chest_fwd_y) = recovery::select_recovery_strategy(
                    ragdoll,
                    bodies,
                    chest_idx,
                    lf_pos,
                    rf_pos,
                    foot_ground_y,
                    s_h,
                );
                for (i, &j_idx) in ragdoll.joint_indices.iter().enumerate() {
                    let j = &joints[j_idx];
                    ragdoll.balance.recovery_start_poses[i] =
                        (bodies[j.parent].orientation.conjugate() * bodies[j.child].orientation)
                            .normalize();
                }
                ragdoll.balance.recovery_strategy = strategy;
                ragdoll.balance.recovery_lead_left = lead_left;
                ragdoll.balance.recovery_stage = RecoveryStage::RollOrPrep;
                ragdoll.balance.recovery_stage_time = 0.0;
                ragdoll.balance.recovery_phase = 0.0;
                ragdoll.balance.recovery_prone = chest_fwd_y < 0.0;
                ragdoll.balance.recovery_foot_captured = false;
                BehaviorState::Recovering
            } else {
                BehaviorState::Downed
            }
        } else {
            ragdoll.balance.downed_still_time = 0.0;
            BehaviorState::Falling
        }
    } else if grounded_count == 0 && ragdoll.balance.airborne_time > 0.25 {
        ragdoll.balance.fallen_time += dt;
        ragdoll.balance.downed_still_time = 0.0;
        BehaviorState::Falling
    } else {
        ragdoll.balance.fallen_time = 0.0;
        ragdoll.balance.downed_still_time = 0.0;
        let left_leg_dmg = ragdoll.reflex.bone_damage[BoneId::LeftThigh as usize]
            .max(ragdoll.reflex.bone_damage[BoneId::LeftShin as usize]);
        let right_leg_dmg = ragdoll.reflex.bone_damage[BoneId::RightThigh as usize]
            .max(ragdoll.reflex.bone_damage[BoneId::RightShin as usize]);
        let limp_active = (left_leg_dmg - right_leg_dmg).abs() > 0.15;
        let speed_limp_scale = if limp_active {
            (1.0 - 0.50 * left_leg_dmg.clamp(0.0, 1.0))
                .min(1.0 - 0.50 * right_leg_dmg.clamp(0.0, 1.0))
                .max(0.35)
        } else {
            1.0
        };
        let is_locomoting = grounded_count > 0 && raw_desired.length() > 0.08 && !is_electrocuted;
        let eff_desired = if is_locomoting {
            raw_desired * speed_limp_scale
        } else {
            Vec3::ZERO
        };
        let vel_err = if is_locomoting {
            let eff_speed = eff_desired.length();
            let des_dir = eff_desired / eff_speed;
            let v_fwd = com_vel_xz.dot(des_dir);
            let v_lat = com_vel_xz - des_dir * v_fwd;
            let fwd_err = if v_fwd < 0.0 {
                -v_fwd
            } else if v_fwd > eff_speed {
                v_fwd - eff_speed
            } else {
                0.0
            };
            v_lat + des_dir * fwd_err
        } else {
            com_vel_xz
        };
        let speed_xz = vel_err.length();
        let eff_cp_offset = if is_locomoting {
            let eff_speed = eff_desired.length();
            let des_dir = eff_desired / eff_speed;
            let to_cp = cp_xz - mid_feet_xz;
            let fwd_cp = to_cp.dot(des_dir);
            let lat_cp = (to_cp - des_dir * fwd_cp).length();
            let fwd_excess = (fwd_cp - 0.62 * s_h).max(0.0) + (-0.12 * s_h - fwd_cp).max(0.0);
            (lat_cp.powi(2) + fwd_excess.powi(2)).sqrt()
        } else {
            cp_offset
        };

        let was_stumbling = ragdoll.balance.state == BehaviorState::Stumbling;
        let enter_cp = (0.24 - 0.10 * quake_crouch) * s_h;
        let exit_cp = (0.18 - 0.06 * quake_crouch) * s_h;
        let enter_vel = 0.48 - 0.24 * quake_crouch;
        let exit_vel = 0.30 - 0.12 * quake_crouch;
        let settled_wide_stance = grounded_count >= 2
            && quake_crouch < 0.1
            && speed_xz < 0.14
            && eff_cp_offset < 0.28 * s_h;
        if settled_wide_stance {
            BehaviorState::Balanced
        } else if was_stumbling {
            if eff_cp_offset > exit_cp || speed_xz > exit_vel {
                BehaviorState::Stumbling
            } else {
                BehaviorState::Balanced
            }
        } else if eff_cp_offset > enter_cp || speed_xz > enter_vel {
            BehaviorState::Stumbling
        } else {
            BehaviorState::Balanced
        }
    };
    ragdoll.balance.state = next_state;

    // The neck/head PD gains are deliberately low so the head can flop when unconscious.
    // Feed-forward gravity compensation keeps the chin up while the character is active,
    // without stiffening the yaw axis (which destabilised the idle stance).
    if matches!(
        next_state,
        BehaviorState::Balanced
            | BehaviorState::Stumbling
            | BehaviorState::Falling
            | BehaviorState::Recovering
    ) {
        apply_head_gravity_compensation(ragdoll, bodies, joints, gravity_mag, dt);
    }

    if matches!(next_state, BehaviorState::Falling | BehaviorState::Downed) {
        ragdoll.balance.gait_phase = 0.0;
    }

    let locomotion_active = grounded_count > 0
        && raw_desired.length() > 0.08
        && !is_electrocuted
        && !matches!(
            next_state,
            BehaviorState::Falling
                | BehaviorState::Downed
                | BehaviorState::Recovering
                | BehaviorState::Passive
                | BehaviorState::Unconscious
        );
    if !locomotion_active && raw_desired.length() <= 0.08 {
        ragdoll.balance.gait_phase = 0.0;
    }

    // 7. Behavioral control per state
    match next_state {
        BehaviorState::Balanced | BehaviorState::Stumbling => {
            let pelvis_fwd = bodies[pelvis_idx].orientation * Vec3::Z;
            let fwd_xz = Vec3::new(pelvis_fwd.x, 0.0, pelvis_fwd.z).normalize_or_zero();
            let fwd_xz = if fwd_xz.length_squared() > 1e-6 {
                fwd_xz
            } else {
                Vec3::Z
            };
            let left_xz = Vec3::Y.cross(fwd_xz).normalize();
            let yaw_inv = Quat::from_rotation_y(fwd_xz.x.atan2(fwd_xz.z)).conjugate();

            // Express horizontal CoM velocity in pelvis yaw frame (local +Z = fwd, +X = left)
            let local_vel = yaw_inv * com_vel_xz;
            let teeter_active = ragdoll.balance.teetering && grounded_count > 0;
            let (teeter_pitch, teeter_roll) = if teeter_active {
                let local_escape = yaw_inv * ragdoll.balance.teeter_escape_dir;
                (local_escape.z * 0.28, -local_escape.x * 0.28)
            } else {
                (0.0, 0.0)
            };
            let drunk_gain_scale = if drunk > 0.02 {
                let scale = 1.0 - 0.35 * drunk;
                for &j_idx in &ragdoll.joint_indices {
                    joints[j_idx].motor_stiffness *= scale;
                    joints[j_idx].max_torque *= scale;
                }
                scale
            } else {
                1.0
            };

            let (drunk_pitch, drunk_roll) = if drunk > 0.02 {
                let t = ragdoll.balance.idle_time;
                (
                    (t * 1.4).sin() * 0.16 * drunk + (t * 2.9).cos() * 0.08 * drunk,
                    (t * 1.1 + 0.8).cos() * 0.18 * drunk + (t * 2.3).sin() * 0.09 * drunk,
                )
            } else {
                (0.0, 0.0)
            };

            let sway = (ragdoll.balance.idle_time * 1.6).sin() * 0.025;
            let counter_pitch = (-local_vel.z * 0.10).clamp(-0.22, 0.22);
            let counter_roll = (local_vel.x * 0.10).clamp(-0.20, 0.20);

            // Locomotion state (injury-aware limp, drunk weave, gait phase)
            let left_leg_dmg = ragdoll.reflex.bone_damage[BoneId::LeftThigh as usize]
                .max(ragdoll.reflex.bone_damage[BoneId::LeftShin as usize])
                .max(ragdoll.reflex.bone_damage[BoneId::LeftFoot as usize]);
            let right_leg_dmg = ragdoll.reflex.bone_damage[BoneId::RightThigh as usize]
                .max(ragdoll.reflex.bone_damage[BoneId::RightShin as usize])
                .max(ragdoll.reflex.bone_damage[BoneId::RightFoot as usize]);
            let max_leg_dmg = left_leg_dmg.max(right_leg_dmg);
            let limp_active = locomotion_active && max_leg_dmg >= 0.20;
            let speed_limp_scale = if limp_active {
                1.0 - 0.45 * max_leg_dmg.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let left_leg_scale = if left_leg_dmg >= 0.20 {
                (1.0 - 0.50 * left_leg_dmg.clamp(0.0, 1.0)).max(0.35)
            } else {
                1.0
            };
            let right_leg_scale = if right_leg_dmg >= 0.20 {
                (1.0 - 0.50 * right_leg_dmg.clamp(0.0, 1.0)).max(0.35)
            } else {
                1.0
            };

            let mut eff_desired = if locomotion_active {
                raw_desired * speed_limp_scale
            } else {
                Vec3::ZERO
            };
            if locomotion_active && drunk > 0.05 {
                let weave = (ragdoll.balance.idle_time * 1.4).sin() * 0.45 * drunk;
                eff_desired = Quat::from_rotation_y(weave) * eff_desired;
            }
            let eff_speed = eff_desired.length();
            if locomotion_active {
                if ragdoll.balance.gait_phase == 0.0 {
                    ragdoll.balance.gait_phase = std::f32::consts::FRAC_PI_2;
                }
                ragdoll.balance.gait_phase = (ragdoll.balance.gait_phase
                    + dt * (2.6 + 1.5 * eff_speed))
                    % std::f32::consts::TAU;
            }
            let gait_phase = ragdoll.balance.gait_phase;
            let stride_amp = (eff_speed / 1.8).clamp(0.25, 1.15);
            let limp_roll = if limp_active {
                (right_leg_dmg - left_leg_dmg).clamp(-1.0, 1.0) * 0.12
            } else {
                0.0
            };

            // Spine, chest, neck, head (forward bracing crouch lean during earthquakes, lean-back when teetering)
            let quake_lean = 0.08 * quake_crouch;
            set_target(
                ragdoll,
                joints,
                JointId::LowerSpine,
                Quat::from_euler(
                    glam::EulerRot::XYZ,
                    counter_pitch * 0.5
                        + sway
                        + quake_lean
                        + teeter_pitch * 0.5
                        + drunk_pitch * 0.6,
                    0.0,
                    counter_roll * 0.5 + teeter_roll * 0.5 + drunk_roll * 0.6 + limp_roll * 0.6,
                ),
            );
            set_target(
                ragdoll,
                joints,
                JointId::ChestSpine,
                Quat::from_euler(
                    glam::EulerRot::XYZ,
                    counter_pitch * 0.6
                        + sway * 0.5
                        + quake_lean
                        + teeter_pitch * 0.5
                        + drunk_pitch * 0.6,
                    0.0,
                    counter_roll * 0.6 + teeter_roll * 0.5 + drunk_roll * 0.6 + limp_roll * 0.6,
                ),
            );
            set_target(
                ragdoll,
                joints,
                JointId::Neck,
                Quat::from_rotation_x(
                    -counter_pitch * 0.4 - quake_lean * 0.6 - teeter_pitch * 0.35,
                ),
            );
            set_target(
                ragdoll,
                joints,
                JointId::Head,
                Quat::from_rotation_x(
                    -counter_pitch * 0.3 - quake_lean * 0.6 - teeter_pitch * 0.35,
                ),
            );

            // Arms: counter-swing during active walking (unless holding/wounded/OnFire), otherwise standing/stumbling flare
            let is_stumbling = next_state == BehaviorState::Stumbling;
            let mut flare = if is_stumbling { 0.48 } else { 0.10 };
            flare += 0.55 * quake_crouch;
            if on_ice && com_speed_xz > 0.12 {
                flare = flare.max(0.42);
            }
            if teeter_active {
                flare = flare.max(0.85);
            }
            let walk_flare = if on_ice && com_speed_xz > 0.12 {
                0.42
            } else {
                0.10
            };
            let windmill = if teeter_active {
                (ragdoll.balance.idle_time * 9.5).sin() * 0.85
            } else {
                0.0
            };
            let arm_pitch_swing = (-local_vel.z * 0.25).clamp(-0.55, 0.55);
            let elbow_bend = if is_stumbling || quake_mag >= 3.0 || teeter_active {
                -0.55
            } else {
                -0.25
            };
            let on_fire = ragdoll.reflex.status_effect == StatusEffect::OnFire
                && ragdoll.reflex.status_intensity > 0.05;
            let left_arm_wounded = ragdoll.reflex.bone_damage[BoneId::LeftUpperArm as usize]
                >= 0.20
                || ragdoll.reflex.bone_damage[BoneId::LeftForearm as usize] >= 0.20
                || ragdoll.reflex.bone_damage[BoneId::LeftHand as usize] >= 0.20
                || ragdoll
                    .reflex
                    .active_wound
                    .is_some_and(|w| w.region == WoundRegion::LeftArm);
            let right_arm_wounded = ragdoll.reflex.bone_damage[BoneId::RightUpperArm as usize]
                >= 0.20
                || ragdoll.reflex.bone_damage[BoneId::RightForearm as usize] >= 0.20
                || ragdoll.reflex.bone_damage[BoneId::RightHand as usize] >= 0.20
                || ragdoll
                    .reflex
                    .active_wound
                    .is_some_and(|w| w.region == WoundRegion::RightArm);

            // Left arm (+X): +Z rotation flares outward
            if locomotion_active
                && ragdoll.reflex.left_held.is_none()
                && !left_arm_wounded
                && !on_fire
            {
                let left_shoulder_pitch = 0.40 * stride_amp * gait_phase.sin();
                set_target(
                    ragdoll,
                    joints,
                    JointId::LeftShoulder,
                    Quat::from_euler(glam::EulerRot::XYZ, left_shoulder_pitch, 0.0, walk_flare),
                );
                set_target(
                    ragdoll,
                    joints,
                    JointId::LeftElbow,
                    Quat::from_rotation_x(-0.35),
                );
            } else {
                set_target(
                    ragdoll,
                    joints,
                    JointId::LeftShoulder,
                    Quat::from_euler(
                        glam::EulerRot::XYZ,
                        arm_pitch_swing + windmill,
                        0.0,
                        flare + (-local_vel.x * 0.18).clamp(-0.35, 0.35),
                    ),
                );
                set_target(
                    ragdoll,
                    joints,
                    JointId::LeftElbow,
                    Quat::from_rotation_x(elbow_bend),
                );
            }
            set_target(ragdoll, joints, JointId::LeftWrist, Quat::IDENTITY);

            // Right arm (-X): -Z rotation flares outward
            if locomotion_active
                && ragdoll.reflex.right_held.is_none()
                && !right_arm_wounded
                && !on_fire
            {
                let right_shoulder_pitch = -0.40 * stride_amp * gait_phase.sin();
                set_target(
                    ragdoll,
                    joints,
                    JointId::RightShoulder,
                    Quat::from_euler(glam::EulerRot::XYZ, right_shoulder_pitch, 0.0, -walk_flare),
                );
                set_target(
                    ragdoll,
                    joints,
                    JointId::RightElbow,
                    Quat::from_rotation_x(-0.35),
                );
            } else {
                set_target(
                    ragdoll,
                    joints,
                    JointId::RightShoulder,
                    Quat::from_euler(
                        glam::EulerRot::XYZ,
                        arm_pitch_swing - windmill,
                        0.0,
                        -flare + (-local_vel.x * 0.18).clamp(-0.35, 0.35),
                    ),
                );
                set_target(
                    ragdoll,
                    joints,
                    JointId::RightElbow,
                    Quat::from_rotation_x(elbow_bend),
                );
            }
            set_target(ragdoll, joints, JointId::RightWrist, Quat::IDENTITY);

            // Legs: procedural anti-phase bipedal walking vs capture-point stepping vs stance
            if is_stumbling && grounded_count > 0 && !taser_lock {
                if !ragdoll.balance.step_active {
                    let swing_left = match foot_contacts {
                        (false, true) => true,
                        (true, false) => false,
                        _ => (cp_xz - mid_feet_xz).dot(left_xz) >= 0.0,
                    };
                    ragdoll.balance.step_active = true;
                    ragdoll.balance.swing_left = swing_left;
                    ragdoll.balance.step_phase = 0.0;
                }

                let step_duration = 0.34 * s_h.sqrt();
                ragdoll.balance.step_phase += dt / step_duration;

                // Update step target in XZ around pelvis
                let side_sign = if ragdoll.balance.swing_left {
                    1.0
                } else {
                    -1.0
                };
                let lat_offset = left_xz * (side_sign * (0.095 + 0.06 * quake_crouch) * s_w);
                let teeter_bias = if teeter_active {
                    ragdoll.balance.teeter_escape_dir * (0.18 * s_h)
                } else {
                    Vec3::ZERO
                };
                let raw_target = cp_xz + com_vel_xz * 0.12 + lat_offset + teeter_bias;
                let pelvis_xz = Vec3::new(pelvis_pos.x, foot_ground_y, pelvis_pos.z);
                let mut rel_target = raw_target - pelvis_xz;
                rel_target.y = 0.0;
                let max_stride = 0.65 * s_h;
                if rel_target.length() > max_stride {
                    rel_target = rel_target.normalize() * max_stride;
                }
                ragdoll.balance.step_target_xz = pelvis_xz + rel_target;

                let fwd_comp = (rel_target.dot(fwd_xz) / (0.50 * s_h)).clamp(-1.0, 1.0);
                let lat_comp = (rel_target.dot(left_xz) / (0.40 * s_h)).clamp(-0.55, 0.55);

                let phase = ragdoll.balance.step_phase;
                let step_delta_y =
                    (step_target_ground_y - foot_ground_y).clamp(-0.35 * s_h, 0.42 * s_h);
                let step_norm = step_delta_y / s_h;
                let (swing_hip, swing_knee, swing_ankle) = if phase < 0.55 {
                    let lift = (phase / 0.35).clamp(0.0, 1.0);
                    let (extra_lift_hip, extra_lift_knee) = if step_delta_y > 0.03 {
                        (-step_norm * 1.45 * lift, step_norm * 2.15 * lift)
                    } else {
                        (0.0, 0.0)
                    };
                    (
                        Quat::from_euler(
                            glam::EulerRot::XYZ,
                            -fwd_comp * 0.65 * lift + extra_lift_hip,
                            0.0,
                            lat_comp * 0.45 * lift,
                        ),
                        Quat::from_rotation_x(0.95 * lift + extra_lift_knee),
                        Quat::from_rotation_x(-0.28 * lift),
                    )
                } else {
                    let reach = ((phase - 0.55) / 0.45).clamp(0.0, 1.0);
                    let mut hip_x = -fwd_comp * (0.65 - 0.10 * reach);
                    let mut knee_x = 0.95 * (1.0 - reach) + 0.12 * reach;
                    let mut ankle_x = -0.28 * (1.0 - reach) - 0.05 * reach;
                    if step_delta_y > 0.03 {
                        knee_x += step_norm * 1.1;
                        hip_x -= step_norm * 0.85;
                    } else if step_delta_y < -0.03 {
                        knee_x = (knee_x + step_norm * 0.6).max(0.02);
                        ankle_x += (-step_norm) * 0.45 * reach;
                    }
                    (
                        Quat::from_euler(
                            glam::EulerRot::XYZ,
                            hip_x,
                            0.0,
                            lat_comp * (0.45 - 0.10 * reach),
                        ),
                        Quat::from_rotation_x(knee_x),
                        Quat::from_rotation_x(ankle_x),
                    )
                };

                // Stance leg keeps athletic knee bend & slight counter-brace (deepens during earthquakes)
                let stance_hip_x = -0.05 - 0.28 * quake_crouch;
                let stance_knee_x = 0.10 + 0.36 * quake_crouch;
                let stance_ankle_x = -0.05 - 0.08 * quake_crouch;
                let stance_hip = Quat::from_rotation_x(stance_hip_x);
                let stance_knee = Quat::from_rotation_x(stance_knee_x);
                let stance_ankle = Quat::from_rotation_x(stance_ankle_x);

                if ragdoll.balance.swing_left {
                    set_target(ragdoll, joints, JointId::LeftHip, swing_hip);
                    set_target(ragdoll, joints, JointId::LeftKnee, swing_knee);
                    set_target(ragdoll, joints, JointId::LeftAnkle, swing_ankle);
                    set_target(ragdoll, joints, JointId::RightHip, stance_hip);
                    set_target(ragdoll, joints, JointId::RightKnee, stance_knee);
                    set_target(ragdoll, joints, JointId::RightAnkle, stance_ankle);
                } else {
                    set_target(ragdoll, joints, JointId::RightHip, swing_hip);
                    set_target(ragdoll, joints, JointId::RightKnee, swing_knee);
                    set_target(ragdoll, joints, JointId::RightAnkle, swing_ankle);
                    set_target(ragdoll, joints, JointId::LeftHip, stance_hip);
                    set_target(ragdoll, joints, JointId::LeftKnee, stance_knee);
                    set_target(ragdoll, joints, JointId::LeftAnkle, stance_ankle);
                }

                if ragdoll.balance.step_phase >= 1.0 {
                    ragdoll.balance.step_active = false;
                    ragdoll.balance.step_phase = 0.0;
                }
            } else if locomotion_active {
                ragdoll.balance.step_active = false;
                ragdoll.balance.step_phase = 0.0;
                let limp_hip_dip = if limp_active {
                    (right_leg_dmg - left_leg_dmg).clamp(-1.0, 1.0) * 0.08
                } else {
                    0.0
                };
                for (is_left, phase, leg_scale, hip_jid, knee_jid, ankle_jid) in [
                    (
                        true,
                        gait_phase,
                        left_leg_scale,
                        JointId::LeftHip,
                        JointId::LeftKnee,
                        JointId::LeftAnkle,
                    ),
                    (
                        false,
                        gait_phase + std::f32::consts::PI,
                        right_leg_scale,
                        JointId::RightHip,
                        JointId::RightKnee,
                        JointId::RightAnkle,
                    ),
                ] {
                    let s = phase.sin();
                    let p_wrap = phase % std::f32::consts::TAU;
                    let (hip_x, knee_x, ankle_x) = if s > 0.0 {
                        // Swing phase (0..PI): lift knee to clear floor, swing hip forward, extend knee for heel-strike
                        let u = (p_wrap / std::f32::consts::PI).clamp(0.0, 1.0);
                        let swing_t =
                            0.5 - 0.5 * ((u / 0.80).clamp(0.0, 1.0) * std::f32::consts::PI).cos();
                        let hip_angle = (0.26 - 0.84 * swing_t) * stride_amp * leg_scale;
                        let lift_wave = (u.powf(0.70) * std::f32::consts::PI).sin().max(0.0);
                        let knee_angle = 0.12 + 0.85 * stride_amp * lift_wave;
                        let ankle_angle = (-0.52 * lift_wave).clamp(-0.55, 0.0);
                        (hip_angle, knee_angle, ankle_angle)
                    } else {
                        // Stance phase (PI..2*PI): sweep hip from -0.58 forward to +0.26 back, firm knee, push-off ankle
                        let u = ((p_wrap - std::f32::consts::PI) / std::f32::consts::PI)
                            .clamp(0.0, 1.0);
                        let stance_t = 0.5 - 0.5 * (u * std::f32::consts::PI).cos();
                        let hip_angle = (-0.58 + 0.84 * stance_t) * stride_amp * leg_scale;
                        (hip_angle, 0.12, 0.20 * (-s))
                    };
                    let hip_z = if is_left {
                        0.06 + limp_hip_dip
                    } else {
                        -0.06 + limp_hip_dip
                    };
                    set_target(
                        ragdoll,
                        joints,
                        hip_jid,
                        Quat::from_euler(glam::EulerRot::XYZ, hip_x, 0.0, hip_z),
                    );
                    set_target(ragdoll, joints, knee_jid, Quat::from_rotation_x(knee_x));
                    set_target(ragdoll, joints, ankle_jid, Quat::from_rotation_x(ankle_x));

                    let gain_boost = if s > 0.0 { 2.25 } else { 1.65 };
                    let damp_scale_leg = if s > 0.0 { 0.45 } else { 1.0 };
                    for jid in [hip_jid, knee_jid] {
                        let j = &mut joints[ragdoll.joint_indices[jid as usize]];
                        j.motor_stiffness *= gain_boost;
                        j.motor_damping *= damp_scale_leg;
                        j.max_torque *= gain_boost;
                    }
                    if s > 0.0 {
                        let j = &mut joints[ragdoll.joint_indices[ankle_jid as usize]];
                        j.motor_stiffness *= 1.8;
                        j.max_torque *= 1.8;
                    }
                }
            } else {
                ragdoll.balance.step_active = false;
                ragdoll.balance.step_phase = 0.0;
                let stance_hip_x = -0.04 - 0.28 * quake_crouch;
                let stance_knee_x = 0.08 + 0.36 * quake_crouch;
                let stance_ankle_x = -0.04 - 0.08 * quake_crouch;
                let hip_abduct = 0.08 * quake_crouch;
                let stance_knee = Quat::from_rotation_x(stance_knee_x);
                let stance_ankle = Quat::from_rotation_x(stance_ankle_x);
                set_target(
                    ragdoll,
                    joints,
                    JointId::LeftHip,
                    Quat::from_euler(glam::EulerRot::XYZ, stance_hip_x, 0.0, hip_abduct),
                );
                set_target(ragdoll, joints, JointId::LeftKnee, stance_knee);
                set_target(ragdoll, joints, JointId::LeftAnkle, stance_ankle);
                set_target(
                    ragdoll,
                    joints,
                    JointId::RightHip,
                    Quat::from_euler(glam::EulerRot::XYZ, stance_hip_x, 0.0, -hip_abduct),
                );
                set_target(ragdoll, joints, JointId::RightKnee, stance_knee);
                set_target(ragdoll, joints, JointId::RightAnkle, stance_ankle);
            }

            // Virtual upright & CoM support ONLY when grounded (with smooth airborne grace)
            let airborne_fade = (1.0 - (ragdoll.balance.airborne_time / 0.16)).clamp(0.0, 1.0);
            let foot_scale = if grounded_count >= 2 {
                1.0
            } else if grounded_count == 1 {
                0.65
            } else {
                0.45 * airborne_fade
            };

            if foot_scale > 0.001 {
                let taser_scale = if taser_lock {
                    (1.0 - 0.88 * ragdoll.reflex.status_intensity).clamp(0.05, 1.0)
                } else {
                    1.0
                };
                let strength_scale = foot_scale * mu * drunk_gain_scale * taser_scale;

                // Upright PD on Pelvis and Chest preserving yaw (tilted by drunk/concussion sway when active)
                let (pelvis_target_up, chest_target_up) = if drunk > 0.02 {
                    let yaw_rot = Quat::from_rotation_y(fwd_xz.x.atan2(fwd_xz.z));
                    (
                        (yaw_rot
                            * Quat::from_euler(
                                glam::EulerRot::XYZ,
                                drunk_pitch * 0.45,
                                0.0,
                                drunk_roll * 0.45,
                            )
                            * Vec3::Y)
                            .normalize(),
                        (yaw_rot
                            * Quat::from_euler(
                                glam::EulerRot::XYZ,
                                drunk_pitch * 0.85,
                                0.0,
                                drunk_roll * 0.85,
                            )
                            * Vec3::Y)
                            .normalize(),
                    )
                } else {
                    (Vec3::Y, Vec3::Y)
                };
                let upright_walk_boost = if locomotion_active { 2.4 } else { 1.0 };
                apply_pitched_upright_pd(
                    &mut bodies[pelvis_idx],
                    pelvis_target_up,
                    320.0 * m_ratio * h_ratio * strength_scale * upright_walk_boost,
                    22.0 * damp_scale * foot_scale,
                    165.0 * m_ratio * h_ratio * strength_scale * upright_walk_boost,
                    dt,
                );
                apply_pitched_upright_pd(
                    &mut bodies[chest_idx],
                    chest_target_up,
                    260.0 * m_ratio * h_ratio * strength_scale * upright_walk_boost,
                    18.0 * damp_scale * foot_scale,
                    135.0 * m_ratio * h_ratio * strength_scale * upright_walk_boost,
                    dt,
                );

                // Gentle vertical gravity-compensation support when near standing height
                let rel_frac = pelvis_rel_y / ragdoll.standing_pelvis_y.max(0.2);
                if (0.45..=1.12).contains(&rel_frac) && bodies[pelvis_idx].linear_velocity.y < 0.8 {
                    let height_fade = ((rel_frac - 0.45) / 0.20).clamp(0.0, 1.0);
                    let target_y = foot_ground_y
                        + (if locomotion_active { 0.98 } else { 0.96 } - 0.10 * quake_crouch)
                            * ragdoll.standing_pelvis_y;
                    let height_err = target_y - pelvis_pos.y;
                    let pelvis_vy = bodies[pelvis_idx].linear_velocity.y;
                    let grav_ff = if locomotion_active { 0.72 } else { 0.36 };
                    let support_lean_fade = if locomotion_active {
                        1.0
                    } else {
                        1.0 - ((body_lean_tan - 0.25) / 0.30).clamp(0.0, 1.0)
                    };
                    let fy_raw = (total_mass * gravity_mag * grav_ff
                        + height_err * (total_mass * 28.0)
                        - pelvis_vy * (total_mass * 4.5))
                        * strength_scale
                        * height_fade
                        * support_lean_fade;
                    let fy = fy_raw.clamp(0.0, total_mass * gravity_mag * 1.12);
                    // Spread the support over the torso instead of routing a total-mass
                    // force through the 11 kg pelvis (which hoisted the hips ~7x harder
                    // than the rest of the skeleton).
                    apply_body_support_accel(
                        ragdoll,
                        bodies,
                        ragdoll_bone_mass,
                        fy / total_mass,
                        dt,
                    );
                }

                // Horizontal ankle-strategy restoring force toward true ankle support polygon
                // (using ankle joint world positions, NOT forward-shifted toe box centers!)
                let la_j = &joints[ragdoll.joint_indices[JointId::LeftAnkle as usize]];
                let ra_j = &joints[ragdoll.joint_indices[JointId::RightAnkle as usize]];
                let la_pos = bodies[la_j.child].world_point(la_j.anchor_child);
                let ra_pos = bodies[ra_j.child].world_point(ra_j.anchor_child);
                let mid_ankles_xz = Vec3::new(
                    0.5 * (la_pos.x + ra_pos.x),
                    foot_ground_y,
                    0.5 * (la_pos.z + ra_pos.z),
                );
                let mut support_center = match foot_contacts {
                    (true, true) => mid_ankles_xz,
                    (true, false) => Vec3::new(la_pos.x, foot_ground_y, la_pos.z),
                    (false, true) => Vec3::new(ra_pos.x, foot_ground_y, ra_pos.z),
                    (false, false) => mid_ankles_xz,
                };
                if teeter_active && grounded_count >= 2 {
                    support_center += ragdoll.balance.teeter_escape_dir * (0.12 * s_h);
                }
                if drunk > 0.02 {
                    let t = ragdoll.balance.idle_time;
                    support_center += Vec3::new(
                        (t * 1.3).sin() * 0.14 * drunk * s_h,
                        0.0,
                        (t * 0.95).cos() * 0.14 * drunk * s_h,
                    );
                }
                let raw_horiz_err = Vec3::new(
                    support_center.x - com_pos.x,
                    0.0,
                    support_center.z - com_pos.z,
                );
                // Tight deadzone for healthy upright stance; wider only when hunched with a wound
                let deadzone = if ragdoll.reflex.active_wound.is_none() {
                    0.025 * s_h
                } else {
                    0.12 * s_h
                };
                let err_len = raw_horiz_err.length();
                let horiz_err = if err_len > deadzone {
                    raw_horiz_err * ((err_len - deadzone) / err_len)
                } else {
                    Vec3::ZERO
                };
                let stumble_scale = if teeter_active && grounded_count == 1 {
                    0.15
                } else if is_stumbling {
                    0.35
                } else {
                    1.0
                };
                if !is_electrocuted {
                    let ankle_walk_blend = if locomotion_active { 0.12 } else { 1.0 };
                    let mut f_horiz = (horiz_err * (total_mass * 10.0)
                        - com_vel_xz * (total_mass * 8.0))
                        * strength_scale
                        * stumble_scale
                        * ankle_walk_blend;
                    let max_f_horiz =
                        total_mass * 2.2 * strength_scale * stumble_scale * ankle_walk_blend;
                    let f_len = f_horiz.length();
                    if f_len > max_f_horiz && f_len > 1e-6 {
                        f_horiz *= max_f_horiz / f_len;
                    }
                    if locomotion_active {
                        let walk_dir = eff_desired.normalize_or_zero();
                        let lead_foot_ahead = match foot_contacts {
                            (true, true) => (lf_pos - pelvis_pos)
                                .dot(walk_dir)
                                .max((rf_pos - pelvis_pos).dot(walk_dir)),
                            (true, false) => (lf_pos - pelvis_pos).dot(walk_dir),
                            (false, true) => (rf_pos - pelvis_pos).dot(walk_dir),
                            (false, false) => 0.0,
                        };
                        // Throttle forward push if pelvis has already outrun all grounded feet
                        let overshot = (-lead_foot_ahead - 0.16 * s_h).max(0.0);
                        let propulsion_guard = (1.0 - overshot / (0.22 * s_h)).clamp(0.15, 1.0);

                        // Throttle f_walk when blocked forward by another ragdoll or obstacle
                        let my_ragdoll_id = bodies[pelvis_idx].ragdoll_id;
                        let mut block_factor = 1.0_f32;
                        for b in bodies.iter() {
                            if b.inv_mass > 0.0 && b.ragdoll_id != my_ragdoll_id {
                                let to_b = b.position - pelvis_pos;
                                let fwd_d = to_b.dot(walk_dir);
                                if fwd_d > 0.05 && fwd_d < 0.65 * s_h {
                                    let side_d = (to_b - walk_dir * fwd_d).length();
                                    if side_d < 0.35 * s_h {
                                        block_factor = block_factor
                                            .min((fwd_d / (0.65 * s_h)).clamp(0.2, 1.0));
                                    }
                                }
                            }
                        }

                        let mut f_walk = (eff_desired - com_vel_xz)
                            * (total_mass * 6.5)
                            * strength_scale
                            * propulsion_guard
                            * block_factor;
                        let max_f_walk =
                            total_mass * 6.0 * strength_scale * propulsion_guard * block_factor;
                        let fw_len = f_walk.length();
                        if fw_len > max_f_walk && fw_len > 1e-6 {
                            f_walk *= max_f_walk / fw_len;
                        }
                        f_horiz += f_walk;
                    }
                    let pelvis = &mut bodies[pelvis_idx];
                    pelvis.linear_velocity += f_horiz * (dt * pelvis.inv_mass);

                    // Gentle horizontal personal-space separation between upright ragdolls' chests within 0.62 * s_h
                    let my_ragdoll_id = bodies[chest_idx].ragdoll_id;
                    let chest_pos = bodies[chest_idx].position;
                    if chest_up_dot > 0.6 {
                        let personal_space = 0.62 * s_h;
                        let mut sep_force = Vec3::ZERO;
                        for b in bodies.iter() {
                            if b.ragdoll_id.is_some()
                                && b.ragdoll_id != my_ragdoll_id
                                && b.bone_id == Some(BoneId::Chest as u8)
                            {
                                let other_up = (b.orientation * Vec3::Y).y;
                                if other_up > 0.6 {
                                    let d_xz = Vec3::new(
                                        chest_pos.x - b.position.x,
                                        0.0,
                                        chest_pos.z - b.position.z,
                                    );
                                    let dist = d_xz.length();
                                    if dist < personal_space && dist > 1e-4 {
                                        let overlap = personal_space - dist;
                                        let dir = d_xz / dist;
                                        sep_force +=
                                            dir * (total_mass * 8.0 * (overlap / personal_space));
                                    }
                                }
                            }
                        }
                        if sep_force.length_squared() > 1e-6 {
                            let max_sep = total_mass * 3.0;
                            let s_len = sep_force.length();
                            if s_len > max_sep {
                                sep_force *= max_sep / s_len;
                            }
                            let half_imp = sep_force * (dt * 0.5);
                            bodies[chest_idx].linear_velocity +=
                                half_imp * bodies[chest_idx].inv_mass;
                            bodies[pelvis_idx].linear_velocity +=
                                half_imp * bodies[pelvis_idx].inv_mass;
                        }
                    }
                }

                // Smooth yaw steering toward eff_desired during active locomotion
                if locomotion_active {
                    if let Some(target_fwd) = eff_desired.try_normalize() {
                        let apply_yaw_pd = |body: &mut RigidBody, cur_fwd_xz: Vec3| {
                            if body.inv_mass == 0.0 || cur_fwd_xz.length_squared() < 1e-6 {
                                return;
                            }
                            let yaw_err = cur_fwd_xz
                                .cross(target_fwd)
                                .y
                                .atan2(cur_fwd_xz.dot(target_fwd));
                            let kp_yaw = 45.0 * m_ratio * h_ratio * strength_scale;
                            let kd_yaw = 10.0 * damp_scale;
                            let raw_tau_y = yaw_err * kp_yaw - body.angular_velocity.y * kd_yaw;
                            let w_ang = body.generalized_angular_inv_mass(Vec3::Y);
                            if w_ang < 1e-12 {
                                return;
                            }
                            let denom = 1.0 + w_ang * dt * (kd_yaw + dt * kp_yaw);
                            let max_tau = 45.0 * m_ratio * h_ratio * strength_scale;
                            let mut tau_y = (raw_tau_y / denom).clamp(-max_tau, max_tau);
                            let max_dw = 0.25;
                            if (tau_y * dt * w_ang).abs() > max_dw {
                                tau_y = tau_y.signum() * (max_dw / (dt * w_ang));
                            }
                            let dw = body.inv_inertia_world_mul(Vec3::Y * (tau_y * dt));
                            body.angular_velocity += dw;
                        };

                        apply_yaw_pd(&mut bodies[pelvis_idx], fwd_xz);
                        let chest_fwd = bodies[chest_idx].orientation * Vec3::Z;
                        let chest_fwd_xz =
                            Vec3::new(chest_fwd.x, 0.0, chest_fwd.z).normalize_or_zero();
                        apply_yaw_pd(
                            &mut bodies[chest_idx],
                            if chest_fwd_xz.length_squared() > 1e-6 {
                                chest_fwd_xz
                            } else {
                                fwd_xz
                            },
                        );
                    }
                }

                if taser_lock {
                    let lean_xz =
                        Vec3::new(com_pos.x - mid_feet_xz.x, 0.0, com_pos.z - mid_feet_xz.z);
                    let lean_len = lean_xz.length();
                    let fall_dir = if com_speed_xz > 0.20 {
                        com_vel_xz / com_speed_xz
                    } else if lean_len >= 0.015 {
                        lean_xz / lean_len
                    } else {
                        let angle = ragdoll.balance.idle_time * 7.3 + pelvis_pos.x * 13.0;
                        Vec3::new(angle.cos(), 0.0, angle.sin()).normalize_or_zero()
                    };
                    let topple_force = total_mass * 2.2 * ragdoll.reflex.status_intensity;
                    let chest = &mut bodies[chest_idx];
                    chest.linear_velocity += fall_dir * (topple_force * dt * chest.inv_mass);
                }

                // Damp idle yaw spin & plant feet firmly on the floor when Balanced (disabled during earthquakes >= 3.0 or stagger/drunk or taser lock or active walking or 1-foot cliff teeter)
                if !is_stumbling
                    && !taser_lock
                    && quake_mag < 3.0
                    && drunk < 0.05
                    && raw_desired.length() <= 0.08
                    && (!teeter_active || grounded_count >= 2)
                {
                    let grip_scale = if on_ice {
                        (floor_friction / 0.75).clamp(0.05, 1.0)
                    } else {
                        1.0
                    };
                    let foot_grip = (-45.0 * grip_scale * dt).exp();
                    let yaw_damp = (-95.0 * grip_scale * dt).exp();
                    if foot_contacts.0 {
                        let lf = &mut bodies[ragdoll.body_indices[BoneId::LeftFoot as usize]];
                        let v_xz = Vec3::new(lf.linear_velocity.x, 0.0, lf.linear_velocity.z);
                        if v_xz.length() < 0.55 {
                            lf.linear_velocity.x *= foot_grip;
                            lf.linear_velocity.z *= foot_grip;
                            lf.angular_velocity *= foot_grip;
                        }
                    }
                    if foot_contacts.1 {
                        let rf = &mut bodies[ragdoll.body_indices[BoneId::RightFoot as usize]];
                        let v_xz = Vec3::new(rf.linear_velocity.x, 0.0, rf.linear_velocity.z);
                        if v_xz.length() < 0.55 {
                            rf.linear_velocity.x *= foot_grip;
                            rf.linear_velocity.z *= foot_grip;
                            rf.angular_velocity *= foot_grip;
                        }
                    }
                    if grounded_count >= 2 && com_vel_xz.length() < 0.55 {
                        for bone in [
                            BoneId::Pelvis,
                            BoneId::LowerSpine,
                            BoneId::Chest,
                            BoneId::LeftThigh,
                            BoneId::LeftShin,
                            BoneId::RightThigh,
                            BoneId::RightShin,
                        ] {
                            bodies[ragdoll.body_indices[bone as usize]]
                                .angular_velocity
                                .y *= yaw_damp;
                        }
                    }
                }
            }
        }
        BehaviorState::Falling => {
            ragdoll.balance.step_active = false;
            ragdoll.balance.gait_phase = 0.0;
            for &j_idx in &ragdoll.joint_indices {
                joints[j_idx].motor_stiffness *= 0.28;
                joints[j_idx].motor_damping *= 0.45;
                joints[j_idx].max_torque *= 0.35;
            }
            // Reset spine targets so reflex offsets never accumulate across substeps
            set_target(ragdoll, joints, JointId::LowerSpine, Quat::IDENTITY);
            set_target(ragdoll, joints, JointId::ChestSpine, Quat::IDENTITY);
            // Reset leg targets gently
            set_target(ragdoll, joints, JointId::LeftHip, Quat::IDENTITY);
            set_target(ragdoll, joints, JointId::RightHip, Quat::IDENTITY);
            set_target(
                ragdoll,
                joints,
                JointId::LeftKnee,
                Quat::from_rotation_x(0.15),
            );
            set_target(
                ragdoll,
                joints,
                JointId::RightKnee,
                Quat::from_rotation_x(0.15),
            );
            set_target(ragdoll, joints, JointId::LeftAnkle, Quat::IDENTITY);
            set_target(ragdoll, joints, JointId::RightAnkle, Quat::IDENTITY);
            // Keep neck mildly stiff to protect head
            joints[ragdoll.joint_indices[JointId::Neck as usize]].motor_stiffness *= 1.8;
            joints[ragdoll.joint_indices[JointId::Head as usize]].motor_stiffness *= 1.8;
            set_target(ragdoll, joints, JointId::Neck, Quat::IDENTITY);
            set_target(ragdoll, joints, JointId::Head, Quat::IDENTITY);

            // Raise arms forward/downward to brace for impact
            set_target(
                ragdoll,
                joints,
                JointId::LeftShoulder,
                Quat::from_euler(glam::EulerRot::XYZ, -0.75, 0.0, 0.25),
            );
            set_target(
                ragdoll,
                joints,
                JointId::RightShoulder,
                Quat::from_euler(glam::EulerRot::XYZ, -0.75, 0.0, -0.25),
            );
            set_target(
                ragdoll,
                joints,
                JointId::LeftElbow,
                Quat::from_rotation_x(-0.65),
            );
            set_target(
                ragdoll,
                joints,
                JointId::RightElbow,
                Quat::from_rotation_x(-0.65),
            );
        }
        BehaviorState::Downed => {
            ragdoll.balance.step_active = false;
            let is_wounded = ragdoll.reflex.active_wound.is_some();
            for &j_idx in &ragdoll.joint_indices {
                // Always reset motor_target so reflex offsets never spin/accumulate across substeps!
                joints[j_idx].motor_target = (joints[j_idx].frame_parent.conjugate()
                    * joints[j_idx].frame_child)
                    .normalize();
                if is_wounded {
                    joints[j_idx].motor_stiffness *= 0.04;
                    joints[j_idx].motor_damping *= 0.25;
                    joints[j_idx].max_torque *= 0.08;
                } else {
                    joints[j_idx].motor_stiffness = 0.0;
                    joints[j_idx].motor_damping *= 0.25;
                    joints[j_idx].max_torque *= 0.08;
                }
            }
        }
        BehaviorState::Recovering => {
            ragdoll.balance.step_active = false;
            if !ragdoll.balance.recovery_foot_captured
                && ragdoll.balance.recovery_phase > 0.40
                && (pelvis_rel_y > 0.28 * ragdoll.standing_pelvis_y
                    || ragdoll.balance.recovery_phase > 0.52)
            {
                // The IK solves for the ankle (the end of the leg chain), so bias target height
                // slightly below rest ankle height so PD motors press the foot firmly into contact.
                let ankle_y = foot_ground_y + 0.025 * s_h;
                // Plant the feet under their hips (with a slight lead/trail stagger along
                // horizontal facing) rather than where they happened to lie.
                let chest_fwd_xz = {
                    let v = bodies[chest_idx].orientation * Vec3::Z;
                    Vec3::new(v.x, 0.0, v.z)
                };
                let pelvis_fwd_xz = {
                    let v = bodies[pelvis_idx].orientation * Vec3::Z;
                    Vec3::new(v.x, 0.0, v.z)
                };
                let fwd_xz = if chest_fwd_xz.length_squared() > 0.12 {
                    chest_fwd_xz.normalize()
                } else if pelvis_fwd_xz.length_squared() > 0.12 {
                    pelvis_fwd_xz.normalize()
                } else {
                    Vec3::ZERO
                };
                let (l_off, r_off) = if ragdoll.balance.recovery_lead_left {
                    (0.16 * s_h * fwd_xz, -0.04 * s_h * fwd_xz)
                } else {
                    (-0.04 * s_h * fwd_xz, 0.16 * s_h * fwd_xz)
                };
                let lh = &joints[ragdoll.joint_indices[JointId::LeftHip as usize]];
                let rh = &joints[ragdoll.joint_indices[JointId::RightHip as usize]];
                let lh_world = bodies[lh.parent].world_point(lh.anchor_parent);
                let rh_world = bodies[rh.parent].world_point(rh.anchor_parent);
                ragdoll.balance.recovery_foot_l =
                    Vec3::new(lh_world.x + l_off.x, ankle_y, lh_world.z + l_off.z);
                ragdoll.balance.recovery_foot_r =
                    Vec3::new(rh_world.x + r_off.x, ankle_y, rh_world.z + r_off.z);
                ragdoll.balance.recovery_foot_captured = true;
            }
            recovery::update_recovering_pose(
                ragdoll,
                bodies,
                joints,
                foot_contacts,
                foot_ground_y,
                total_mass,
                gravity_mag,
                s_h,
                m_ratio,
                h_ratio,
                mu,
                damp_scale,
                com_pos,
                com_vel_xz,
                ragdoll.balance.recovery_foot_l,
                ragdoll.balance.recovery_foot_r,
                dt,
            );
        }
        BehaviorState::Passive | BehaviorState::Unconscious => {}
    }

    // Gentle upright torso torque while treading water (when floating or fallen into water)
    if treading_water
        && (grounded_count == 0
            || !matches!(
                next_state,
                BehaviorState::Balanced | BehaviorState::Stumbling
            ))
        && next_state != BehaviorState::Recovering
    {
        apply_pitched_upright_pd(
            &mut bodies[pelvis_idx],
            Vec3::Y,
            95.0 * m_ratio * h_ratio * mu,
            12.0 * damp_scale,
            55.0 * m_ratio * h_ratio * mu,
            dt,
        );
        apply_pitched_upright_pd(
            &mut bodies[chest_idx],
            Vec3::Y,
            80.0 * m_ratio * h_ratio * mu,
            10.0 * damp_scale,
            45.0 * m_ratio * h_ratio * mu,
            dt,
        );
    }

    // 8. Animation-to-physics blending: slerp active motor targets toward external pose if set
    if let Some((ext_targets, weight)) = ragdoll.external_pose {
        let w = weight.clamp(0.0, 1.0);
        if w > 0.0 {
            for (i, &j_idx) in ragdoll.joint_indices.iter().enumerate() {
                let j = &mut joints[j_idx];
                let frame_adjusted =
                    (j.frame_parent.conjugate() * ext_targets[i] * j.frame_child).normalize();
                j.motor_target = j
                    .motor_target
                    .normalize()
                    .slerp(frame_adjusted, w)
                    .normalize();
            }
        }
    }
}

#[inline]
pub(super) fn set_target(
    ragdoll: &RagdollInstance,
    joints: &mut [Joint],
    joint_id: JointId,
    target: Quat,
) {
    let j_idx = ragdoll.joint_indices[joint_id as usize];
    let j = &mut joints[j_idx];
    j.motor_target = (j.frame_parent.conjugate() * target * j.frame_child).normalize();
}

/// Adds a vertical support acceleration to the pelvis and chest, scaled so the whole-body CoM
/// receives `accel_y`. Keeping the support off the limbs and feet leaves the feet as the loaded
/// ground-contact anchor, and splitting it across the two heaviest torso bones stops the hips
/// from being yanked ahead of the rest of the skeleton.
fn apply_body_support_accel(
    ragdoll: &RagdollInstance,
    bodies: &mut [RigidBody],
    body_mass: f32,
    accel_y: f32,
    dt: f32,
) {
    if accel_y <= 0.0 || body_mass <= 1e-6 {
        return;
    }
    let mut supported_mass = 0.0;
    for &idx in &ragdoll.body_indices {
        let b = &bodies[idx];
        if is_supported_bone(b.bone_id) && b.inv_mass > 0.0 && !b.is_sleeping {
            supported_mass += b.mass;
        }
    }
    if supported_mass <= 1e-6 {
        return;
    }
    let dv = accel_y * (body_mass / supported_mass) * dt;
    for &idx in &ragdoll.body_indices {
        let b = &mut bodies[idx];
        if b.inv_mass == 0.0 || b.is_sleeping || !is_supported_bone(b.bone_id) {
            continue;
        }
        b.linear_velocity.y += dv;
    }
}

#[inline]
fn is_supported_bone(bone_id: Option<u8>) -> bool {
    matches!(
        bone_id.and_then(BoneId::from_u8),
        Some(BoneId::Pelvis | BoneId::Chest)
    )
}

/// Feed-forward gravity compensation for the neck/head chain. The vestibular PD gains are
/// intentionally soft (so the head can flop when unconscious), which otherwise lets the chin
/// sag onto the chest in idle. This applies the gravity torque the springs would have to carry.
fn apply_head_gravity_compensation(
    ragdoll: &RagdollInstance,
    bodies: &mut [RigidBody],
    joints: &[Joint],
    gravity_mag: f32,
    dt: f32,
) {
    let g = Vec3::new(0.0, -gravity_mag, 0.0);
    let head_idx = ragdoll.body_indices[BoneId::Head as usize];
    let neck_idx = ragdoll.body_indices[BoneId::Neck as usize];

    let neck_j = &joints[ragdoll.joint_indices[JointId::Neck as usize]];
    let neck_anchor = bodies[neck_j.parent].world_point(neck_j.anchor_parent);
    let mut tau_neck = -((bodies[neck_idx].position - neck_anchor)
        .cross(bodies[neck_idx].mass * g)
        + (bodies[head_idx].position - neck_anchor).cross(bodies[head_idx].mass * g));
    // Gravity torque is horizontal; dropping any Y term avoids injecting yaw into the stance.
    tau_neck.y = 0.0;

    let head_j = &joints[ragdoll.joint_indices[JointId::Head as usize]];
    let head_anchor = bodies[head_j.parent].world_point(head_j.anchor_parent);
    let mut tau_head =
        -(bodies[head_idx].position - head_anchor).cross(bodies[head_idx].mass * g);
    tau_head.y = 0.0;

    add_angular_impulse_pair(bodies, neck_j.parent, neck_j.child, tau_neck * (0.5 * dt));
    add_angular_impulse_pair(bodies, head_j.parent, head_j.child, tau_head * (0.5 * dt));
}

#[inline]
fn add_angular_impulse_pair(
    bodies: &mut [RigidBody],
    parent: usize,
    child: usize,
    impulse: Vec3,
) {
    if impulse.length_squared() < 1e-12 {
        return;
    }
    let dw_child = bodies[child].inv_inertia_world_mul(impulse);
    bodies[child].angular_velocity += dw_child;
    let dw_parent = bodies[parent].inv_inertia_world_mul(-impulse);
    bodies[parent].angular_velocity += dw_parent;
}

fn assign_nominal_gains(
    ragdoll: &RagdollInstance,
    joints: &mut [Joint],
    grav_scale: f32,
    damp_scale: f32,
) {
    let mut set_gain = |jid: JointId, k: f32, d: f32, max_t: f32| {
        let j = &mut joints[ragdoll.joint_indices[jid as usize]];
        j.motor_stiffness = k * grav_scale;
        j.motor_damping = d * damp_scale;
        j.max_torque = max_t * grav_scale;
    };

    // Spine & Head
    set_gain(JointId::LowerSpine, 260.0, 14.0, 220.0);
    set_gain(JointId::ChestSpine, 240.0, 13.0, 200.0);
    set_gain(JointId::Neck, 35.0, 2.5, 30.0);
    set_gain(JointId::Head, 35.0, 2.5, 30.0);

    // Arms
    set_gain(JointId::LeftShoulder, 48.0, 0.60, 55.0);
    set_gain(JointId::RightShoulder, 48.0, 0.60, 55.0);
    set_gain(JointId::LeftElbow, 32.0, 0.90, 35.0);
    set_gain(JointId::RightElbow, 32.0, 0.90, 35.0);
    set_gain(JointId::LeftWrist, 8.0, 0.10, 10.0);
    set_gain(JointId::RightWrist, 8.0, 0.10, 10.0);

    // Legs (strongest)
    set_gain(JointId::LeftHip, 280.0, 6.0, 260.0);
    set_gain(JointId::RightHip, 280.0, 6.0, 260.0);
    set_gain(JointId::LeftKnee, 220.0, 7.0, 200.0);
    set_gain(JointId::RightKnee, 220.0, 7.0, 200.0);
    set_gain(JointId::LeftAnkle, 110.0, 1.05, 110.0);
    set_gain(JointId::RightAnkle, 110.0, 1.05, 110.0);
}

pub(super) fn apply_pitched_upright_pd(
    body: &mut RigidBody,
    target_up: Vec3,
    stiffness: f32,
    damping: f32,
    max_torque: f32,
    dt: f32,
) {
    if body.inv_mass == 0.0 || stiffness <= 0.0 || max_torque <= 0.0 {
        return;
    }

    let current_up = (body.orientation * Vec3::Y).normalize_or_zero();
    let target_up_n = target_up.normalize_or_zero();
    if current_up.length_squared() < 1e-6 || target_up_n.length_squared() < 1e-6 {
        return;
    }

    let mut q_err = Quat::from_rotation_arc(current_up, target_up_n);
    if q_err.w < 0.0 {
        q_err = -q_err;
    }

    let angle = 2.0 * q_err.w.clamp(-1.0, 1.0).acos();
    let err_vec = if angle > 1e-5 {
        Vec3::new(q_err.x, q_err.y, q_err.z).normalize_or_zero() * angle
    } else {
        Vec3::ZERO
    };

    // Correct tilt perpendicular to target_up so yaw/spin around target axis turns freely
    let err_perp = err_vec - target_up_n * err_vec.dot(target_up_n);
    let omega_perp = body.angular_velocity - target_up_n * body.angular_velocity.dot(target_up_n);
    let raw_tau = err_perp * stiffness - omega_perp * damping;
    let raw_mag = raw_tau.length();
    if raw_mag < 1e-9 {
        return;
    }

    let dir = raw_tau / raw_mag;
    let w_ang = body.generalized_angular_inv_mass(dir);
    if w_ang < 1e-12 {
        return;
    }
    let denom = 1.0 + w_ang * dt * (damping + dt * stiffness);
    let mut tau_mag = (raw_mag / denom).min(max_torque);
    let delta_omega = tau_mag * dt * w_ang;
    if delta_omega > 2.0 {
        tau_mag = 2.0 / (dt * w_ang);
    }

    let impulse = dir * (tau_mag * dt);
    let dw = body.inv_inertia_world_mul(impulse);
    body.angular_velocity += dw;
}

/// Horizontal XZ distance from `com_pos` to the closest point in the active foot support
/// polygon (segment between both feet when doubly grounded, single foot when singly grounded,
/// or midpoint when airborne).
fn support_polygon_dist_xz(
    com_pos: Vec3,
    lf_pos: Vec3,
    rf_pos: Vec3,
    foot_contacts: (bool, bool),
) -> f32 {
    let c = Vec3::new(com_pos.x, 0.0, com_pos.z);
    let l = Vec3::new(lf_pos.x, 0.0, lf_pos.z);
    let r = Vec3::new(rf_pos.x, 0.0, rf_pos.z);
    match foot_contacts {
        (true, true) => {
            let seg = r - l;
            let len_sq = seg.length_squared();
            let closest = if len_sq > 1e-6 {
                l + seg * ((c - l).dot(seg) / len_sq).clamp(0.0, 1.0)
            } else {
                l
            };
            (c - closest).length()
        }
        (true, false) => (c - l).length(),
        (false, true) => (c - r).length(),
        (false, false) => (c - 0.5 * (l + r)).length(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_polygon_dist_xz_measures_segment_and_single_foot() {
        let lf = Vec3::new(-0.15, 0.0, 0.0);
        let rf = Vec3::new(0.15, 0.0, 0.0);

        // Between feet -> zero distance when doubly grounded
        let d_mid = support_polygon_dist_xz(Vec3::new(0.05, 1.0, 0.0), lf, rf, (true, true));
        assert!(d_mid < 1e-5);

        // Forward outside segment -> distance along Z
        let d_fwd = support_polygon_dist_xz(Vec3::new(0.0, 1.0, 0.40), lf, rf, (true, true));
        assert!((d_fwd - 0.40).abs() < 1e-5);

        // Single foot grounded -> distance to that foot only
        let d_left = support_polygon_dist_xz(Vec3::new(0.15, 1.0, 0.0), lf, rf, (true, false));
        assert!((d_left - 0.30).abs() < 1e-5);
    }
}
