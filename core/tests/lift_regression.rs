//! Regression guards for the "character levitates / hips lead the body" class of bugs.

use arsa_core::*;
use glam::Vec3;

fn foot_clearance(world: &ArsaWorld, id: usize) -> (f32, f32) {
    let r = &world.ragdolls[id];
    let hy = 0.035 * (r.profile.height_m / 1.78);
    let lf = &world.bodies[r.body_indices[BoneId::LeftFoot as usize]];
    let rf = &world.bodies[r.body_indices[BoneId::RightFoot as usize]];
    (lf.position.y - hy, rf.position.y - hy)
}

#[test]
fn standing_support_does_not_overshoot_standing_height() {
    let mut world = ArsaWorld::new();
    let id = world.spawn_ragdoll(Vec3::new(0.0, 0.02, 0.0));
    let pelvis_idx = world.ragdolls[id].body_indices[BoneId::Pelvis as usize];
    let standing = world.ragdolls[id].standing_pelvis_y;

    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }

    // Downward nudge: the support spring must not launch the body back up past standing.
    let p = world.bodies[pelvis_idx].position;
    world.apply_impulse_at_point(pelvis_idx, Vec3::new(0.0, -35.0, 0.0), p);

    let mut max_y = 0.0_f32;
    let mut min_y = f32::INFINITY;
    let mut max_clearance = 0.0_f32;
    for _ in 0..120 {
        world.step(1.0 / 60.0);
        let py = world.bodies[pelvis_idx].position.y;
        max_y = max_y.max(py);
        min_y = min_y.min(py);
        let (l, r) = foot_clearance(&world, id);
        max_clearance = max_clearance.max(l.max(r));
    }

    assert!(
        max_y <= standing * 1.03,
        "support overshot standing height: max_y={max_y:.3}, standing={standing:.3}"
    );
    assert!(
        min_y >= standing * 0.85,
        "support let the body collapse: min_y={min_y:.3}, standing={standing:.3}"
    );
    assert!(
        max_clearance < 0.06,
        "feet left the ground during idle support: max_clearance={max_clearance:.3}"
    );
}

#[test]
fn get_up_rises_with_feet_planted_and_no_overshoot() {
    let mut world = ArsaWorld::new();
    let id = world.spawn_ragdoll(Vec3::new(0.0, 0.02, 0.0));
    let standing = world.ragdolls[id].standing_pelvis_y;
    let pelvis_idx = world.ragdolls[id].body_indices[BoneId::Pelvis as usize];

    for _ in 0..20 {
        world.step(1.0 / 60.0);
    }

    let chest_idx = world.ragdolls[id].body_indices[BoneId::Chest as usize];
    let chest_pos = world.bodies[chest_idx].position;
    world
        .apply_shove(
            chest_pos + Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(0.0, 0.0, -1.0),
            620.0,
        )
        .expect("shove should hit the chest");

    let mut saw_recovering = false;
    let mut max_recovering_y = 0.0_f32;
    let mut rise_frames = 0usize;
    let mut planted_frames = 0usize;

    for _ in 0..420 {
        world.step(1.0 / 60.0);
        if world.ragdolls[id].balance.state != BehaviorState::Recovering {
            continue;
        }
        saw_recovering = true;
        let py = world.bodies[pelvis_idx].position.y;
        max_recovering_y = max_recovering_y.max(py);
        if py > 0.35 * standing && py < 0.85 * standing {
            rise_frames += 1;
            let (l, r) = foot_clearance(&world, id);
            if l.min(r) < 0.08 {
                planted_frames += 1;
            }
        }
    }

    assert!(saw_recovering, "ragdoll never entered Recovering");
    assert!(
        max_recovering_y <= standing * 1.05,
        "get-up overshot standing height: max_y={max_recovering_y:.3}, standing={standing:.3}"
    );
    let final_y = world.bodies[pelvis_idx].position.y;
    assert!(
        final_y > 0.72 * standing,
        "ragdoll did not finish standing up: pelvis_y={final_y:.3}"
    );
    assert!(rise_frames > 0, "no rise frames sampled");
    assert!(
        planted_frames * 5 >= rise_frames * 4,
        "feet were airborne during the rise: {planted_frames}/{rise_frames} planted"
    );
}

#[test]
fn prone_get_up_rises_with_feet_planted_and_no_folded_knees() {
    let mut world = ArsaWorld::new();
    let id = world.spawn_ragdoll(Vec3::new(0.0, 0.02, 0.0));
    let standing = world.ragdolls[id].standing_pelvis_y;
    let pelvis_idx = world.ragdolls[id].body_indices[BoneId::Pelvis as usize];
    let lf_idx = world.ragdolls[id].body_indices[BoneId::LeftFoot as usize];
    let rf_idx = world.ragdolls[id].body_indices[BoneId::RightFoot as usize];
    let lk_idx = world.ragdolls[id].body_indices[BoneId::LeftShin as usize];
    let rk_idx = world.ragdolls[id].body_indices[BoneId::RightShin as usize];

    for _ in 0..20 {
        world.step(1.0 / 60.0);
    }

    // Shove from behind (-Z toward +Z) so the character falls face-down (prone).
    let chest_idx = world.ragdolls[id].body_indices[BoneId::Chest as usize];
    let chest_pos = world.bodies[chest_idx].position;
    world
        .apply_shove(
            chest_pos + Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 1.0),
            620.0,
        )
        .expect("shove should hit the chest");

    let mut saw_prone_strategy = false;
    let mut max_recovering_y = 0.0_f32;
    let mut rise_frames = 0usize;
    let mut planted_frames = 0usize;
    let mut upper_rise_frames = 0usize;
    let mut feet_below_knees_frames = 0usize;

    for _ in 0..480 {
        world.step(1.0 / 60.0);
        let rag = &world.ragdolls[id];
        if rag.balance.state != BehaviorState::Recovering {
            continue;
        }
        if rag.balance.recovery_strategy == RecoveryStrategy::PronePushUp {
            saw_prone_strategy = true;
        }
        let py = world.bodies[pelvis_idx].position.y;
        max_recovering_y = max_recovering_y.max(py);
        if py > 0.35 * standing && py < 0.85 * standing {
            rise_frames += 1;
            let (l, r) = foot_clearance(&world, id);
            let grounded = rag.balance.left_foot_grounded || rag.balance.right_foot_grounded;
            if l.min(r) < 0.08 || grounded {
                planted_frames += 1;
            }
        }
        if py > 0.45 * standing {
            upper_rise_frames += 1;
            let lf_y = world.bodies[lf_idx].position.y;
            let rf_y = world.bodies[rf_idx].position.y;
            let lk_y = world.bodies[lk_idx].position.y;
            let rk_y = world.bodies[rk_idx].position.y;
            if lf_y < lk_y || rf_y < rk_y {
                feet_below_knees_frames += 1;
            }
        }
    }

    assert!(
        saw_prone_strategy,
        "ragdoll never entered Recovering with PronePushUp"
    );
    assert!(
        max_recovering_y <= standing * 1.05,
        "prone get-up overshot standing height: max_y={max_recovering_y:.3}, standing={standing:.3}"
    );
    let final_y = world.bodies[pelvis_idx].position.y;
    assert!(
        final_y > 0.72 * standing,
        "ragdoll did not finish standing up from prone: pelvis_y={final_y:.3}"
    );
    assert!(rise_frames > 0, "no rise frames sampled");
    assert!(
        planted_frames * 5 >= rise_frames * 4,
        "feet were airborne during prone rise: {planted_frames}/{rise_frames} planted"
    );
    assert!(upper_rise_frames > 0, "no upper rise frames sampled");
    assert!(
        feet_below_knees_frames * 10 >= upper_rise_frames * 9,
        "feet were folded above shins/knees during upper rise: {feet_below_knees_frames}/{upper_rise_frames}"
    );
}

#[test]
fn excessive_lean_outside_support_triggers_fall() {
    let mut world = ArsaWorld::new();
    let id = world.spawn_ragdoll(Vec3::new(0.0, 0.02, 0.0));

    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }

    let chest_idx = world.ragdolls[id].body_indices[BoneId::Chest as usize];
    let chest_pos = world.bodies[chest_idx].position;
    world
        .apply_shove(
            chest_pos + Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 1.0),
            420.0,
        )
        .expect("shove should hit the chest");

    let mut saw_fall_or_downed = false;
    for _ in 0..180 {
        world.step(1.0 / 60.0);
        let rag = &world.ragdolls[id];
        if matches!(
            rag.balance.state,
            BehaviorState::Falling | BehaviorState::Downed
        ) {
            saw_fall_or_downed = true;
            break;
        }
        let com = rag.balance.com_pos;
        let lf = world.bodies[rag.body_indices[BoneId::LeftFoot as usize]].position;
        let rf = world.bodies[rag.body_indices[BoneId::RightFoot as usize]].position;
        let c_xz = Vec3::new(com.x, 0.0, com.z);
        let l_xz = Vec3::new(lf.x, 0.0, lf.z);
        let r_xz = Vec3::new(rf.x, 0.0, rf.z);
        let dist = match (
            rag.balance.left_foot_grounded,
            rag.balance.right_foot_grounded,
        ) {
            (true, true) => {
                let seg = r_xz - l_xz;
                let len_sq = seg.length_squared();
                let closest = if len_sq > 1e-6 {
                    l_xz + seg * ((c_xz - l_xz).dot(seg) / len_sq).clamp(0.0, 1.0)
                } else {
                    l_xz
                };
                (c_xz - closest).length()
            }
            (true, false) => (c_xz - l_xz).length(),
            (false, true) => (c_xz - r_xz).length(),
            (false, false) => 0.0,
        };
        let lean_tan = dist / com.y.max(0.25);
        assert!(
            lean_tan <= 0.68,
            "ragdoll stayed in {:?} with unrealistic lean_tan={lean_tan:.3} (dist={dist:.3}, com_y={:.3})",
            rag.balance.state,
            com.y
        );
    }

    assert!(
        saw_fall_or_downed,
        "ragdoll never transitioned to Falling/Downed after strong shove"
    );
}
