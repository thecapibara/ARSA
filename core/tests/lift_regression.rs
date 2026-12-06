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
