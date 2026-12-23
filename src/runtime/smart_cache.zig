//! NVB SmartCache Scheduler
//! Cache-aware planning only: the CPU controls the actual L1/L2/L3 contents.
//! This module never flushes, pins, or attempts to reserve hardware cache lines.

const std = @import("std");

pub const CacheInfo = struct {
    l1_data_bytes: usize = 32 * 1024,
    l2_bytes: usize = 256 * 1024,
    l3_bytes: usize = 8 * 1024 * 1024,
    logical_cores: usize = 1,
    detected: bool = false,

    pub fn conservativeFallback() CacheInfo { return .{}; }
};

pub const Plan = struct {
    l1_tile_bytes: usize,
    l2_working_set_bytes: usize,
    l3_reuse_budget_bytes: usize,
    logical_cores: usize,
    used_fallback: bool,
};

fn nonZero(value: usize, fallback: usize) usize { return if (value == 0) fallback else value; }

/// Builds conservative working-set targets from cache topology.
/// element_bytes is the size of one element in the operation being planned.
pub fn makePlan(info: CacheInfo, element_bytes: usize) Plan {
    const element_size = nonZero(element_bytes, 4);
    const l1 = nonZero(info.l1_data_bytes, 32 * 1024);
    const l2 = nonZero(info.l2_bytes, 256 * 1024);
    const l3 = nonZero(info.l3_bytes, 4 * 1024 * 1024);
    const l1_target = @max(element_size, (l1 / 2) / element_size * element_size);
    const l2_target = @max(element_size, (l2 / 4) / element_size * element_size);
    const l3_target = @max(element_size, (l3 / 8) / element_size * element_size);
    return .{ .l1_tile_bytes = l1_target, .l2_working_set_bytes = l2_target,
        .l3_reuse_budget_bytes = l3_target, .logical_cores = @max(info.logical_cores, 1),
        .used_fallback = !info.detected };
}

/// RAM working-set policy, not a claim that data fits in hardware cache.
pub fn temporaryBudgetBytes(plan: Plan, requested_bytes: usize) usize {
    return @min(requested_bytes, @max(plan.l3_reuse_budget_bytes, plan.l2_working_set_bytes));
}

test "fallback plan is conservative and usable" {
    const plan = makePlan(CacheInfo.conservativeFallback(), 2);
    try std.testing.expect(plan.used_fallback);
    try std.testing.expect(plan.l1_tile_bytes > 0);
    try std.testing.expect(plan.l2_working_set_bytes > plan.l1_tile_bytes);
    try std.testing.expectEqual(@as(usize, 1), plan.logical_cores);
}

test "detected topology produces aligned tile targets" {
    const plan = makePlan(.{ .l1_data_bytes = 32 * 1024, .l2_bytes = 256 * 1024,
        .l3_bytes = 8 * 1024 * 1024, .logical_cores = 8, .detected = true }, 4);
    try std.testing.expect(!plan.used_fallback);
    try std.testing.expectEqual(@as(usize, 16 * 1024), plan.l1_tile_bytes);
    try std.testing.expectEqual(@as(usize, 64 * 1024), plan.l2_working_set_bytes);
    try std.testing.expectEqual(@as(usize, 8), plan.logical_cores);
}

test "temporary budget never exceeds requested memory" {
    const plan = makePlan(CacheInfo.conservativeFallback(), 4);
    try std.testing.expectEqual(@as(usize, 1024), temporaryBudgetBytes(plan, 1024));
}
