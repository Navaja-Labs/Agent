//! Conservative memory estimator for full-parameter NVB training.
//! Estimates FP32 weights, gradients, AdamW first/second moments and saved
//! activations. It performs no allocations and never probes or consumes RAM.
const std = @import("std");
const config_mod = @import("config");

pub const Plan = struct {
    parameter_count: u64,
    weight_bytes: u64,
    gradient_bytes: u64,
    optimizer_bytes: u64,
    activation_bytes: u64,
    total_bytes: u64,

    pub fn fits(self: Plan, budget_bytes: u64) bool {
        return self.total_bytes <= budget_bytes;
    }
};

/// Estimate a training step using FP32 parameters/gradients/AdamW moments.
/// Activation estimate deliberately over-allocates for per-layer saved values.
/// sequence_length and batch_size must be nonzero and within model context.
pub fn estimate(config: config_mod.ModelConfig, sequence_length: usize, batch_size: usize) !Plan {
    try config.validate();
    if (sequence_length == 0 or batch_size == 0 or sequence_length > @as(usize, config.context_length))
        return error.InvalidTrainingShape;

    const params = try config.parameterCount();
    const weight_bytes = try std.math.mul(u64, params, @sizeOf(f32));
    const gradient_bytes = weight_bytes;
    // AdamW keeps two FP32 moment arrays for every trainable parameter.
    const optimizer_bytes = try std.math.mul(u64, weight_bytes, 2);

    const tokens = try std.math.mul(u64, @intCast(sequence_length), @intCast(batch_size));
    const hidden = @as(u64, config.hidden_size);
    const intermediate = @as(u64, config.intermediate_size);
    const layers = @as(u64, config.layer_count);
    const heads_width = try std.math.mul(u64, @as(u64, config.attention_heads), @as(u64, config.headDimension()));
    const kv_width = try std.math.mul(u64, @as(u64, config.key_value_heads), @as(u64, config.headDimension()));

    // Per token/layer: residual streams + normalized streams + Q/K/V +
    // attention output + SwiGLU gate/up/activation + conservative backward
    // scratch. This is a planning bound, not an exact allocator trace.
    var per_layer_values = try std.math.mul(u64, hidden, 8);
    per_layer_values = try std.math.add(u64, per_layer_values, heads_width);
    per_layer_values = try std.math.add(u64, per_layer_values, try std.math.mul(u64, kv_width, 2));
    per_layer_values = try std.math.add(u64, per_layer_values, try std.math.mul(u64, intermediate, 5));
    const activation_elements = try std.math.mul(u64, tokens, try std.math.mul(u64, layers, per_layer_values));
    const activation_bytes = try std.math.mul(u64, activation_elements, @sizeOf(f32));
    var total = try std.math.add(u64, weight_bytes, gradient_bytes);
    total = try std.math.add(u64, total, optimizer_bytes);
    total = try std.math.add(u64, total, activation_bytes);

    return .{
        .parameter_count = params,
        .weight_bytes = weight_bytes,
        .gradient_bytes = gradient_bytes,
        .optimizer_bytes = optimizer_bytes,
        .activation_bytes = activation_bytes,
        .total_bytes = total,
    };
}

test "full NVB Nano FP32 training exceeds an 8 GiB budget" {
    const plan = try estimate(config_mod.nvb_nano_v1, 128, 1);
    try std.testing.expectEqual(@as(u64, 1_026_897_920), plan.parameter_count);
    // These thresholds use decimal GB, not binary GiB. The exact FP32
    // weight size is 4,107,591,680 bytes (~4.11 GB, ~3.82 GiB).
    try std.testing.expect(plan.weight_bytes > 4_000_000_000);
    // Two AdamW moment arrays total ~8.22 GB (~7.65 GiB).
    try std.testing.expect(plan.optimizer_bytes > 8_000_000_000);
    try std.testing.expect(!plan.fits(8 * 1024 * 1024 * 1024));
}

test "tiny training plan is measurable and fits a small budget" {
    const config = config_mod.ModelConfig{
        .vocab_size = 32,
        .hidden_size = 16,
        .intermediate_size = 32,
        .layer_count = 2,
        .attention_heads = 4,
        .key_value_heads = 2,
        .context_length = 16,
    };
    const plan = try estimate(config, 4, 2);
    try std.testing.expect(plan.total_bytes > plan.weight_bytes);
    try std.testing.expect(plan.fits(1024 * 1024));
}

test "training memory estimator rejects invalid sequences" {
    try std.testing.expectError(error.InvalidTrainingShape, estimate(config_mod.nvb_nano_v1, 0, 1));
    try std.testing.expectError(error.InvalidTrainingShape, estimate(config_mod.nvb_nano_v1, 2049, 1));
}
