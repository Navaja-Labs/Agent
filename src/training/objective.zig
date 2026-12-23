//! Stable causal-LM objective and tied output-head gradients.
//! This is the first trainable slice; it does not claim full Transformer
//! backpropagation. Gradients cover the output projection and its input vector.
const std = @import("std");
const adamw_mod = @import("adamw.zig");

pub const Gradients = struct {
    allocator: std.mem.Allocator,
    loss: f32,
    weight: []f32,
    hidden: []f32,

    pub fn deinit(self: *Gradients) void {
        self.allocator.free(self.weight);
        self.allocator.free(self.hidden);
        self.weight = &.{};
        self.hidden = &.{};
    }
};

pub const StepResult = struct {
    loss: f32,
    gradient_norm: f32,
};

/// Computes logits = W * hidden, stable softmax cross-entropy, and exact
/// derivatives dLoss/dW and dLoss/dHidden. W is row-major [vocab, hidden].
pub fn compute(
    allocator: std.mem.Allocator,
    weights: []const f32,
    vocabulary_size: usize,
    hidden: []const f32,
    target_token: usize,
) !Gradients {
    if (vocabulary_size == 0 or hidden.len == 0) return error.InvalidShape;
    if (target_token >= vocabulary_size) return error.TargetOutOfRange;
    const expected = try std.math.mul(usize, vocabulary_size, hidden.len);
    if (weights.len != expected) return error.ShapeMismatch;

    var logits = try allocator.alloc(f32, vocabulary_size);
    defer allocator.free(logits);
    var maximum: f32 = -std.math.inf(f32);
    for (0..vocabulary_size) |token| {
        var sum: f64 = 0;
        const row = weights[token * hidden.len ..][0..hidden.len];
        for (row, hidden) |weight, activation| {
            if (!std.math.isFinite(weight) or !std.math.isFinite(activation))
                return error.NonFiniteTrainingValue;
            sum += @as(f64, weight) * @as(f64, activation);
        }
        logits[token] = @floatCast(sum);
        if (!std.math.isFinite(logits[token])) return error.NonFiniteTrainingValue;
        maximum = @max(maximum, logits[token]);
    }

    var exponential_sum: f64 = 0;
    for (logits) |logit| exponential_sum += @exp(@as(f64, logit - maximum));
    if (!(exponential_sum > 0) or !std.math.isFinite(exponential_sum))
        return error.InvalidDistribution;

    const loss64 = @as(f64, maximum) + @log(exponential_sum) - @as(f64, logits[target_token]);
    const loss: f32 = @floatCast(loss64);
    if (!std.math.isFinite(loss)) return error.NonFiniteTrainingValue;

    const weight_gradient = try allocator.alloc(f32, expected);
    errdefer allocator.free(weight_gradient);
    const hidden_gradient = try allocator.alloc(f32, hidden.len);
    errdefer allocator.free(hidden_gradient);
    @memset(hidden_gradient, 0);

    for (0..vocabulary_size) |token| {
        const probability = @as(f32, @floatCast(
            @exp(@as(f64, logits[token] - maximum)) / exponential_sum,
        ));
        const d_logit = probability - @as(f32, @floatFromInt(@intFromBool(token == target_token)));
        const offset = token * hidden.len;
        for (0..hidden.len) |column| {
            weight_gradient[offset + column] = d_logit * hidden[column];
            hidden_gradient[column] += d_logit * weights[offset + column];
        }
    }

    for (hidden_gradient) |value| {
        if (!std.math.isFinite(value)) return error.NonFiniteTrainingValue;
    }
    return .{
        .allocator = allocator,
        .loss = loss,
        .weight = weight_gradient,
        .hidden = hidden_gradient,
    };
}

/// Performs one AdamW step on the output projection. The caller supplies the
/// final hidden activation from the Transformer and owns the model weights.
pub fn trainOutputHead(
    allocator: std.mem.Allocator,
    weights: []f32,
    vocabulary_size: usize,
    hidden: []const f32,
    target_token: usize,
    optimizer: *adamw_mod.AdamW,
) !StepResult {
    var gradients = try compute(allocator, weights, vocabulary_size, hidden, target_token);
    defer gradients.deinit();
    const norm = try optimizer.update(weights, gradients.weight);
    return .{ .loss = gradients.loss, .gradient_norm = norm };
}

test "cross entropy and output-head gradients are finite and correctly shaped" {
    const weights = [_]f32{ 0.2, -0.1, -0.3, 0.4, 0.1, 0.2 };
    const hidden = [_]f32{ 1.0, 0.5 };
    var gradients = try compute(std.testing.allocator, &weights, 3, &hidden, 1);
    defer gradients.deinit();
    try std.testing.expect(std.math.isFinite(gradients.loss));
    try std.testing.expectEqual(@as(usize, 6), gradients.weight.len);
    try std.testing.expectEqual(@as(usize, 2), gradients.hidden.len);
    try std.testing.expect(gradients.weight[2] < 0);
    try std.testing.expect(gradients.weight[4] > 0);
}

test "output-head AdamW step changes weights and reduces target logit error direction" {
    var weights = [_]f32{ 0.2, 0.0, -0.2, 0.0, 0.0, 0.0 };
    const hidden = [_]f32{ 1.0, 0.0 };
    var optimizer = try adamw_mod.AdamW.init(std.testing.allocator, weights.len, .{
        .learning_rate = 0.05,
        .weight_decay = 0,
        .max_gradient_norm = 0,
    });
    defer optimizer.deinit();
    const before = try compute(std.testing.allocator, &weights, 3, &hidden, 1);
    const initial_loss = before.loss;
    var owned_before = before;
    owned_before.deinit();
    const result = try trainOutputHead(std.testing.allocator, &weights, 3, &hidden, 1, &optimizer);
    try std.testing.expect(result.loss > 0);
    const after = try compute(std.testing.allocator, &weights, 3, &hidden, 1);
    defer {
        var owned_after = after;
        owned_after.deinit();
    }
    try std.testing.expect(after.loss < initial_loss);
    try std.testing.expectEqual(@as(u64, 1), optimizer.step_count);
}

test "objective rejects invalid targets, shapes, and non-finite values" {
    const weights = [_]f32{ 1, 2 };
    const hidden = [_]f32{ 1, 1 };
    try std.testing.expectError(error.TargetOutOfRange, compute(std.testing.allocator, &weights, 1, &hidden, 1));
    try std.testing.expectError(error.ShapeMismatch, compute(std.testing.allocator, &weights, 2, &hidden, 0));
    const bad = [_]f32{ std.math.nan(f32), 0 };
    try std.testing.expectError(error.NonFiniteTrainingValue, compute(std.testing.allocator, &bad, 1, &hidden, 0));
}

/// One optimizer step over a small batch of final hidden states and next-token
/// targets. Gradients are averaged before AdamW. This trains only the output
/// matrix; upstream Transformer activations are treated as supplied constants.
pub fn trainOutputBatch(
    allocator: std.mem.Allocator,
    weights: []f32,
    vocabulary_size: usize,
    hidden_size: usize,
    hidden_batch: []const f32,
    targets: []const usize,
    optimizer: *adamw_mod.AdamW,
) !StepResult {
    if (targets.len == 0 or hidden_size == 0 or
        hidden_batch.len != targets.len * hidden_size)
        return error.InvalidBatchShape;
    const gradient_count = try std.math.mul(usize, vocabulary_size, hidden_size);
    const accumulated = try allocator.alloc(f32, gradient_count);
    defer allocator.free(accumulated);
    @memset(accumulated, 0);
    const one_hidden = try allocator.alloc(f32, hidden_size);
    defer allocator.free(one_hidden);
    var total_loss: f64 = 0;

    for (targets, 0..) |target, sample| {
        @memcpy(one_hidden, hidden_batch[sample * hidden_size ..][0..hidden_size]);
        var gradients = try compute(allocator, weights, vocabulary_size, one_hidden, target);
        defer gradients.deinit();
        total_loss += gradients.loss;
        for (accumulated, gradients.weight) |*dst, value| dst.* += value;
    }
    const inverse_batch = 1.0 / @as(f32, @floatFromInt(targets.len));
    for (accumulated) |*value| value.* *= inverse_batch;
    const norm = try optimizer.update(weights, accumulated);
    return .{
        .loss = @floatCast(total_loss / @as(f64, @floatFromInt(targets.len))),
        .gradient_norm = norm,
    };
}

test "small output batch averages loss and performs one optimizer update" {
    var weights = [_]f32{ 0.2, 0.0, -0.2, 0.0, 0.0, 0.0 };
    const hidden_batch = [_]f32{ 1, 0, 0, 1 };
    const targets = [_]usize{ 1, 2 };
    var optimizer = try adamw_mod.AdamW.init(std.testing.allocator, weights.len, .{
        .learning_rate = 0.03,
        .weight_decay = 0,
        .max_gradient_norm = 0,
    });
    defer optimizer.deinit();
    const result = try trainOutputBatch(
        std.testing.allocator, &weights, 3, 2, &hidden_batch, &targets, &optimizer,
    );
    try std.testing.expect(std.math.isFinite(result.loss));
    try std.testing.expectEqual(@as(u64, 1), optimizer.step_count);
}
