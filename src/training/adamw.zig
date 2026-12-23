//! AdamW optimizer for training NVB models from random initialization.
//! Operates on flat parameter/gradient slices; model-specific backpropagation
//! supplies gradients. No external dependencies.
const std = @import("std");

pub const Config = struct {
    learning_rate: f32 = 0.0003,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    epsilon: f32 = 0.00000001,
    weight_decay: f32 = 0.01,
    max_gradient_norm: f32 = 1.0,

    pub fn validate(self: Config) !void {
        if (!(self.learning_rate > 0) or !std.math.isFinite(self.learning_rate) or
            !(self.epsilon > 0) or !std.math.isFinite(self.epsilon) or
            self.beta1 < 0 or self.beta1 >= 1 or !std.math.isFinite(self.beta1) or
            self.beta2 < 0 or self.beta2 >= 1 or !std.math.isFinite(self.beta2) or
            self.weight_decay < 0 or !std.math.isFinite(self.weight_decay) or
            self.max_gradient_norm < 0 or !std.math.isFinite(self.max_gradient_norm))
            return error.InvalidOptimizerConfig;
    }
};

pub const AdamW = struct {
    allocator: std.mem.Allocator,
    config: Config,
    first_moment: []f32,
    second_moment: []f32,
    step_count: u64 = 0,
    beta1_power: f32 = 1,
    beta2_power: f32 = 1,

    pub fn init(allocator: std.mem.Allocator, parameter_count: usize, config: Config) !AdamW {
        try config.validate();
        if (parameter_count == 0) return error.EmptyParameterSet;
        const first = try allocator.alloc(f32, parameter_count);
        errdefer allocator.free(first);
        const second = try allocator.alloc(f32, parameter_count);
        errdefer allocator.free(second);
        @memset(first, 0);
        @memset(second, 0);
        return .{
            .allocator = allocator,
            .config = config,
            .first_moment = first,
            .second_moment = second,
        };
    }

    pub fn deinit(self: *AdamW) void {
        self.allocator.free(self.first_moment);
        self.allocator.free(self.second_moment);
        self.first_moment = &.{};
        self.second_moment = &.{};
    }

    /// Applies one AdamW update and returns the pre-clipping global gradient norm.
    /// Parameters are changed only after every input gradient has been validated.
    pub fn update(self: *AdamW, parameters: []f32, gradients: []const f32) !f32 {
        if (parameters.len != self.first_moment.len or gradients.len != parameters.len)
            return error.ParameterCountMismatch;

        var norm_squared: f64 = 0;
        for (parameters, gradients) |parameter, gradient| {
            if (!std.math.isFinite(parameter) or !std.math.isFinite(gradient))
                return error.NonFiniteTrainingValue;
            const g: f64 = gradient;
            norm_squared += g * g;
        }
        const norm: f32 = @floatCast(@sqrt(norm_squared));
        if (!std.math.isFinite(norm)) return error.NonFiniteTrainingValue;

        const clip_scale: f32 = if (self.config.max_gradient_norm > 0 and norm > self.config.max_gradient_norm)
            self.config.max_gradient_norm / norm
        else
            1.0;

        self.step_count = try std.math.add(u64, self.step_count, 1);
        self.beta1_power *= self.config.beta1;
        self.beta2_power *= self.config.beta2;
        const correction1 = 1.0 - self.beta1_power;
        const correction2 = 1.0 - self.beta2_power;

        for (parameters, gradients, self.first_moment, self.second_moment) |*parameter, raw_gradient, *m, *v| {
            const gradient = raw_gradient * clip_scale;
            m.* = self.config.beta1 * m.* + (1.0 - self.config.beta1) * gradient;
            v.* = self.config.beta2 * v.* + (1.0 - self.config.beta2) * gradient * gradient;
            const m_hat = m.* / correction1;
            const v_hat = v.* / correction2;
            const adaptive = m_hat / (@sqrt(v_hat) + self.config.epsilon);
            const decay = self.config.weight_decay * parameter.*;
            parameter.* -= self.config.learning_rate * (adaptive + decay);
        }
        return norm;
    }
};

test "AdamW moves parameters against the gradient" {
    var parameters = [_]f32{ 1.0, -1.0 };
    const gradients = [_]f32{ 0.5, -0.5 };
    var optimizer = try AdamW.init(std.testing.allocator, parameters.len, .{
        .learning_rate = 0.01,
        .weight_decay = 0,
        .max_gradient_norm = 0,
    });
    defer optimizer.deinit();

    const norm = try optimizer.update(&parameters, &gradients);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7071067), norm, 0.0001);
    try std.testing.expect(parameters[0] < 1.0);
    try std.testing.expect(parameters[1] > -1.0);
    try std.testing.expectEqual(@as(u64, 1), optimizer.step_count);
}

test "AdamW clips global gradient norm" {
    var parameters = [_]f32{ 0, 0 };
    const gradients = [_]f32{ 3, 4 };
    var optimizer = try AdamW.init(std.testing.allocator, 2, .{
        .learning_rate = 0.1,
        .weight_decay = 0,
        .max_gradient_norm = 1,
    });
    defer optimizer.deinit();

    const norm = try optimizer.update(&parameters, &gradients);
    try std.testing.expectApproxEqAbs(@as(f32, 5), norm, 0.0001);
    try std.testing.expect(parameters[0] < 0);
    try std.testing.expect(parameters[1] < 0);
}

test "AdamW rejects non-finite gradients without changing parameters" {
    var parameters = [_]f32{ 1, 2 };
    const gradients = [_]f32{ 0.1, std.math.nan(f32) };
    var optimizer = try AdamW.init(std.testing.allocator, 2, .{});
    defer optimizer.deinit();

    try std.testing.expectError(error.NonFiniteTrainingValue, optimizer.update(&parameters, &gradients));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2 }, &parameters);
    try std.testing.expectEqual(@as(u64, 0), optimizer.step_count);
}

test "AdamW validates configuration and tensor sizes" {
    try std.testing.expectError(error.InvalidOptimizerConfig, AdamW.init(std.testing.allocator, 2, .{ .learning_rate = 0 }));
    var optimizer = try AdamW.init(std.testing.allocator, 2, .{});
    defer optimizer.deinit();
    var parameters = [_]f32{ 1 };
    try std.testing.expectError(error.ParameterCountMismatch, optimizer.update(&parameters, &parameters));
}
