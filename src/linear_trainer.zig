const std = @import("std");

pub const Sample = struct {
    input: f32,
    target: f32,
};

pub const Config = struct {
    epochs: usize = 500,
    learning_rate: f32 = 0.01,
    seed: u64 = 42,
};

pub const Report = struct {
    initial_loss: f32,
    final_loss: f32,
    epochs_completed: usize,
};

pub const TrainError = error{
    EmptyDataset,
    InvalidEpochCount,
    InvalidLearningRate,
    NonFiniteSample,
    NonFiniteTrainingState,
};

/// A deliberately small first training target: y = weight*x + bias.
/// This proves initialization, loss calculation, gradient computation and SGD
/// without external libraries or network access. It is not an LLM.
pub const LinearModel = struct {
    weight: f32,
    bias: f32,

    pub fn init(seed: u64) LinearModel {
        var state = seed;
        return .{
            .weight = seededValue(&state),
            .bias = seededValue(&state),
        };
    }

    fn seededValue(state: *u64) f32 {
        state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
        const fraction: f32 = @as(f32, @floatFromInt(state.* >> 40)) / 16777215.0;
        return (fraction - 0.5) * 0.02;
    }

    pub fn predict(self: *const LinearModel, input: f32) f32 {
        return self.weight * input + self.bias;
    }

    pub fn loss(self: *const LinearModel, samples: []const Sample) TrainError!f32 {
        if (samples.len == 0) return TrainError.EmptyDataset;
        var total: f32 = 0;
        for (samples) |sample| {
            if (!std.math.isFinite(sample.input) or !std.math.isFinite(sample.target))
                return TrainError.NonFiniteSample;
            const difference = self.predict(sample.input) - sample.target;
            total += difference * difference;
        }
        return total / @as(f32, @floatFromInt(samples.len));
    }

    /// Full-batch mean-squared-error SGD. All data is supplied by the caller,
    /// so datasets can be loaded from local files by a future data pipeline.
    pub fn train(
        self: *LinearModel,
        samples: []const Sample,
        config: Config,
    ) (TrainError || error{NonFiniteTrainingState})!Report {
        if (samples.len == 0) return TrainError.EmptyDataset;
        if (config.epochs == 0) return TrainError.InvalidEpochCount;
        if (!std.math.isFinite(config.learning_rate) or config.learning_rate <= 0)
            return TrainError.InvalidLearningRate;

        const initial = try self.loss(samples);
        const count: f32 = @floatFromInt(samples.len);

        for (0..config.epochs) |_| {
            var weight_gradient: f32 = 0;
            var bias_gradient: f32 = 0;

            for (samples) |sample| {
                if (!std.math.isFinite(sample.input) or !std.math.isFinite(sample.target))
                    return TrainError.NonFiniteSample;
                const difference = self.predict(sample.input) - sample.target;
                weight_gradient += 2.0 * difference * sample.input;
                bias_gradient += 2.0 * difference;
            }

            weight_gradient /= count;
            bias_gradient /= count;
            self.weight -= config.learning_rate * weight_gradient;
            self.bias -= config.learning_rate * bias_gradient;

            if (!std.math.isFinite(self.weight) or !std.math.isFinite(self.bias))
                return TrainError.NonFiniteTrainingState;
        }

        return .{
            .initial_loss = initial,
            .final_loss = try self.loss(samples),
            .epochs_completed = config.epochs,
        };
    }
};

test "SGD learns a deterministic linear dataset from random initialization" {
    const samples = [_]Sample{
        .{ .input = -2, .target = -3 },
        .{ .input = -1, .target = -1 },
        .{ .input = 0, .target = 1 },
        .{ .input = 1, .target = 3 },
        .{ .input = 2, .target = 5 },
    };

    var model = LinearModel.init(1234);
    const report = try model.train(&samples, .{
        .epochs = 1200,
        .learning_rate = 0.05,
        .seed = 1234,
    });

    try std.testing.expect(report.final_loss < report.initial_loss * 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), model.weight, 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), model.bias, 0.02);
}

test "trainer rejects invalid configuration and empty data" {
    var model = LinearModel.init(1);
    try std.testing.expectError(TrainError.EmptyDataset, model.train(&.{}, .{}));
    try std.testing.expectError(TrainError.InvalidEpochCount, model.train(
        &.{.{ .input = 1, .target = 2 }},
        .{ .epochs = 0 },
    ));
    try std.testing.expectError(TrainError.InvalidLearningRate, model.train(
        &.{.{ .input = 1, .target = 2 }},
        .{ .learning_rate = 0 },
    ));
}
