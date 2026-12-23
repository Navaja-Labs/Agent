//! NVB Nano candidate decoder-only Transformer configuration.
//! This is a design baseline, not a claim that trained weights exist.
const std = @import("std");

pub const ModelConfig = struct {
    vocab_size: u32 = 32_000,
    hidden_size: u32 = 2_048,
    intermediate_size: u32 = 5_504,
    layer_count: u32 = 19,
    attention_heads: u32 = 16,
    key_value_heads: u32 = 16,
    context_length: u32 = 2_048,
    rope_theta: f32 = 10_000.0,
    rms_norm_epsilon: f32 = 0.00001,
    tied_embeddings: bool = true,

    pub fn headDimension(self: ModelConfig) u32 {
        return self.hidden_size / self.attention_heads;
    }

    pub fn validate(self: ModelConfig) !void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or
            self.intermediate_size == 0 or self.layer_count == 0 or
            self.attention_heads == 0 or self.key_value_heads == 0 or
            self.context_length == 0) return error.InvalidDimension;
        if (self.hidden_size % self.attention_heads != 0)
            return error.HiddenSizeNotDivisibleByHeads;
        if (self.attention_heads % self.key_value_heads != 0)
            return error.InvalidKeyValueHeadCount;
        if (!(self.rope_theta > 0) or !(self.rms_norm_epsilon > 0))
            return error.InvalidNumericalParameter;
    }

    /// Counts parameters for a bias-free decoder with RMSNorm, Q/K/V/O
    /// projections, SwiGLU MLP and optionally tied token embeddings.
    pub fn parameterCount(self: ModelConfig) !u64 {
        try self.validate();
        const h: u64 = self.hidden_size;
        const vocab: u64 = self.vocab_size;
        const intermediate: u64 = self.intermediate_size;
        const layers: u64 = self.layer_count;

        const embedding = try std.math.mul(u64, vocab, h);
        const q_and_output = try std.math.mul(u64, 2, try std.math.mul(u64, h, h));
        const kv_width = try std.math.divExact(u64,
            try std.math.mul(u64, h, self.key_value_heads), self.attention_heads);
        const key_and_value = try std.math.mul(u64, 2, try std.math.mul(u64, h, kv_width));
        const attention = try std.math.add(u64, q_and_output, key_and_value);
        const mlp = try std.math.mul(u64, 3, try std.math.mul(u64, h, intermediate));
        const norms = try std.math.mul(u64, 2, h);
        const per_layer = try std.math.add(u64, try std.math.add(u64, attention, mlp), norms);
        const stack = try std.math.mul(u64, layers, per_layer);
        var total = try std.math.add(u64, embedding, stack);
        total = try std.math.add(u64, total, h); // final RMSNorm
        if (!self.tied_embeddings)
            total = try std.math.add(total, embedding);
        return total;
    }
};

pub const nvb_nano_candidate = ModelConfig{};

test "candidate architecture has internally consistent dimensions" {
    const config = nvb_nano_candidate;
    try config.validate();
    try std.testing.expectEqual(@as(u32, 128), config.headDimension());
    try std.testing.expectEqual(@as(u32, 2_048), config.context_length);
}

test "candidate parameter count is approximately 1.03 billion" {
    const count = try nvb_nano_candidate.parameterCount();
    try std.testing.expectEqual(@as(u64, 1_026_897_920), count);
}

test "invalid attention dimensions are rejected" {
    var config = nvb_nano_candidate;
    config.hidden_size = 2_047;
    try std.testing.expectError(error.HiddenSizeNotDivisibleByHeads, config.validate());
}

test "untied embeddings add a second vocabulary matrix" {
    var config = nvb_nano_candidate;
    config.tied_embeddings = false;
    const count = try config.parameterCount();
    try std.testing.expectEqual(@as(u64, 1_092_433_920), count);
}
