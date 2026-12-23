//! NVB Nano architecture V1.
//! Decoder-only causal Transformer. This file defines architecture metadata;
//! it does not contain trained weights or an inference implementation.
const std = @import("std");

/// Stable architecture identifier to be written into NVB GGUF metadata.
pub const architecture_name = "nvb_transformer";
pub const architecture_version: u32 = 1;
pub const normalization_name = "RMSNorm";
pub const activation_name = "SwiGLU";
pub const positional_encoding_name = "RoPE";

pub const ModelConfig = struct {
    /// Tokenizer vocabulary size. Special-token IDs must fit in this range.
    vocab_size: u32 = 32_000,
    /// Residual stream width.
    hidden_size: u32 = 2_048,
    /// SwiGLU intermediate width (gate, up and down projections).
    intermediate_size: u32 = 5_504,
    /// Number of decoder blocks.
    layer_count: u32 = 19,
    /// Query heads.
    attention_heads: u32 = 16,
    /// Key/value heads. Equal to query heads in V1 (standard multi-head attention).
    key_value_heads: u32 = 16,
    /// Maximum number of tokens in one sequence, including prompt tokens.
    context_length: u32 = 2_048,
    /// RoPE base frequency.
    rope_theta: f32 = 10_000.0,
    /// RMSNorm epsilon.
    rms_norm_epsilon: f32 = 0.00001,
    /// Share token embedding and language-model output matrix.
    tied_embeddings: bool = true,

    pub fn headDimension(self: ModelConfig) u32 {
        return self.hidden_size / self.attention_heads;
    }

    pub fn validate(self: ModelConfig) ConfigError!void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or
            self.intermediate_size == 0 or self.layer_count == 0 or
            self.attention_heads == 0 or self.key_value_heads == 0 or
            self.context_length == 0)
            return error.InvalidDimension;

        if (self.hidden_size % self.attention_heads != 0)
            return error.HiddenSizeNotDivisibleByHeads;
        if (self.attention_heads % self.key_value_heads != 0)
            return error.InvalidKeyValueHeadCount;
        if (self.key_value_heads > self.attention_heads)
            return error.InvalidKeyValueHeadCount;
        if (self.headDimension() % 2 != 0)
            return error.RoPERequiresEvenHeadDimension;
        if (!(self.rope_theta > 0) or !(self.rms_norm_epsilon > 0))
            return error.InvalidNumericalParameter;
    }

    /// Counts trainable parameters for V1:
    /// bias-free Q/K/V/O, SwiGLU MLP, two RMSNorms per block,
    /// final RMSNorm, and optional tied token embeddings.
    pub fn parameterCount(self: ModelConfig) (ConfigError || error{Overflow})!u64 {
        try self.validate();
        const h: u64 = self.hidden_size;
        const vocab: u64 = self.vocab_size;
        const intermediate: u64 = self.intermediate_size;
        const layers: u64 = self.layer_count;

        const embedding = try std.math.mul(u64, vocab, h);
        const query_and_output = try std.math.mul(u64, 2, try std.math.mul(u64, h, h));

        // Each K/V projection outputs key_value_heads * head_dimension values.
        const kv_width = try std.math.mul(u64, self.key_value_heads, self.headDimension());
        const key_and_value = try std.math.mul(u64, 2, try std.math.mul(u64, h, kv_width));
        const attention = try std.math.add(u64, query_and_output, key_and_value);

        // SwiGLU has gate, up and down matrices.
        const mlp = try std.math.mul(u64, 3, try std.math.mul(u64, h, intermediate));
        const block_norms = try std.math.mul(u64, 2, h);
        const per_block = try std.math.add(u64, try std.math.add(u64, attention, mlp), block_norms);
        const transformer = try std.math.mul(u64, layers, per_block);

        var total = try std.math.add(u64, embedding, transformer);
        total = try std.math.add(u64, total, h); // final RMSNorm
        if (!self.tied_embeddings)
            total = try std.math.add(u64, total, embedding);
        return total;
    }
};

pub const nvb_nano_v1 = ModelConfig{};

test "NVB Nano V1 dimensions and parameter count are fixed" {
    const config = nvb_nano_v1;
    try config.validate();
    try std.testing.expectEqual(@as(u32, 128), config.headDimension());
    try std.testing.expectEqual(@as(u32, 2_048), config.context_length);
    try std.testing.expectEqual(@as(u64, 1_026_897_920), try config.parameterCount());
}

test "invalid query head dimensions are rejected" {
    var config = nvb_nano_v1;
    config.hidden_size = 2_047;
    try std.testing.expectError(error.HiddenSizeNotDivisibleByHeads, config.validate());
}

test "KV heads must divide query heads" {
    var config = nvb_nano_v1;
    config.key_value_heads = 6;
    try std.testing.expectError(error.InvalidKeyValueHeadCount, config.validate());
}

test "RoPE requires an even head dimension" {
    var config = nvb_nano_v1;
    config.hidden_size = 2_032;
    config.attention_heads = 16;
    try std.testing.expectError(error.RoPERequiresEvenHeadDimension, config.validate());
}

test "GQA parameter count accounts for reduced KV projections" {
    var config = nvb_nano_v1;
    config.key_value_heads = 4;
    try config.validate();
    try std.testing.expect(config.parameterCount().? < nvb_nano_v1.parameterCount().?);
}

test "untied embeddings add a second vocabulary matrix" {
    var config = nvb_nano_v1;
    config.tied_embeddings = false;
    try std.testing.expectEqual(@as(u64, 1_092_433_920), try config.parameterCount());
}
