//! NVB decoder-only causal Transformer V1.
//! Weights are initialized locally for tests/prototyping. Production weights
//! must come from an authenticated NVB package; this module does not train.
const std = @import("std");
const tensor = @import("tensor");
const config_mod = @import("config.zig");

const Matrix = tensor.Matrix;
pub const ModelConfig = config_mod.ModelConfig;

pub const Dense = struct {
    weight: Matrix, // [output_features, input_features]

    fn init(allocator: std.mem.Allocator, output_features: usize, input_features: usize, seed: u64) !Dense {
        var weight = try Matrix.init(allocator, output_features, input_features);
        randomize(&weight, seed, @sqrt(2.0 / @as(f32, @floatFromInt(input_features + output_features))));
        return .{ .weight = weight };
    }

    fn deinit(self: *Dense) void {
        self.weight.deinit();
    }

    pub fn apply(self: Dense, input: Matrix, tile: usize) !Matrix {
        return tensor.matmulTransposedRight(input.allocator, input, self.weight, tile);
    }
};

pub const Layer = struct {
    attention_norm: []f32,
    ffn_norm: []f32,
    query: Dense,
    key: Dense,
    value: Dense,
    attention_output: Dense,
    gate: Dense,
    up: Dense,
    down: Dense,

    fn init(allocator: std.mem.Allocator, config: ModelConfig, seed: u64) !Layer {
        const h: usize = config.hidden_size;
        const kv_width: usize = @as(usize, config.key_value_heads) * @as(usize, config.headDimension());
        const attention_norm = try allocator.alloc(f32, h);
        errdefer allocator.free(attention_norm);
        const ffn_norm = try allocator.alloc(f32, h);
        errdefer allocator.free(ffn_norm);
        @memset(attention_norm, 1);
        @memset(ffn_norm, 1);

        var query = try Dense.init(allocator, h, h, seed ^ 0x101);
        errdefer query.deinit();
        var key = try Dense.init(allocator, kv_width, h, seed ^ 0x202);
        errdefer key.deinit();
        var value = try Dense.init(allocator, kv_width, h, seed ^ 0x303);
        errdefer value.deinit();
        var attention_output = try Dense.init(allocator, h, h, seed ^ 0x404);
        errdefer attention_output.deinit();
        var gate = try Dense.init(allocator, @as(usize, config.intermediate_size), h, seed ^ 0x505);
        errdefer gate.deinit();
        var up = try Dense.init(allocator, @as(usize, config.intermediate_size), h, seed ^ 0x606);
        errdefer up.deinit();
        var down = try Dense.init(allocator, h, @as(usize, config.intermediate_size), seed ^ 0x707);
        errdefer down.deinit();

        return .{
            .attention_norm = attention_norm,
            .ffn_norm = ffn_norm,
            .query = query,
            .key = key,
            .value = value,
            .attention_output = attention_output,
            .gate = gate,
            .up = up,
            .down = down,
        };
    }

    fn deinit(self: *Layer, allocator: std.mem.Allocator) void {
        allocator.free(self.attention_norm);
        allocator.free(self.ffn_norm);
        self.query.deinit();
        self.key.deinit();
        self.value.deinit();
        self.attention_output.deinit();
        self.gate.deinit();
        self.up.deinit();
        self.down.deinit();
    }
};

/// Training checkpoint tape. Stores each block's residual-stream input and
/// the final normalized hidden states. Backward can recompute block-local
/// intermediates from these checkpoints instead of retaining every temporary.
pub const ForwardTape = struct {
    allocator: std.mem.Allocator,
    layer_inputs: []Matrix,
    initialized_inputs: usize = 0,
    /// Residual stream immediately before the model's final RMSNorm.
    /// Backward uses this checkpoint to differentiate the final normalization.
    final_norm_input: Matrix,
    final_hidden: Matrix,

    pub fn deinit(self: *ForwardTape) void {
        for (self.layer_inputs[0..self.initialized_inputs]) |*matrix| matrix.deinit();
        self.allocator.free(self.layer_inputs);
        self.final_norm_input.deinit();
        self.final_hidden.deinit();
        self.initialized_inputs = 0;
    }
};

/// Recomputed intermediates for one decoder block. These tensors are
/// sufficient to feed decoderLayerBackward without retaining all activations
/// during the original forward pass.
pub const LayerActivations = struct {
    attention_norm_input: Matrix,
    q_rope: Matrix,
    k_rope: Matrix,
    v: Matrix,
    attended: Matrix,
    ffn_residual_input: Matrix,
    ffn_norm_input: Matrix,
    gate_pre: Matrix,
    up_pre: Matrix,

    pub fn deinit(self: *LayerActivations) void {
        self.attention_norm_input.deinit();
        self.q_rope.deinit();
        self.k_rope.deinit();
        self.v.deinit();
        self.attended.deinit();
        self.ffn_residual_input.deinit();
        self.ffn_norm_input.deinit();
        self.gate_pre.deinit();
        self.up_pre.deinit();
    }
};

pub const Model = struct {
    allocator: std.mem.Allocator,
    config: ModelConfig,
    embeddings: Matrix, // tied to the output projection
    layers: []Layer = undefined,
    layers_allocated: bool = false,
    initialized_layers: usize = 0,
    final_norm: []f32 = undefined,
    final_norm_allocated: bool = false,
    tile: usize,

    /// Allocates all FP32 weights. The full 1B configuration needs several
    /// GiB and is intentionally not created by the CLI smoke test.
    pub fn init(allocator: std.mem.Allocator, config: ModelConfig, seed: u64, tile: usize) !Model {
        try config.validate();
        var model = Model{
            .allocator = allocator,
            .config = config,
            .embeddings = try Matrix.init(allocator, @as(usize, config.vocab_size), @as(usize, config.hidden_size)),
            .layers = undefined,
            .final_norm = undefined,
            .tile = @max(tile, 1),
        };
        errdefer model.deinit();
        randomize(&model.embeddings, seed, 0.02);
        model.final_norm = try allocator.alloc(f32, @as(usize, config.hidden_size));
        model.final_norm_allocated = true;
        @memset(model.final_norm, 1);
        model.layers = try allocator.alloc(Layer, @as(usize, config.layer_count));
        model.layers_allocated = true;
        for (model.layers, 0..) |*layer, index| {
            layer.* = try Layer.init(allocator, config, seed +% @as(u64, @intCast(index + 1)) *% 0x9e3779b97f4a7c15);
            model.initialized_layers += 1;
        }
        return model;
    }

    pub fn deinit(self: *Model) void {
        if (self.layers_allocated) {
            for (self.layers[0..self.initialized_layers]) |*layer| layer.deinit(self.allocator);
            self.allocator.free(self.layers);
        }
        if (self.final_norm_allocated) self.allocator.free(self.final_norm);
        self.embeddings.deinit();
        self.layers_allocated = false;
        self.final_norm_allocated = false;
        self.initialized_layers = 0;
    }

    /// Counts every trainable FP32 scalar in the model, including tied
    /// embeddings, both norms in each block, all Q/K/V/O and SwiGLU matrices,
    /// and the final norm. The count follows the architecture's parameterCount.
    pub fn trainableParameterCount(self: *const Model) !usize {
        var count = self.embeddings.data.len;
        count = try std.math.add(usize, count, self.final_norm.len);
        for (self.layers) |layer| {
            const matrices = [_]usize{
                layer.query.weight.data.len,
                layer.key.weight.data.len,
                layer.value.weight.data.len,
                layer.attention_output.weight.data.len,
                layer.gate.weight.data.len,
                layer.up.weight.data.len,
                layer.down.weight.data.len,
            };
            count = try std.math.add(usize, count, layer.attention_norm.len);
            count = try std.math.add(usize, count, layer.ffn_norm.len);
            for (matrices) |length| count = try std.math.add(usize, count, length);
        }
        return count;
    }

    /// Copies all trainable parameters into one deterministic flat vector.
    /// This is an explicit staging API for optimizer/checkpoint code; callers
    /// must run memory preflight before allocating a vector for the 1B model.
    pub fn copyTrainableParameters(self: *const Model, destination: []f32) !void {
        const expected = try self.trainableParameterCount();
        if (destination.len != expected) return error.ParameterBufferShapeMismatch;
        var offset: usize = 0;
        copyInto(destination, &offset, self.embeddings.data);
        for (self.layers) |layer| {
            copyInto(destination, &offset, layer.attention_norm);
            copyInto(destination, &offset, layer.ffn_norm);
            copyInto(destination, &offset, layer.query.weight.data);
            copyInto(destination, &offset, layer.key.weight.data);
            copyInto(destination, &offset, layer.value.weight.data);
            copyInto(destination, &offset, layer.attention_output.weight.data);
            copyInto(destination, &offset, layer.gate.weight.data);
            copyInto(destination, &offset, layer.up.weight.data);
            copyInto(destination, &offset, layer.down.weight.data);
        }
        copyInto(destination, &offset, self.final_norm);
    }

    /// Writes a flat parameter vector using the same stable order as
    /// copyTrainableParameters. Validation happens before any model mutation.
    pub fn loadTrainableParameters(self: *Model, source: []const f32) !void {
        const expected = try self.trainableParameterCount();
        if (source.len != expected) return error.ParameterBufferShapeMismatch;
        for (source) |value| if (!std.math.isFinite(value)) {
            return error.NonFiniteTrainingValue;
        };
        var offset: usize = 0;
        copyFrom(source, &offset, self.embeddings.data);
        for (self.layers) |*layer| {
            copyFrom(source, &offset, layer.attention_norm);
            copyFrom(source, &offset, layer.ffn_norm);
            copyFrom(source, &offset, layer.query.weight.data);
            copyFrom(source, &offset, layer.key.weight.data);
            copyFrom(source, &offset, layer.value.weight.data);
            copyFrom(source, &offset, layer.attention_output.weight.data);
            copyFrom(source, &offset, layer.gate.weight.data);
            copyFrom(source, &offset, layer.up.weight.data);
            copyFrom(source, &offset, layer.down.weight.data);
        }
        copyFrom(source, &offset, self.final_norm);
    }

    /// Runs the model while recording residual-stream checkpoints for every
    /// decoder block. Intermediate projections are intentionally recomputed by
    /// backward to trade compute for a bounded activation-memory footprint.
    pub fn forwardTape(self: *const Model, token_ids: []const u32) !ForwardTape {
        if (token_ids.len == 0 or token_ids.len > @as(usize, self.config.context_length))
            return error.InvalidSequenceLength;

        var hidden = try Matrix.init(self.allocator, token_ids.len, @as(usize, self.config.hidden_size));
        defer hidden.deinit();
        for (token_ids, 0..) |id, position| {
            if (id >= self.config.vocab_size) return error.TokenOutOfRange;
            const source = self.embeddings.data[@as(usize, id) * self.embeddings.cols ..][0..self.embeddings.cols];
            @memcpy(hidden.data[position * hidden.cols ..][0..hidden.cols], source);
        }

        const checkpoints = try self.allocator.alloc(Matrix, self.layers.len);
        var checkpoint_count: usize = 0;
        errdefer {
            for (checkpoints[0..checkpoint_count]) |*matrix| matrix.deinit();
            self.allocator.free(checkpoints);
        }

        for (self.layers) |layer| {
            checkpoints[checkpoint_count] = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
            @memcpy(checkpoints[checkpoint_count].data, hidden.data);
            checkpoint_count += 1;

            var normalized = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
            defer normalized.deinit();
            try tensor.rmsNormRows(hidden, layer.attention_norm, self.config.rms_norm_epsilon, &normalized);
            var q = try layer.query.apply(normalized, self.tile);
            defer q.deinit();
            var k = try layer.key.apply(normalized, self.tile);
            defer k.deinit();
            var v = try layer.value.apply(normalized, self.tile);
            defer v.deinit();
            try tensor.applyRope(&q, self.config.attention_heads, 0, self.config.rope_theta);
            try tensor.applyRope(&k, self.config.key_value_heads, 0, self.config.rope_theta);
            var attended = try causalAttention(self.allocator, q, k, v, self.config.attention_heads, self.config.key_value_heads);
            defer attended.deinit();
            var projected = try layer.attention_output.apply(attended, self.tile);
            defer projected.deinit();
            try tensor.addInPlace(&hidden, projected);

            var normalized_ffn = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
            defer normalized_ffn.deinit();
            try tensor.rmsNormRows(hidden, layer.ffn_norm, self.config.rms_norm_epsilon, &normalized_ffn);
            var gate = try layer.gate.apply(normalized_ffn, self.tile);
            defer gate.deinit();
            var up = try layer.up.apply(normalized_ffn, self.tile);
            defer up.deinit();
            for (gate.data, up.data) |*g, u| g.* = tensor.silu(g.*) * u;
            var ffn = try layer.down.apply(gate, self.tile);
            defer ffn.deinit();
            try tensor.addInPlace(&hidden, ffn);
        }

        var final_norm_input = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
        errdefer final_norm_input.deinit();
        @memcpy(final_norm_input.data, hidden.data);

        var final_hidden = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
        errdefer final_hidden.deinit();
        try tensor.rmsNormRows(final_norm_input, self.final_norm, self.config.rms_norm_epsilon, &final_hidden);
        return .{
            .allocator = self.allocator,
            .layer_inputs = checkpoints,
            .initialized_inputs = checkpoint_count,
            .final_norm_input = final_norm_input,
            .final_hidden = final_hidden,
        };
    }

    /// Recomputes a block's local forward activations from its saved residual
    /// input. This deliberately trades extra compute for lower tape memory.
    pub fn recomputeLayerActivations(
        self: *const Model,
        layer_index: usize,
        layer_input: Matrix,
    ) !LayerActivations {
        if (layer_index >= self.layers.len) return error.LayerIndexOutOfRange;
        if (layer_input.rows == 0 or layer_input.cols != @as(usize, self.config.hidden_size))
            return error.InvalidLayerInputShape;
        const layer = self.layers[layer_index];

        var attention_norm_input = try Matrix.init(self.allocator, layer_input.rows, layer_input.cols);
        errdefer attention_norm_input.deinit();
        try tensor.rmsNormRows(layer_input, layer.attention_norm, self.config.rms_norm_epsilon, &attention_norm_input);

        var q_rope = try layer.query.apply(attention_norm_input, self.tile);
        errdefer q_rope.deinit();
        var k_rope = try layer.key.apply(attention_norm_input, self.tile);
        errdefer k_rope.deinit();
        var v = try layer.value.apply(attention_norm_input, self.tile);
        errdefer v.deinit();
        try tensor.applyRope(&q_rope, self.config.attention_heads, 0, self.config.rope_theta);
        try tensor.applyRope(&k_rope, self.config.key_value_heads, 0, self.config.rope_theta);

        var attended = try causalAttention(
            self.allocator, q_rope, k_rope, v,
            self.config.attention_heads, self.config.key_value_heads,
        );
        errdefer attended.deinit();
        var projected = try layer.attention_output.apply(attended, self.tile);
        defer projected.deinit();

        var ffn_residual_input = try Matrix.init(self.allocator, layer_input.rows, layer_input.cols);
        errdefer ffn_residual_input.deinit();
        @memcpy(ffn_residual_input.data, layer_input.data);
        try tensor.addInPlace(&ffn_residual_input, projected);

        var ffn_norm_input = try Matrix.init(self.allocator, layer_input.rows, layer_input.cols);
        errdefer ffn_norm_input.deinit();
        try tensor.rmsNormRows(ffn_residual_input, layer.ffn_norm, self.config.rms_norm_epsilon, &ffn_norm_input);

        var gate_pre = try layer.gate.apply(ffn_norm_input, self.tile);
        errdefer gate_pre.deinit();
        var up_pre = try layer.up.apply(ffn_norm_input, self.tile);
        errdefer up_pre.deinit();

        return .{
            .attention_norm_input = attention_norm_input,
            .q_rope = q_rope,
            .k_rope = k_rope,
            .v = v,
            .attended = attended,
            .ffn_residual_input = ffn_residual_input,
            .ffn_norm_input = ffn_norm_input,
            .gate_pre = gate_pre,
            .up_pre = up_pre,
        };
    }

    /// Runs the complete Transformer and returns normalized hidden states for
    /// every input position. The caller owns the returned matrix. Training uses
    /// these states to form next-token losses; this is a forward tape boundary,
    /// not yet a complete backward pass through Transformer layers.
    pub fn forwardHidden(self: *const Model, token_ids: []const u32) !Matrix {
        if (token_ids.len == 0 or token_ids.len > @as(usize, self.config.context_length))
            return error.InvalidSequenceLength;
        var hidden = try Matrix.init(self.allocator, token_ids.len, @as(usize, self.config.hidden_size));
        defer hidden.deinit();
        for (token_ids, 0..) |id, position| {
            if (id >= self.config.vocab_size) return error.TokenOutOfRange;
            const source = self.embeddings.data[@as(usize, id) * self.embeddings.cols ..][0..self.embeddings.cols];
            @memcpy(hidden.data[position * hidden.cols ..][0..hidden.cols], source);
        }

        for (self.layers) |layer| {
            var normalized = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
            defer normalized.deinit();
            try tensor.rmsNormRows(hidden, layer.attention_norm, self.config.rms_norm_epsilon, &normalized);

            var q = try layer.query.apply(normalized, self.tile);
            defer q.deinit();
            var k = try layer.key.apply(normalized, self.tile);
            defer k.deinit();
            var v = try layer.value.apply(normalized, self.tile);
            defer v.deinit();

            try tensor.applyRope(&q, self.config.attention_heads, 0, self.config.rope_theta);
            try tensor.applyRope(&k, self.config.key_value_heads, 0, self.config.rope_theta);
            var attended = try causalAttention(self.allocator, q, k, v, self.config.attention_heads, self.config.key_value_heads);
            defer attended.deinit();
            var projected = try layer.attention_output.apply(attended, self.tile);
            defer projected.deinit();
            try tensor.addInPlace(&hidden, projected);

            var normalized_ffn = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
            defer normalized_ffn.deinit();
            try tensor.rmsNormRows(hidden, layer.ffn_norm, self.config.rms_norm_epsilon, &normalized_ffn);
            var gate = try layer.gate.apply(normalized_ffn, self.tile);
            defer gate.deinit();
            var up = try layer.up.apply(normalized_ffn, self.tile);
            defer up.deinit();
            for (gate.data, up.data) |*g, u| g.* = tensor.silu(g.*) * u;
            var ffn = try layer.down.apply(gate, self.tile);
            defer ffn.deinit();
            try tensor.addInPlace(&hidden, ffn);
        }

        var final_hidden = try Matrix.init(self.allocator, hidden.rows, hidden.cols);
        errdefer final_hidden.deinit();
        try tensor.rmsNormRows(hidden, self.final_norm, self.config.rms_norm_epsilon, &final_hidden);
        return final_hidden;
    }

    /// Returns next-token logits for the final input position.
    /// Causal attention only reads keys/values at positions <= query position.
    pub fn forward(self: *const Model, token_ids: []const u32) ![]f32 {
        var final_hidden = try self.forwardHidden(token_ids);
        defer final_hidden.deinit();
        const logits = try self.allocator.alloc(f32, @as(usize, self.config.vocab_size));
        errdefer self.allocator.free(logits);
        const last = final_hidden.data[(final_hidden.rows - 1) * final_hidden.cols ..][0..final_hidden.cols];
        for (0..@as(usize, self.config.vocab_size)) |token| {
            const embedding = self.embeddings.data[token * self.embeddings.cols ..][0..self.embeddings.cols];
            var sum: f32 = 0;
            for (last, embedding) |a, b| sum += a * b;
            logits[token] = sum;
        }
        return logits;
    }
};

fn copyInto(destination: []f32, offset: *usize, source: []const f32) void {
    @memcpy(destination[offset.* ..][0..source.len], source);
    offset.* += source.len;
}

fn copyFrom(source: []const f32, offset: *usize, destination: []f32) void {
    @memcpy(destination, source[offset.* ..][0..destination.len]);
    offset.* += destination.len;
}

fn randomize(matrix: *Matrix, seed: u64, scale: f32) void {
    var state = if (seed == 0) @as(u64, 0x4e56424e414e4f31) else seed;
    for (matrix.data) |*value| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const unit = @as(f32, @floatFromInt(state >> 40)) / 16_777_215.0;
        value.* = (unit * 2.0 - 1.0) * scale;
    }
}

pub fn causalAttention(
    allocator: std.mem.Allocator,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    query_heads: usize,
    kv_heads: usize,
) !Matrix {
    if (query_heads == 0 or kv_heads == 0 or query_heads % kv_heads != 0)
        return error.InvalidAttentionHeads;
    if (q.rows != k.rows or q.rows != v.rows or q.cols % query_heads != 0 or
        k.cols % kv_heads != 0 or v.cols != k.cols)
        return error.InvalidAttentionShape;
    const head_dim = q.cols / query_heads;
    if (k.cols / kv_heads != head_dim) return error.InvalidAttentionShape;

    var output = try Matrix.init(allocator, q.rows, q.cols);
    errdefer output.deinit();
    const scores = try allocator.alloc(f32, q.rows);
    defer allocator.free(scores);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const groups = query_heads / kv_heads;

    for (0..q.rows) |position| {
        for (0..query_heads) |head| {
            const kv_head = head / groups;
            const q_offset = position * q.cols + head * head_dim;
            const kv_offset = kv_head * head_dim;
            for (0..position + 1) |key_position| {
                const k_offset = key_position * k.cols + kv_offset;
                var dot: f32 = 0;
                for (0..head_dim) |d| dot += q.data[q_offset + d] * k.data[k_offset + d];
                scores[key_position] = dot * scale;
            }
            try tensor.softmax(scores[0 .. position + 1]);
            const out_offset = position * output.cols + head * head_dim;
            for (0..position + 1) |key_position| {
                const probability = scores[key_position];
                const value_offset = key_position * v.cols + kv_offset;
                for (0..head_dim) |d| output.data[out_offset + d] += probability * v.data[value_offset + d];
            }
        }
    }
    return output;
}

test "flat trainable parameter layout covers every model parameter and round-trips" {
    const config = ModelConfig{
        .vocab_size = 16,
        .hidden_size = 8,
        .intermediate_size = 16,
        .layer_count = 2,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 8,
    };
    var model = try Model.init(std.testing.allocator, config, 515, 4);
    defer model.deinit();

    const count = try model.trainableParameterCount();
    try std.testing.expectEqual(try config.parameterCount(), @as(u64, @intCast(count)));

    const flat = try std.testing.allocator.alloc(f32, count);
    defer std.testing.allocator.free(flat);
    try model.copyTrainableParameters(flat);
    const original = try std.testing.allocator.dupe(f32, flat);
    defer std.testing.allocator.free(original);

    @memset(flat, 0.125);
    try model.loadTrainableParameters(flat);
    try model.copyTrainableParameters(flat);
    for (flat) |value| try std.testing.expectEqual(@as(f32, 0.125), value);

    try std.testing.expectError(
        error.ParameterBufferShapeMismatch,
        model.loadTrainableParameters(original[0 .. original.len - 1]),
    );
    flat[0] = std.math.nan(f32);
    try std.testing.expectError(
        error.NonFiniteTrainingValue,
        model.loadTrainableParameters(flat),
    );
}
test "tiny causal Transformer produces finite vocabulary logits" {
    const config = ModelConfig{
        .vocab_size = 32,
        .hidden_size = 16,
        .intermediate_size = 32,
        .layer_count = 2,
        .attention_heads = 4,
        .key_value_heads = 2,
        .context_length = 16,
    };
    try config.validate();
    var model = try Model.init(std.testing.allocator, config, 1234, 4);
    defer model.deinit();
    var all_hidden = try model.forwardHidden(&[_]u32{ 1, 2, 3, 4 });
    defer all_hidden.deinit();
    try std.testing.expectEqual(@as(usize, 4), all_hidden.rows);
    try std.testing.expectEqual(@as(usize, 16), all_hidden.cols);
    for (all_hidden.data) |value| try std.testing.expect(std.math.isFinite(value));
    const logits = try model.forward(&[_]u32{ 1, 2, 3, 4 });
    defer std.testing.allocator.free(logits);
    try std.testing.expectEqual(@as(usize, 32), logits.len);
    for (logits) |value| try std.testing.expect(std.math.isFinite(value));
}

test "forward training tape records every block input and final hidden states" {
    const config = ModelConfig{
        .vocab_size = 16,
        .hidden_size = 8,
        .intermediate_size = 16,
        .layer_count = 2,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 8,
    };
    var model = try Model.init(std.testing.allocator, config, 91, 4);
    defer model.deinit();
    var tape = try model.forwardTape(&[_]u32{ 1, 2, 3 });
    defer tape.deinit();
    try std.testing.expectEqual(@as(usize, 2), tape.layer_inputs.len);
    try std.testing.expectEqual(@as(usize, 2), tape.initialized_inputs);
    try std.testing.expectEqual(@as(usize, 3), tape.final_hidden.rows);
    try std.testing.expectEqual(@as(usize, 8), tape.final_hidden.cols);
    try std.testing.expectEqual(@as(usize, 3), tape.final_norm_input.rows);
    try std.testing.expectEqual(@as(usize, 8), tape.final_norm_input.cols);
    for (tape.final_norm_input.data) |value| try std.testing.expect(std.math.isFinite(value));
    for (tape.final_hidden.data) |value| try std.testing.expect(std.math.isFinite(value));
    var reference = try model.forwardHidden(&[_]u32{ 1, 2, 3 });
    defer reference.deinit();
    try std.testing.expectEqualSlices(f32, reference.data, tape.final_hidden.data);
}

test "layer activation recomputation creates backward-ready tensors" {
    const config = ModelConfig{
        .vocab_size = 16,
        .hidden_size = 8,
        .intermediate_size = 16,
        .layer_count = 2,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 8,
    };
    var model = try Model.init(std.testing.allocator, config, 321, 4);
    defer model.deinit();
    var tape = try model.forwardTape(&[_]u32{ 1, 2, 3 });
    defer tape.deinit();

    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    try std.testing.expectEqual(@as(usize, 3), activations.attention_norm_input.rows);
    try std.testing.expectEqual(@as(usize, 8), activations.q_rope.cols);
    try std.testing.expectEqual(@as(usize, 4), activations.k_rope.cols);
    try std.testing.expectEqual(@as(usize, 4), activations.v.cols);
    try std.testing.expectEqual(@as(usize, 8), activations.attended.cols);
    try std.testing.expectEqual(@as(usize, 3), activations.ffn_residual_input.rows);
    try std.testing.expectEqual(@as(usize, 16), activations.gate_pre.cols);
    try std.testing.expectEqual(@as(usize, 16), activations.up_pre.cols);
    for (activations.gate_pre.data) |value| try std.testing.expect(std.math.isFinite(value));
    for (activations.up_pre.data) |value| try std.testing.expect(std.math.isFinite(value));
}

test "causal attention rejects incompatible head layouts" {
    var q = try Matrix.init(std.testing.allocator, 2, 8);
    defer q.deinit();
    var k = try Matrix.init(std.testing.allocator, 2, 4);
    defer k.deinit();
    var v = try Matrix.init(std.testing.allocator, 2, 4);
    defer v.deinit();
    try std.testing.expectError(error.InvalidAttentionHeads, causalAttention(std.testing.allocator, q, k, v, 3, 2));
}
