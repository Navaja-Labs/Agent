//! Integrated causal language-model training entry point.
//! Full training differentiates the tied vocabulary projection, final RMSNorm,
//! every decoder block, and input embeddings before one global AdamW update.
const std = @import("std");
const transformer_mod = @import("transformer");
const objective = @import("objective");
const adamw_mod = @import("adamw");
const backward = @import("backward");
const tensor = @import("tensor");

pub const StepResult = objective.StepResult;

/// Legacy output-head-only step. Kept explicit for diagnostics and comparison;
/// production training should use trainSequenceFull.
pub fn trainSequenceOutputHead(
    allocator: std.mem.Allocator,
    model: *transformer_mod.Model,
    token_ids: []const u32,
    optimizer: *adamw_mod.AdamW,
) !StepResult {
    if (token_ids.len < 2) return error.SequenceTooShort;
    const vocab: usize = model.config.vocab_size;
    const hidden_size: usize = model.config.hidden_size;
    const expected_parameters = try std.math.mul(usize, vocab, hidden_size);
    if (model.embeddings.data.len != expected_parameters)
        return error.ModelParameterShapeMismatch;
    if (optimizer.first_moment.len != expected_parameters)
        return error.OptimizerParameterCountMismatch;

    var tape = try model.forwardTape(token_ids);
    defer tape.deinit();
    const hidden = tape.final_hidden;
    const sample_count = token_ids.len - 1;
    const hidden_count = try std.math.mul(usize, sample_count, hidden_size);
    const hidden_batch = hidden.data[0..hidden_count];
    const targets = try allocator.alloc(usize, sample_count);
    defer allocator.free(targets);
    for (0..sample_count) |position| targets[position] = token_ids[position + 1];

    return objective.trainOutputBatch(
        allocator, model.embeddings.data, vocab, hidden_size,
        hidden_batch, targets, optimizer,
    );
}

/// Takes a contiguous slice from a flat gradient buffer and advances its cursor.
fn take(buffer: []f32, offset: *usize, count: usize) []f32 {
    const result = buffer[offset.* ..][0..count];
    offset.* += count;
    return result;
}

/// One full causal-LM training step over all next-token positions.
/// The tied embedding/output matrix receives both output-projection gradients
/// and gradients from the input token lookup. All model parameters are updated
/// together by one AdamW step.
pub fn trainSequenceFull(
    allocator: std.mem.Allocator,
    model: *transformer_mod.Model,
    token_ids: []const u32,
    optimizer: *adamw_mod.AdamW,
) !StepResult {
    if (token_ids.len < 2) return error.SequenceTooShort;
    if (token_ids.len > @as(usize, model.config.context_length))
        return error.InvalidSequenceLength;

    const rows = token_ids.len;
    const samples = rows - 1;
    const hidden_size: usize = model.config.hidden_size;
    const vocab: usize = model.config.vocab_size;
    const intermediate: usize = model.config.intermediate_size;
    const embedding_count = model.embeddings.data.len;
    const parameter_count = try model.trainableParameterCount();
    if (optimizer.first_moment.len != parameter_count or
        optimizer.second_moment.len != parameter_count)
        return error.OptimizerParameterCountMismatch;

    var tape = try model.forwardTape(token_ids);
    defer tape.deinit();

    // Flat gradient order exactly mirrors Model.copyTrainableParameters:
    // embeddings; each layer's norms and matrices; final RMSNorm scale.
    const gradients = try allocator.alloc(f32, parameter_count);
    defer allocator.free(gradients);
    @memset(gradients, 0);
    const embedding_gradient = gradients[0..embedding_count];

    const hidden_elements = try std.math.mul(usize, rows, hidden_size);
    const hidden_gradient = try allocator.alloc(f32, hidden_elements);
    defer allocator.free(hidden_gradient);
    @memset(hidden_gradient, 0);

    var total_loss: f64 = 0;
    for (0..samples) |position| {
        const hidden_row = tape.final_hidden.data[position * hidden_size ..][0..hidden_size];
        var sample = try objective.compute(
            allocator,
            model.embeddings.data,
            vocab,
            hidden_row,
            token_ids[position + 1],
        );
        defer sample.deinit();
        total_loss += sample.loss;
        const inverse_samples = 1.0 / @as(f32, @floatFromInt(samples));
        for (embedding_gradient, sample.weight) |*dst, value| dst.* += value * inverse_samples;
        const hidden_row_gradient = hidden_gradient[position * hidden_size ..][0..hidden_size];
        for (hidden_row_gradient, sample.hidden) |*dst, value| dst.* += value * inverse_samples;
    }

    // Backpropagate through the final RMSNorm into the last residual stream.
    const grad_final_norm = gradients[parameter_count - model.final_norm.len ..];
    var grad_current = try allocator.alloc(f32, hidden_elements);
    defer allocator.free(grad_current);
    var grad_next = try allocator.alloc(f32, hidden_elements);
    defer allocator.free(grad_next);
    @memset(grad_current, 0);
    @memset(grad_next, 0);
    try backward.rmsNormRowsBackward(
        tape.final_norm_input.data,
        model.final_norm,
        hidden_gradient,
        rows,
        hidden_size,
        model.config.rms_norm_epsilon,
        grad_current,
        grad_final_norm,
    );

    // Precompute each layer's gradient offset in the model's canonical layout.
    const layer_offsets = try allocator.alloc(usize, model.layers.len);
    defer allocator.free(layer_offsets);
    var parameter_offset = embedding_count;
    for (model.layers, 0..) |layer, index| {
        layer_offsets[index] = parameter_offset;
        parameter_offset += layer.attention_norm.len + layer.ffn_norm.len +
            layer.query.weight.data.len + layer.key.weight.data.len +
            layer.value.weight.data.len + layer.attention_output.weight.data.len +
            layer.gate.weight.data.len + layer.up.weight.data.len +
            layer.down.weight.data.len;
    }
    if (parameter_offset != parameter_count - model.final_norm.len)
        return error.ModelParameterLayoutMismatch;

    // Reverse traversal: every block receives dLoss/d(block output), and
    // returns dLoss/d(block input) while accumulating its parameter gradients.
    var layer_index = model.layers.len;
    while (layer_index > 0) {
        layer_index -= 1;
        const layer = model.layers[layer_index];
        var activations = try model.recomputeLayerActivations(
            layer_index,
            tape.layer_inputs[layer_index],
        );
        defer activations.deinit();

        var cursor = layer_offsets[layer_index];
        const grad_attention_norm = take(gradients, &cursor, layer.attention_norm.len);
        const grad_ffn_norm = take(gradients, &cursor, layer.ffn_norm.len);
        const grad_query = take(gradients, &cursor, layer.query.weight.data.len);
        const grad_key = take(gradients, &cursor, layer.key.weight.data.len);
        const grad_value = take(gradients, &cursor, layer.value.weight.data.len);
        const grad_attention_output = take(gradients, &cursor, layer.attention_output.weight.data.len);
        const grad_gate = take(gradients, &cursor, layer.gate.weight.data.len);
        const grad_up = take(gradients, &cursor, layer.up.weight.data.len);
        const grad_down = take(gradients, &cursor, layer.down.weight.data.len);

        @memset(grad_next, 0);
        try backward.decoderLayerBackward(allocator, .{
            .rows = rows,
            .hidden_size = hidden_size,
            .intermediate_size = intermediate,
            .query_heads = model.config.attention_heads,
            .kv_heads = model.config.key_value_heads,
            .head_dim = model.config.headDimension(),
            .rope_theta = model.config.rope_theta,
            .epsilon = model.config.rms_norm_epsilon,
            .layer_input = tape.layer_inputs[layer_index].data,
            .attention_norm_input = activations.attention_norm_input.data,
            .attention_norm_scale = layer.attention_norm,
            .q_rope = activations.q_rope.data,
            .k_rope = activations.k_rope.data,
            .v = activations.v.data,
            .attended = activations.attended.data,
            .attention_output_weights = layer.attention_output.weight.data,
            .query_weights = layer.query.weight.data,
            .key_weights = layer.key.weight.data,
            .value_weights = layer.value.weight.data,
            .ffn_residual_input = activations.ffn_residual_input.data,
            .ffn_norm_input = activations.ffn_norm_input.data,
            .ffn_norm_scale = layer.ffn_norm,
            .gate_pre = activations.gate_pre.data,
            .up_pre = activations.up_pre.data,
            .down_weights = layer.down.weight.data,
            .gate_weights = layer.gate.weight.data,
            .up_weights = layer.up.weight.data,
            .grad_output = grad_current,
        }, .{
            .grad_input = grad_next,
            .grad_attention_norm_scale = grad_attention_norm,
            .grad_attention_output_weights = grad_attention_output,
            .grad_query_weights = grad_query,
            .grad_key_weights = grad_key,
            .grad_value_weights = grad_value,
            .grad_ffn_norm_scale = grad_ffn_norm,
            .grad_gate_weights = grad_gate,
            .grad_up_weights = grad_up,
            .grad_down_weights = grad_down,
        });
        const previous = grad_current;
        grad_current = grad_next;
        grad_next = previous;
    }

    // The residual stream starts as the token embedding lookup. Add its
    // gradients to the same matrix already holding tied output-projection grads.
    for (token_ids, 0..) |token_id, position| {
        const token = @as(usize, token_id);
        if (token >= vocab) return error.TokenOutOfRange;
        const embedding_row = embedding_gradient[token * hidden_size ..][0..hidden_size];
        const input_row_gradient = grad_current[position * hidden_size ..][0..hidden_size];
        for (embedding_row, input_row_gradient) |*dst, value| dst.* += value;
    }

    // Stage parameters separately so a failed optimizer validation cannot
    // partially mutate the model's live weights.
    const parameters = try allocator.alloc(f32, parameter_count);
    defer allocator.free(parameters);
    try model.copyTrainableParameters(parameters);
    const gradient_norm = try optimizer.update(parameters, gradients);
    try model.loadTrainableParameters(parameters);

    return .{
        .loss = @floatCast(total_loss / @as(f64, @floatFromInt(samples))),
        .gradient_norm = gradient_norm,
    };
}

test "full causal trainer updates tied embeddings and decoder parameters" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 16,
        .hidden_size = 8,
        .intermediate_size = 16,
        .layer_count = 1,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 8,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 77, 4);
    defer model.deinit();
    const parameter_count = try model.trainableParameterCount();
    var optimizer = try adamw_mod.AdamW.init(std.testing.allocator, parameter_count, .{
        .learning_rate = 0.001,
        .weight_decay = 0,
        .max_gradient_norm = 1,
    });
    defer optimizer.deinit();

    const before = try std.testing.allocator.alloc(f32, parameter_count);
    defer std.testing.allocator.free(before);
    try model.copyTrainableParameters(before);
    const result = try trainSequenceFull(
        std.testing.allocator,
        &model,
        &[_]u32{ 1, 2, 3, 4 },
        &optimizer,
    );
    try std.testing.expect(std.math.isFinite(result.loss));
    try std.testing.expect(std.math.isFinite(result.gradient_norm));
    try std.testing.expectEqual(@as(u64, 1), optimizer.step_count);

    const after = try std.testing.allocator.alloc(f32, parameter_count);
    defer std.testing.allocator.free(after);
    try model.copyTrainableParameters(after);
    try std.testing.expect(!std.mem.eql(f32, before, after));
    try std.testing.expect(!std.mem.eql(
        f32,
        before[model.embeddings.data.len..],
        after[model.embeddings.data.len..],
    ));
}

test "full causal trainer rejects sequences without next-token pairs" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8,
        .hidden_size = 4,
        .intermediate_size = 8,
        .layer_count = 1,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 9, 2);
    defer model.deinit();
    const count = try model.trainableParameterCount();
    var optimizer = try adamw_mod.AdamW.init(std.testing.allocator, count, .{});
    defer optimizer.deinit();
    try std.testing.expectError(
        error.SequenceTooShort,
        trainSequenceFull(std.testing.allocator, &model, &[_]u32{ 1 }, &optimizer),
    );
}

test "full causal trainer rejects output-head-only optimizer state" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8,
        .hidden_size = 4,
        .intermediate_size = 8,
        .layer_count = 1,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 9, 2);
    defer model.deinit();
    var optimizer = try adamw_mod.AdamW.init(
        std.testing.allocator,
        model.embeddings.data.len,
        .{},
    );
    defer optimizer.deinit();
    try std.testing.expectError(
        error.OptimizerParameterCountMismatch,
        trainSequenceFull(std.testing.allocator, &model, &[_]u32{ 1, 2 }, &optimizer),
    );
}


test "full causal trainer reduces loss on a tiny repeated sequence" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8,
        .hidden_size = 4,
        .intermediate_size = 8,
        .layer_count = 1,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 123, 2);
    defer model.deinit();
    const parameter_count = try model.trainableParameterCount();
    var optimizer = try adamw_mod.AdamW.init(std.testing.allocator, parameter_count, .{
        .learning_rate = 0.003,
        .weight_decay = 0,
        .max_gradient_norm = 1,
    });
    defer optimizer.deinit();

    const sequence = [_]u32{ 1, 2, 3, 4 };
    var initial_hidden = try model.forwardHidden(&sequence);
    var initial_loss: f64 = 0;
    for (0..sequence.len - 1) |position| {
        var sample = try objective.compute(
            std.testing.allocator,
            model.embeddings.data,
            config.vocab_size,
            initial_hidden.data[position * config.hidden_size ..][0..config.hidden_size],
            sequence[position + 1],
        );
        initial_loss += sample.loss;
        sample.deinit();
    }
    initial_hidden.deinit();
    initial_loss /= @as(f64, @floatFromInt(sequence.len - 1));

    for (0..24) |_| {
        _ = try trainSequenceFull(std.testing.allocator, &model, &sequence, &optimizer);
    }

    var final_hidden = try model.forwardHidden(&sequence);
    var final_loss: f64 = 0;
    for (0..sequence.len - 1) |position| {
        var sample = try objective.compute(
            std.testing.allocator,
            model.embeddings.data,
            config.vocab_size,
            final_hidden.data[position * config.hidden_size ..][0..config.hidden_size],
            sequence[position + 1],
        );
        final_loss += sample.loss;
        sample.deinit();
    }
    final_hidden.deinit();
    final_loss /= @as(f64, @floatFromInt(sequence.len - 1));

    try std.testing.expect(final_loss < initial_loss);
    try std.testing.expectEqual(@as(u64, 24), optimizer.step_count);
}


/// Scalar objective for checking a decoder block against the actual Transformer
/// forward implementation. The final RMSNorm is intentionally excluded: this
/// test isolates decoderLayerBackward's output boundary.
fn decoderBlockLossForTest(
    model: *const transformer_mod.Model,
    tokens: []const u32,
    upstream: []const f32,
) !f64 {
    var tape = try model.forwardTape(tokens);
    defer tape.deinit();
    var loss: f64 = 0;
    for (tape.final_norm_input.data, upstream) |value, gradient|
        loss += @as(f64, value) * @as(f64, gradient);
    return loss;
}

/// Checks the input derivative with one residual branch disabled at a time.
/// This separates attention/GQA/RoPE from the SwiGLU/RMSNorm path.
fn checkIsolatedDecoderBranchInputGradient(
    model: *transformer_mod.Model,
    tokens: []const u32,
    upstream: []const f32,
    isolate_attention: bool,
) !void {
    if (model.layers.len != 1 or model.config.hidden_size != 4 or tokens.len != 2)
        return error.InvalidDiagnosticModel;

    const layer = model.layers[0];
    var saved_attention_output: [16]f32 = undefined;
    var saved_down: [16]f32 = undefined;
    @memcpy(&saved_attention_output, layer.attention_output.weight.data);
    @memcpy(&saved_down, layer.down.weight.data);
    defer {
        @memcpy(layer.attention_output.weight.data, &saved_attention_output);
        @memcpy(layer.down.weight.data, &saved_down);
    }

    // Attention-only: remove the FFN residual branch.
    // SwiGLU-only: remove the attention residual branch.
    if (isolate_attention) {
        @memset(layer.down.weight.data, 0);
    } else {
        @memset(layer.attention_output.weight.data, 0);
    }

    var tape = try model.forwardTape(tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    var grad_input = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_attention_norm = [_]f32{ 0, 0, 0, 0 };
    var grad_attention_output = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_query = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_key = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_value = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_ffn_norm = [_]f32{ 0, 0, 0, 0 };
    var grad_gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_up = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_down = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };

    try backward.decoderLayerBackward(std.testing.allocator, .{
        .rows = 2,
        .hidden_size = 4,
        .intermediate_size = 4,
        .query_heads = 2,
        .kv_heads = 1,
        .head_dim = 2,
        .rope_theta = model.config.rope_theta,
        .epsilon = model.config.rms_norm_epsilon,
        .layer_input = tape.layer_inputs[0].data,
        .attention_norm_input = activations.attention_norm_input.data,
        .attention_norm_scale = layer.attention_norm,
        .q_rope = activations.q_rope.data,
        .k_rope = activations.k_rope.data,
        .v = activations.v.data,
        .attended = activations.attended.data,
        .attention_output_weights = layer.attention_output.weight.data,
        .query_weights = layer.query.weight.data,
        .key_weights = layer.key.weight.data,
        .value_weights = layer.value.weight.data,
        .ffn_residual_input = activations.ffn_residual_input.data,
        .ffn_norm_input = activations.ffn_norm_input.data,
        .ffn_norm_scale = layer.ffn_norm,
        .gate_pre = activations.gate_pre.data,
        .up_pre = activations.up_pre.data,
        .down_weights = layer.down.weight.data,
        .gate_weights = layer.gate.weight.data,
        .up_weights = layer.up.weight.data,
        .grad_output = upstream,
    }, .{
        .grad_input = &grad_input,
        .grad_attention_norm_scale = &grad_attention_norm,
        .grad_attention_output_weights = &grad_attention_output,
        .grad_query_weights = &grad_query,
        .grad_key_weights = &grad_key,
        .grad_value_weights = &grad_value,
        .grad_ffn_norm_scale = &grad_ffn_norm,
        .grad_gate_weights = &grad_gate,
        .grad_up_weights = &grad_up,
        .grad_down_weights = &grad_down,
    });

    try checkDecoderInputGradients(
        model, tape.layer_inputs[0].data, tokens.len, upstream,
        &grad_input, 0.01, 0.003,
    );
}

/// Compares decoderLayerBackward input gradients against direct perturbations
/// of every residual-stream position, independently of the embedding table.
/// Evaluates one decoder block from an explicit residual-stream input.
/// Unlike embedding perturbations, this changes exactly one layer-input scalar.
fn decoderBlockLossForInputTest(
    model: *const transformer_mod.Model,
    input_values: []const f32,
    rows: usize,
    upstream: []const f32,
) !f64 {
    const hidden: usize = model.config.hidden_size;
    if (input_values.len != rows * hidden or upstream.len != input_values.len or model.layers.len != 1)
        return error.ShapeMismatch;

    var layer_input = try tensor.Matrix.init(std.testing.allocator, rows, hidden);
    defer layer_input.deinit();
    @memcpy(layer_input.data, input_values);

    var activations = try model.recomputeLayerActivations(0, layer_input);
    defer activations.deinit();

    const layer = model.layers[0];
    var gate = try layer.gate.apply(activations.ffn_norm_input, model.tile);
    defer gate.deinit();
    var up = try layer.up.apply(activations.ffn_norm_input, model.tile);
    defer up.deinit();
    for (gate.data, up.data) |*g, u| g.* = tensor.silu(g.*) * u;
    var ffn = try layer.down.apply(gate, model.tile);
    defer ffn.deinit();

    var loss: f64 = 0;
    for (activations.ffn_residual_input.data, ffn.data, upstream) |residual, branch, gradient|
        loss += (@as(f64, residual) + branch) * gradient;
    return loss;
}

fn checkDecoderInputGradients(
    model: *transformer_mod.Model,
    layer_input: []const f32,
    rows: usize,
    upstream: []const f32,
    grad_input: []const f32,
    input_step: f32,
    tolerance: f64,
) !void {
    const hidden_size: usize = model.config.hidden_size;
    if (grad_input.len != rows * hidden_size or layer_input.len != rows * hidden_size)
        return error.ShapeMismatch;

    // Check every row independently: position 0 and position 1 are not
    // interchangeable because causal attention has a directional dependency.
    for (0..rows) |position| {
        for (0..hidden_size) |column| {
            const index = position * hidden_size + column;
            const original = layer_input[index];
            const plus_input = try std.testing.allocator.dupe(f32, layer_input);
            defer std.testing.allocator.free(plus_input);
            const minus_input = try std.testing.allocator.dupe(f32, layer_input);
            defer std.testing.allocator.free(minus_input);
            plus_input[index] = original + input_step;
            minus_input[index] = original - input_step;

            const plus = try decoderBlockLossForInputTest(model, plus_input, rows, upstream);
            const minus = try decoderBlockLossForInputTest(model, minus_input, rows, upstream);
            const numerical = (plus - minus) / (2.0 * @as(f64, input_step));
            const analytical = @as(f64, grad_input[index]);
            std.debug.print(
                "decoder layer-input gradient position={d} column={d}: analytical={d:.9}, numerical={d:.9}\\n",
                .{ position, column, analytical, numerical },
            );
            try std.testing.expectApproxEqAbs(analytical, numerical, tolerance);
        }
    }
}

test "recomputed decoder activations match the forward tape execution" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8, .hidden_size = 4, .intermediate_size = 4,
        .layer_count = 1, .attention_heads = 2, .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    var tape = try model.forwardTape(&tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    const layer = model.layers[0];
    var reference_norm = try tensor.Matrix.init(std.testing.allocator, 2, 4);
    defer reference_norm.deinit();
    try tensor.rmsNormRows(
        tape.layer_inputs[0], layer.attention_norm, config.rms_norm_epsilon, &reference_norm,
    );
    try std.testing.expectEqualSlices(f32, reference_norm.data, activations.attention_norm_input.data);

    var reference_q = try layer.query.apply(reference_norm, model.tile);
    defer reference_q.deinit();
    var reference_k = try layer.key.apply(reference_norm, model.tile);
    defer reference_k.deinit();
    var reference_v = try layer.value.apply(reference_norm, model.tile);
    defer reference_v.deinit();
    try tensor.applyRope(&reference_q, config.attention_heads, 0, config.rope_theta);
    try tensor.applyRope(&reference_k, config.key_value_heads, 0, config.rope_theta);
    try std.testing.expectEqualSlices(f32, reference_q.data, activations.q_rope.data);
    try std.testing.expectEqualSlices(f32, reference_k.data, activations.k_rope.data);
    try std.testing.expectEqualSlices(f32, reference_v.data, activations.v.data);

    var reference_attended = try transformer_mod.causalAttention(
        std.testing.allocator, reference_q, reference_k, reference_v,
        config.attention_heads, config.key_value_heads,
    );
    defer reference_attended.deinit();
    try std.testing.expectEqualSlices(f32, reference_attended.data, activations.attended.data);

    var projected = try layer.attention_output.apply(reference_attended, model.tile);
    defer projected.deinit();
    var reference_ffn_residual = try tensor.Matrix.init(std.testing.allocator, 2, 4);
    defer reference_ffn_residual.deinit();
    @memcpy(reference_ffn_residual.data, tape.layer_inputs[0].data);
    try tensor.addInPlace(&reference_ffn_residual, projected);
    try std.testing.expectEqualSlices(f32, reference_ffn_residual.data, activations.ffn_residual_input.data);

    var reference_ffn_norm = try tensor.Matrix.init(std.testing.allocator, 2, 4);
    defer reference_ffn_norm.deinit();
    try tensor.rmsNormRows(
        reference_ffn_residual, layer.ffn_norm, config.rms_norm_epsilon, &reference_ffn_norm,
    );
    try std.testing.expectEqualSlices(f32, reference_ffn_norm.data, activations.ffn_norm_input.data);

    var reference_gate = try layer.gate.apply(reference_ffn_norm, model.tile);
    defer reference_gate.deinit();
    var reference_up = try layer.up.apply(reference_ffn_norm, model.tile);
    defer reference_up.deinit();
    try std.testing.expectEqualSlices(f32, reference_gate.data, activations.gate_pre.data);
    try std.testing.expectEqualSlices(f32, reference_up.data, activations.up_pre.data);

    // Complete the independently reconstructed forward block and compare it
    // to the residual stream captured by forwardTape.
    for (reference_gate.data, reference_up.data) |*g, u| g.* = tensor.silu(g.*) * u;
    var reference_ffn = try layer.down.apply(reference_gate, model.tile);
    defer reference_ffn.deinit();
    try tensor.addInPlace(&reference_ffn_residual, reference_ffn);
    try std.testing.expectEqualSlices(f32, reference_ffn_residual.data, tape.final_norm_input.data);
}

test "finite-difference isolates attention residual branch input gradient" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8, .hidden_size = 4, .intermediate_size = 4,
        .layer_count = 1, .attention_heads = 2, .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{ 0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3 };
    try checkIsolatedDecoderBranchInputGradient(&model, &tokens, &upstream, true);
}

test "finite-difference isolates SwiGLU residual branch input gradient" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8, .hidden_size = 4, .intermediate_size = 4,
        .layer_count = 1, .attention_heads = 2, .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{ 0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3 };
    try checkIsolatedDecoderBranchInputGradient(&model, &tokens, &upstream, false);
}

test "finite-difference check validates full decoder block gradients end to end" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8,
        .hidden_size = 4,
        .intermediate_size = 4,
        .layer_count = 1,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();

    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{
        0.3, -0.2, 0.5, 0.1,
        -0.4, 0.6, 0.2, -0.3,
    };
    var tape = try model.forwardTape(&tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    var grad_input = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_attention_norm = [_]f32{ 0, 0, 0, 0 };
    var grad_attention_output = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_query = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_key = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_value = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_ffn_norm = [_]f32{ 0, 0, 0, 0 };
    var grad_gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_up = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_down = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };

    const layer = model.layers[0];
    try backward.decoderLayerBackward(std.testing.allocator, .{
        .rows = 2,
        .hidden_size = 4,
        .intermediate_size = 4,
        .query_heads = 2,
        .kv_heads = 1,
        .head_dim = 2,
        .rope_theta = config.rope_theta,
        .epsilon = config.rms_norm_epsilon,
        .layer_input = tape.layer_inputs[0].data,
        .attention_norm_input = activations.attention_norm_input.data,
        .attention_norm_scale = layer.attention_norm,
        .q_rope = activations.q_rope.data,
        .k_rope = activations.k_rope.data,
        .v = activations.v.data,
        .attended = activations.attended.data,
        .attention_output_weights = layer.attention_output.weight.data,
        .query_weights = layer.query.weight.data,
        .key_weights = layer.key.weight.data,
        .value_weights = layer.value.weight.data,
        .ffn_residual_input = activations.ffn_residual_input.data,
        .ffn_norm_input = activations.ffn_norm_input.data,
        .ffn_norm_scale = layer.ffn_norm,
        .gate_pre = activations.gate_pre.data,
        .up_pre = activations.up_pre.data,
        .down_weights = layer.down.weight.data,
        .gate_weights = layer.gate.weight.data,
        .up_weights = layer.up.weight.data,
        .grad_output = &upstream,
    }, .{
        .grad_input = &grad_input,
        .grad_attention_norm_scale = &grad_attention_norm,
        .grad_attention_output_weights = &grad_attention_output,
        .grad_query_weights = &grad_query,
        .grad_key_weights = &grad_key,
        .grad_value_weights = &grad_value,
        .grad_ffn_norm_scale = &grad_ffn_norm,
        .grad_gate_weights = &grad_gate,
        .grad_up_weights = &grad_up,
        .grad_down_weights = &grad_down,
    });

    // Check representative parameters from every trainable component. Two
    // sequence positions ensure causal attention's Q/K derivatives are active.
    const step: f32 = 0.001;
    const tolerance: f32 = 0.003;
    const checks = [_]struct {
        parameter: []f32,
        analytical: []const f32,
        index: usize,
    }{
        .{ .parameter = layer.attention_norm, .analytical = &grad_attention_norm, .index = 1 },
        .{ .parameter = layer.query.weight.data, .analytical = &grad_query, .index = 2 },
        .{ .parameter = layer.key.weight.data, .analytical = &grad_key, .index = 3 },
        .{ .parameter = layer.value.weight.data, .analytical = &grad_value, .index = 4 },
        .{ .parameter = layer.attention_output.weight.data, .analytical = &grad_attention_output, .index = 5 },
        .{ .parameter = layer.ffn_norm, .analytical = &grad_ffn_norm, .index = 2 },
        .{ .parameter = layer.gate.weight.data, .analytical = &grad_gate, .index = 6 },
        .{ .parameter = layer.up.weight.data, .analytical = &grad_up, .index = 7 },
        .{ .parameter = layer.down.weight.data, .analytical = &grad_down, .index = 8 },
    };
    for (checks) |check| {
        const original = check.parameter[check.index];
        check.parameter[check.index] = original + step;
        const plus = try decoderBlockLossForTest(&model, &tokens, &upstream);
        check.parameter[check.index] = original - step;
        const minus = try decoderBlockLossForTest(&model, &tokens, &upstream);
        check.parameter[check.index] = original;
        const numerical = (plus - minus) / (2 * step);
        try std.testing.expectApproxEqAbs(check.analytical[check.index], numerical, tolerance);
    }

    // Validate the derivative directly at the decoder input boundary,
    // perturbing each row/position independently rather than the tied embedding table.
    try checkDecoderInputGradients(
        &model, tape.layer_inputs[0].data, 2, &upstream,
        &grad_input, 0.01, @as(f64, tolerance),
    );
}


/// Re-evaluates the attention projection branch from a supplied normalized
/// residual stream. Used only by finite-difference diagnostics.
fn attentionProjectionLossForTest(
    model: *const transformer_mod.Model,
    normalized_values: []const f32,
    rows: usize,
    upstream: []const f32,
) !f64 {
    const layer = model.layers[0];
    var input = try tensor.Matrix.init(std.testing.allocator, rows, model.config.hidden_size);
    defer input.deinit();
    @memcpy(input.data, normalized_values);

    var q = try layer.query.apply(input, model.tile);
    defer q.deinit();
    var k = try layer.key.apply(input, model.tile);
    defer k.deinit();
    var v = try layer.value.apply(input, model.tile);
    defer v.deinit();
    try tensor.applyRope(&q, model.config.attention_heads, 0, model.config.rope_theta);
    try tensor.applyRope(&k, model.config.key_value_heads, 0, model.config.rope_theta);
    var attended = try transformer_mod.causalAttention(
        std.testing.allocator, q, k, v,
        model.config.attention_heads, model.config.key_value_heads,
    );
    defer attended.deinit();
    var output = try layer.attention_output.apply(attended, model.tile);
    defer output.deinit();

    var loss: f64 = 0;
    for (output.data, upstream) |value, gradient|
        loss += @as(f64, value) * gradient;
    return loss;
}

/// Re-evaluates the SwiGLU MLP from a supplied normalized residual stream.
fn swigluLossForTest(
    model: *const transformer_mod.Model,
    normalized_values: []const f32,
    rows: usize,
    upstream: []const f32,
) !f64 {
    const layer = model.layers[0];
    var input = try tensor.Matrix.init(std.testing.allocator, rows, model.config.hidden_size);
    defer input.deinit();
    @memcpy(input.data, normalized_values);

    var gate = try layer.gate.apply(input, model.tile);
    defer gate.deinit();
    var up = try layer.up.apply(input, model.tile);
    defer up.deinit();
    for (gate.data, up.data) |*g, u| g.* = tensor.silu(g.*) * u;
    var output = try layer.down.apply(gate, model.tile);
    defer output.deinit();

    var loss: f64 = 0;
    for (output.data, upstream) |value, gradient|
        loss += @as(f64, value) * gradient;
    return loss;
}

/// Re-evaluates residual + MLP(RMSNorm(residual)) for the complete FFN branch.
fn swigluResidualNormLossForTest(
    model: *const transformer_mod.Model,
    residual_values: []const f32,
    rows: usize,
    upstream: []const f32,
) !f64 {
    const layer = model.layers[0];
    var residual = try tensor.Matrix.init(std.testing.allocator, rows, model.config.hidden_size);
    defer residual.deinit();
    @memcpy(residual.data, residual_values);

    var normalized = try tensor.Matrix.init(std.testing.allocator, rows, model.config.hidden_size);
    defer normalized.deinit();
    try tensor.rmsNormRows(
        residual, layer.ffn_norm, model.config.rms_norm_epsilon, &normalized,
    );
    var gate = try layer.gate.apply(normalized, model.tile);
    defer gate.deinit();
    var up = try layer.up.apply(normalized, model.tile);
    defer up.deinit();
    for (gate.data, up.data) |*g, u| g.* = tensor.silu(g.*) * u;
    var branch = try layer.down.apply(gate, model.tile);
    defer branch.deinit();

    var loss: f64 = 0;
    for (residual.data, branch.data, upstream) |skip, value, gradient|
        loss += (@as(f64, skip) + value) * gradient;
    return loss;
}

const DiagnosticForward = enum { attention, swiglu, swiglu_residual_norm };

fn expectFiniteDifferenceInputGradient(
    model: *const transformer_mod.Model,
    kind: DiagnosticForward,
    upstream: []const f32,
    analytical: []const f32,
    original: []const f32,
    step: f32,
    tolerance: f64,
) !void {
    if (analytical.len != original.len) return error.ShapeMismatch;
    for (original, 0..) |value, index| {
        const plus = try std.testing.allocator.dupe(f32, original);
        defer std.testing.allocator.free(plus);
        const minus = try std.testing.allocator.dupe(f32, original);
        defer std.testing.allocator.free(minus);
        plus[index] = value + step;
        minus[index] = value - step;
        const loss_plus = switch (kind) {
            .attention => try attentionProjectionLossForTest(model, plus, 2, upstream),
            .swiglu => try swigluLossForTest(model, plus, 2, upstream),
            .swiglu_residual_norm => try swigluResidualNormLossForTest(model, plus, 2, upstream),
        };
        const loss_minus = switch (kind) {
            .attention => try attentionProjectionLossForTest(model, minus, 2, upstream),
            .swiglu => try swigluLossForTest(model, minus, 2, upstream),
            .swiglu_residual_norm => try swigluResidualNormLossForTest(model, minus, 2, upstream),
        };
        const numerical = (loss_plus - loss_minus) / (2.0 * @as(f64, step));
        try std.testing.expectApproxEqAbs(
            @as(f64, analytical[index]), numerical, tolerance,
        );
    }
}

test "finite-difference validates GQA attention projection gradient at normalized input boundary" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8, .hidden_size = 4, .intermediate_size = 4,
        .layer_count = 1, .attention_heads = 2, .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{ 0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3 };
    var tape = try model.forwardTape(&tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    var grad_input = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_output_weights = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_query = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_key = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_value = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    try backward.groupedAttentionProjectionBackward(
        std.testing.allocator,
        activations.attention_norm_input.data,
        activations.q_rope.data, activations.k_rope.data,
        activations.v.data, activations.attended.data,
        model.layers[0].attention_output.weight.data,
        model.layers[0].query.weight.data, model.layers[0].key.weight.data,
        model.layers[0].value.weight.data, &upstream,
        2, 4, 2, 1, 2, config.rope_theta,
        &grad_input, &grad_output_weights, &grad_query, &grad_key, &grad_value,
    );
    try expectFiniteDifferenceInputGradient(
        &model, .attention, &upstream, &grad_input,
        activations.attention_norm_input.data, 0.01, 0.003,
    );
}

test "finite-difference validates SwiGLU MLP gradient at normalized input boundary" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8, .hidden_size = 4, .intermediate_size = 4,
        .layer_count = 1, .attention_heads = 2, .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{ 0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3 };
    var tape = try model.forwardTape(&tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    var grad_input = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_up = grad_gate;
    var grad_down = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try backward.swigluMlpBackward(
        std.testing.allocator, activations.ffn_norm_input.data,
        activations.gate_pre.data, activations.up_pre.data,
        model.layers[0].down.weight.data, model.layers[0].gate.weight.data,
        model.layers[0].up.weight.data, &upstream, 2, 4, 4,
        &grad_input, &grad_gate, &grad_up, &grad_down,
    );
    try expectFiniteDifferenceInputGradient(
        &model, .swiglu, &upstream, &grad_input,
        activations.ffn_norm_input.data, 0.01, 0.003,
    );
}

test "finite-difference validates complete SwiGLU residual and RMSNorm input gradient" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8, .hidden_size = 4, .intermediate_size = 4,
        .layer_count = 1, .attention_heads = 2, .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{ 0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3 };
    var tape = try model.forwardTape(&tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    var grad_residual = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_scale = [_]f32{ 0, 0, 0, 0 };
    var grad_gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_up = grad_gate;
    var grad_down = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try backward.swigluMlpResidualNormBackward(
        std.testing.allocator,
        activations.ffn_residual_input.data,
        activations.ffn_norm_input.data,
        model.layers[0].ffn_norm,
        activations.gate_pre.data, activations.up_pre.data,
        model.layers[0].down.weight.data,
        model.layers[0].gate.weight.data, model.layers[0].up.weight.data,
        &upstream, 2, 4, 4, config.rms_norm_epsilon,
        &grad_residual, &grad_scale, &grad_gate, &grad_up, &grad_down,
    );
    try expectFiniteDifferenceInputGradient(
        &model, .swiglu_residual_norm, &upstream, &grad_residual,
        activations.ffn_residual_input.data, 0.01, 0.003,
    );
}


test "decoder backward composition matches FFN then attention branch outputs" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8,
        .hidden_size = 4,
        .intermediate_size = 4,
        .layer_count = 1,
        .attention_heads = 2,
        .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{ 0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3 };
    var tape = try model.forwardTape(&tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();

    const elements = tokens.len * config.hidden_size;
    const layer = model.layers[0];
    const grad_after_ffn = try std.testing.allocator.alloc(f32, elements);
    defer std.testing.allocator.free(grad_after_ffn);
    const grad_after_attention = try std.testing.allocator.alloc(f32, elements);
    defer std.testing.allocator.free(grad_after_attention);
    const grad_combined = try std.testing.allocator.alloc(f32, elements);
    defer std.testing.allocator.free(grad_combined);
    const grad_norm_scale = try std.testing.allocator.alloc(f32, config.hidden_size);
    defer std.testing.allocator.free(grad_norm_scale);
    const grad_gate = try std.testing.allocator.alloc(f32, config.hidden_size * config.intermediate_size);
    defer std.testing.allocator.free(grad_gate);
    const grad_up = try std.testing.allocator.alloc(f32, config.hidden_size * config.intermediate_size);
    defer std.testing.allocator.free(grad_up);
    const grad_down = try std.testing.allocator.alloc(f32, config.hidden_size * config.intermediate_size);
    defer std.testing.allocator.free(grad_down);
    const grad_attention_norm = try std.testing.allocator.alloc(f32, config.hidden_size);
    defer std.testing.allocator.free(grad_attention_norm);
    const grad_attention_output = try std.testing.allocator.alloc(f32, config.hidden_size * config.hidden_size);
    defer std.testing.allocator.free(grad_attention_output);
    const grad_query = try std.testing.allocator.alloc(f32, config.hidden_size * config.hidden_size);
    defer std.testing.allocator.free(grad_query);
    const grad_key = try std.testing.allocator.alloc(f32, config.key_value_heads * config.headDimension() * config.hidden_size);
    defer std.testing.allocator.free(grad_key);
    const grad_value = try std.testing.allocator.alloc(f32, config.key_value_heads * config.headDimension() * config.hidden_size);
    defer std.testing.allocator.free(grad_value);
    const grad_full_ffn_norm = try std.testing.allocator.alloc(f32, config.hidden_size);
    defer std.testing.allocator.free(grad_full_ffn_norm);
    const grad_full_gate = try std.testing.allocator.alloc(f32, config.hidden_size * config.intermediate_size);
    defer std.testing.allocator.free(grad_full_gate);
    const grad_full_up = try std.testing.allocator.alloc(f32, config.hidden_size * config.intermediate_size);
    defer std.testing.allocator.free(grad_full_up);
    const grad_full_down = try std.testing.allocator.alloc(f32, config.hidden_size * config.intermediate_size);
    defer std.testing.allocator.free(grad_full_down);

    @memset(grad_after_ffn, 0);
    @memset(grad_after_attention, 0);
    @memset(grad_combined, 0);
    @memset(grad_norm_scale, 0);
    @memset(grad_gate, 0);
    @memset(grad_up, 0);
    @memset(grad_down, 0);
    @memset(grad_attention_norm, 0);
    @memset(grad_attention_output, 0);
    @memset(grad_query, 0);
    @memset(grad_key, 0);
    @memset(grad_value, 0);
    @memset(grad_full_ffn_norm, 0);
    @memset(grad_full_gate, 0);
    @memset(grad_full_up, 0);
    @memset(grad_full_down, 0);

    try backward.swigluMlpResidualNormBackward(
        std.testing.allocator,
        activations.ffn_residual_input.data,
        activations.ffn_norm_input.data,
        layer.ffn_norm,
        activations.gate_pre.data,
        activations.up_pre.data,
        layer.down.weight.data,
        layer.gate.weight.data,
        layer.up.weight.data,
        &upstream,
        tokens.len,
        config.hidden_size,
        config.intermediate_size,
        config.rms_norm_epsilon,
        grad_after_ffn,
        grad_norm_scale,
        grad_gate,
        grad_up,
        grad_down,
    );

    try backward.groupedAttentionResidualNormBackward(
        std.testing.allocator,
        tape.layer_inputs[0].data,
        activations.attention_norm_input.data,
        layer.attention_norm,
        activations.q_rope.data,
        activations.k_rope.data,
        activations.v.data,
        activations.attended.data,
        layer.attention_output.weight.data,
        layer.query.weight.data,
        layer.key.weight.data,
        layer.value.weight.data,
        grad_after_ffn,
        tokens.len,
        config.hidden_size,
        config.attention_heads,
        config.key_value_heads,
        config.headDimension(),
        config.rope_theta,
        config.rms_norm_epsilon,
        grad_after_attention,
        grad_attention_norm,
        grad_attention_output,
        grad_query,
        grad_key,
        grad_value,
    );

    try backward.decoderLayerBackward(std.testing.allocator, .{
        .rows = tokens.len,
        .hidden_size = config.hidden_size,
        .intermediate_size = config.intermediate_size,
        .query_heads = config.attention_heads,
        .kv_heads = config.key_value_heads,
        .head_dim = config.headDimension(),
        .rope_theta = config.rope_theta,
        .epsilon = config.rms_norm_epsilon,
        .layer_input = tape.layer_inputs[0].data,
        .attention_norm_input = activations.attention_norm_input.data,
        .attention_norm_scale = layer.attention_norm,
        .q_rope = activations.q_rope.data,
        .k_rope = activations.k_rope.data,
        .v = activations.v.data,
        .attended = activations.attended.data,
        .attention_output_weights = layer.attention_output.weight.data,
        .query_weights = layer.query.weight.data,
        .key_weights = layer.key.weight.data,
        .value_weights = layer.value.weight.data,
        .ffn_residual_input = activations.ffn_residual_input.data,
        .ffn_norm_input = activations.ffn_norm_input.data,
        .ffn_norm_scale = layer.ffn_norm,
        .gate_pre = activations.gate_pre.data,
        .up_pre = activations.up_pre.data,
        .down_weights = layer.down.weight.data,
        .gate_weights = layer.gate.weight.data,
        .up_weights = layer.up.weight.data,
        .grad_output = &upstream,
    }, .{
        .grad_input = grad_combined,
        .grad_attention_norm_scale = grad_attention_norm,
        .grad_attention_output_weights = grad_attention_output,
        .grad_query_weights = grad_query,
        .grad_key_weights = grad_key,
        .grad_value_weights = grad_value,
        .grad_ffn_norm_scale = grad_full_ffn_norm,
        .grad_gate_weights = grad_full_gate,
        .grad_up_weights = grad_full_up,
        .grad_down_weights = grad_full_down,
    });

    for (grad_combined, grad_after_attention) |combined, sequential|
        try std.testing.expectApproxEqAbs(sequential, combined, 0.000001);
}


/// Evaluates every RMSNorm input-gradient element without stopping at the
/// first mismatch. Returns the maximum absolute error for this finite-difference
/// step so multiple step sizes can be compared.
fn checkRmsNormInputGradientForTest(
    residual_values: []const f32,
    scale: []const f32,
    upstream: []const f32,
    rows: usize,
    hidden: usize,
    epsilon: f32,
    analytical: []const f32,
    step: f32,
    label: []const u8,
) !f64 {
    if (residual_values.len != rows * hidden or upstream.len != residual_values.len or
        analytical.len != residual_values.len or scale.len != hidden)
        return error.ShapeMismatch;
    if (!(step > 0)) return error.InvalidFiniteDifferenceStep;

    var plus_values = try std.testing.allocator.dupe(f32, residual_values);
    defer std.testing.allocator.free(plus_values);
    var minus_values = try std.testing.allocator.dupe(f32, residual_values);
    defer std.testing.allocator.free(minus_values);
    var plus_input = try tensor.Matrix.init(std.testing.allocator, rows, hidden);
    defer plus_input.deinit();
    var minus_input = try tensor.Matrix.init(std.testing.allocator, rows, hidden);
    defer minus_input.deinit();
    var plus_norm = try tensor.Matrix.init(std.testing.allocator, rows, hidden);
    defer plus_norm.deinit();
    var minus_norm = try tensor.Matrix.init(std.testing.allocator, rows, hidden);
    defer minus_norm.deinit();

    var max_error: f64 = 0;
    var max_error_index: usize = 0;
    for (residual_values, 0..) |original, index| {
        plus_values[index] = original + step;
        minus_values[index] = original - step;
        @memcpy(plus_input.data, plus_values);
        @memcpy(minus_input.data, minus_values);
        try tensor.rmsNormRows(plus_input, scale, epsilon, &plus_norm);
        try tensor.rmsNormRows(minus_input, scale, epsilon, &minus_norm);

        var plus_loss: f64 = 0;
        var minus_loss: f64 = 0;
        for (plus_norm.data, upstream) |value, gradient|
            plus_loss += @as(f64, value) * gradient;
        for (minus_norm.data, upstream) |value, gradient|
            minus_loss += @as(f64, value) * gradient;
        const numerical = (plus_loss - minus_loss) / (2.0 * @as(f64, step));
        const expected = @as(f64, analytical[index]);
        const absolute_error = @abs(expected - numerical);
        std.debug.print(
            "RMSNorm {s} step={d:.3} index={d}: analytical={d:.9}, numerical={d:.9}, abs_error={d:.9}\\n",
            .{ label, step, index, expected, numerical, absolute_error },
        );
        if (absolute_error > max_error) {
            max_error = absolute_error;
            max_error_index = index;
        }
        plus_values[index] = original;
        minus_values[index] = original;
    }
    std.debug.print(
        "RMSNorm SUMMARY {s} step={d:.3}: max_abs_error={d:.9} at index={d}\\n",
        .{ label, step, max_error, max_error_index },
    );
    return max_error;
}

test "RMSNorm chain rule matches actual attention and SwiGLU upstream gradients" {
    const config = transformer_mod.ModelConfig{
        .vocab_size = 8, .hidden_size = 4, .intermediate_size = 4,
        .layer_count = 1, .attention_heads = 2, .key_value_heads = 1,
        .context_length = 4,
    };
    var model = try transformer_mod.Model.init(std.testing.allocator, config, 831, 2);
    defer model.deinit();
    const tokens = [_]u32{ 1, 2 };
    const upstream = [_]f32{ 0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3 };
    var tape = try model.forwardTape(&tokens);
    defer tape.deinit();
    var activations = try model.recomputeLayerActivations(0, tape.layer_inputs[0]);
    defer activations.deinit();
    const layer = model.layers[0];

    // Diagnostic A: actual attention projection backward -> attention RMSNorm.
    var attention_norm_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var attention_output_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var query_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var key_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var value_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    try backward.groupedAttentionProjectionBackward(
        std.testing.allocator,
        activations.attention_norm_input.data,
        activations.q_rope.data,
        activations.k_rope.data,
        activations.v.data,
        activations.attended.data,
        layer.attention_output.weight.data,
        layer.query.weight.data,
        layer.key.weight.data,
        layer.value.weight.data,
        &upstream,
        2, 4, 2, 1, 2, config.rope_theta,
        &attention_norm_gradient,
        &attention_output_gradient,
        &query_gradient,
        &key_gradient,
        &value_gradient,
    );
    var attention_input_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var attention_scale_gradient = [_]f32{ 0, 0, 0, 0 };
    try backward.rmsNormRowsBackward(
        tape.layer_inputs[0].data, layer.attention_norm, &attention_norm_gradient,
        2, 4, config.rms_norm_epsilon,
        &attention_input_gradient, &attention_scale_gradient,
    );
    const attention_error_small = try checkRmsNormInputGradientForTest(
        tape.layer_inputs[0].data, layer.attention_norm, &attention_norm_gradient,
        2, 4, config.rms_norm_epsilon, &attention_input_gradient, 0.01, "attention",
    );
    const attention_error_large = try checkRmsNormInputGradientForTest(
        tape.layer_inputs[0].data, layer.attention_norm, &attention_norm_gradient,
        2, 4, config.rms_norm_epsilon, &attention_input_gradient, 0.05, "attention",
    );
    try std.testing.expect(@min(attention_error_small, attention_error_large) <= 0.003);

    // Diagnostic B: actual SwiGLU MLP backward -> FFN RMSNorm.
    var ffn_norm_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var gate_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var up_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var down_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try backward.swigluMlpBackward(
        std.testing.allocator,
        activations.ffn_norm_input.data,
        activations.gate_pre.data,
        activations.up_pre.data,
        layer.down.weight.data,
        layer.gate.weight.data,
        layer.up.weight.data,
        &upstream,
        2, 4, 4,
        &ffn_norm_gradient,
        &gate_gradient,
        &up_gradient,
        &down_gradient,
    );
    var ffn_input_gradient = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var ffn_scale_gradient = [_]f32{ 0, 0, 0, 0 };
    try backward.rmsNormRowsBackward(
        activations.ffn_residual_input.data, layer.ffn_norm, &ffn_norm_gradient,
        2, 4, config.rms_norm_epsilon,
        &ffn_input_gradient, &ffn_scale_gradient,
    );
    const ffn_error_small = try checkRmsNormInputGradientForTest(
        activations.ffn_residual_input.data, layer.ffn_norm, &ffn_norm_gradient,
        2, 4, config.rms_norm_epsilon, &ffn_input_gradient, 0.01, "SwiGLU",
    );
    const ffn_error_large = try checkRmsNormInputGradientForTest(
        activations.ffn_residual_input.data, layer.ffn_norm, &ffn_norm_gradient,
        2, 4, config.rms_norm_epsilon, &ffn_input_gradient, 0.05, "SwiGLU",
    );
    try std.testing.expect(@min(ffn_error_small, ffn_error_large) <= 0.003);
}
