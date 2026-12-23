//! Integrated causal language-model training entry point.
//! Current scope: tied output-embedding head only. Transformer block gradients
//! are deliberately not claimed until the complete activation tape is present.
const std = @import("std");
const transformer_mod = @import("transformer");
const objective = @import("objective");
const adamw_mod = @import("adamw");

pub const StepResult = objective.StepResult;

/// Trains the tied vocabulary matrix against every next-token target in a
/// sequence. Uses checkpointed forward execution; this stage still updates
/// only the shared embedding/output matrix, not the Transformer blocks.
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
        allocator,
        model.embeddings.data,
        vocab,
        hidden_size,
        hidden_batch,
        targets,
        optimizer,
    );
}

test "causal sequence trainer updates tied output embedding matrix" {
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
    var optimizer = try adamw_mod.AdamW.init(std.testing.allocator, model.embeddings.data.len, .{
        .learning_rate = 0.01,
        .weight_decay = 0,
        .max_gradient_norm = 0,
    });
    defer optimizer.deinit();
    const before = try std.testing.allocator.dupe(f32, model.embeddings.data);
    defer std.testing.allocator.free(before);
    const result = try trainSequenceOutputHead(std.testing.allocator, &model, &[_]u32{ 1, 2, 3, 4 }, &optimizer);
    try std.testing.expect(std.math.isFinite(result.loss));
    try std.testing.expectEqual(@as(u64, 1), optimizer.step_count);
    try std.testing.expect(!std.mem.eql(f32, before, model.embeddings.data));
}

test "causal sequence trainer rejects sequences without next-token pairs" {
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
    var optimizer = try adamw_mod.AdamW.init(std.testing.allocator, model.embeddings.data.len, .{});
    defer optimizer.deinit();
    try std.testing.expectError(
        error.SequenceTooShort,
        trainSequenceOutputHead(std.testing.allocator, &model, &[_]u32{ 1 }, &optimizer),
    );
}
