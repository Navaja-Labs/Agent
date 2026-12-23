//! Autoregressive generation for NVB causal models.
//! V1 recomputes the full prompt at each step. A KV cache is a later runtime
//! optimization; correctness and bounded context are implemented here.
const std = @import("std");
const transformer = @import("transformer");
const tokenizer_mod = @import("tokenizer");

pub const GenerationConfig = struct {
    max_new_tokens: usize = 128,
    temperature: f32 = 0.0, // 0 = greedy
    seed: u64 = 0x4e564247454e5631,
};

pub fn generate(
    allocator: std.mem.Allocator,
    model: *const transformer.Model,
    tokenizer: tokenizer_mod.Tokenizer,
    prompt: []const u8,
    options: GenerationConfig,
) ![]u8 {
    if (options.temperature < 0 or !std.math.isFinite(options.temperature))
        return error.InvalidTemperature;

    const initial = try tokenizer.encode(prompt, true, false);
    defer allocator.free(initial);
    if (initial.len == 0 or initial.len > @as(usize, model.config.context_length))
        return error.PromptExceedsContext;

    const requested = try std.math.add(usize, initial.len, options.max_new_tokens);
    const capacity = @min(requested, @as(usize, model.config.context_length));
    const token_buffer = try allocator.alloc(u32, capacity);
    defer allocator.free(token_buffer);
    @memcpy(token_buffer[0..initial.len], initial);
    var token_count = initial.len;
    var rng = if (options.seed == 0) @as(u64, 0x4e564247454e5631) else options.seed;

    var step: usize = 0;
    while (step < options.max_new_tokens and token_count < capacity) : (step += 1) {
        const logits = try model.forward(token_buffer[0..token_count]);
        defer allocator.free(logits);
        const next = try sample(logits, options.temperature, &rng);
        if (next == tokenizer_mod.eos_id) break;
        token_buffer[token_count] = next;
        token_count += 1;
    }
    return tokenizer.decode(token_buffer[0..token_count]);
}

fn sample(logits: []const f32, temperature: f32, state: *u64) !u32 {
    if (logits.len == 0) return error.EmptyLogits;
    for (logits) |value| {
        if (!std.math.isFinite(value)) return error.InvalidLogit;
    }
    if (temperature == 0) {
        var best: usize = 0;
        for (logits[1..], 1..) |value, index| {
            if (value > logits[best]) best = index;
        }
        return @intCast(best);
    }

    var maximum = logits[0] / temperature;
    for (logits[1..]) |value| maximum = @max(maximum, value / temperature);
    var total: f64 = 0;
    for (logits) |value| total += @exp(@as(f64, @floatCast(value / temperature - maximum)));
    if (!(total > 0) or !std.math.isFinite(total)) return error.InvalidDistribution;

    state.* ^= state.* << 13;
    state.* ^= state.* >> 7;
    state.* ^= state.* << 17;
    const unit = @as(f64, @floatFromInt(state.* >> 11)) / 9_007_199_254_740_992.0;
    const target = unit * total;
    var cumulative: f64 = 0;
    for (logits, 0..) |value, index| {
        cumulative += @exp(@as(f64, @floatCast(value / temperature - maximum)));
        if (target < cumulative) return @intCast(index);
    }
    return @intCast(logits.len - 1);
}

test "sampler rejects non-finite logits" {
    var seed: u64 = 1;
    try std.testing.expectError(error.InvalidLogit, sample(&[_]f32{ 0, std.math.nan(f32) }, 0, &seed));
    try std.testing.expectError(error.InvalidLogit, sample(&[_]f32{ 0, std.math.inf(f32) }, 0.7, &seed));
}

test "greedy sampler selects the largest logit" {
    var seed: u64 = 1;
    try std.testing.expectEqual(@as(u32, 1), try sample(&[_]f32{ -1, 4, 2 }, 0, &seed));
}

test "autoregressive generation runs with a tiny local model" {
    const config = transformer.ModelConfig{
        .vocab_size = 259,
        .hidden_size = 8,
        .intermediate_size = 16,
        .layer_count = 1,
        .attention_heads = 2,
        .key_value_heads = 2,
        .context_length = 12,
    };
    try config.validate();
    var model = try transformer.Model.init(std.testing.allocator, config, 42, 4);
    defer model.deinit();
    var tokenizer = try tokenizer_mod.Tokenizer.init(std.testing.allocator, 259, &.{});
    defer tokenizer.deinit();
    const result = try generate(std.testing.allocator, &model, tokenizer, "hi", .{
        .max_new_tokens = 2,
        .temperature = 0,
    });
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.startsWith(u8, result, "hi"));
}
