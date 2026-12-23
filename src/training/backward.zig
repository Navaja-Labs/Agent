//! Backward kernels for NVB Transformer V1.
//! These are allocation-free primitive derivatives (except causal attention's
//! scratch buffers). They are building blocks, not yet a complete model tape.
const std = @import("std");

pub fn rmsNormBackward(
    input: []const f32,
    scale: []const f32,
    grad_output: []const f32,
    epsilon: f32,
    grad_input: []f32,
    grad_scale: []f32,
) !void {
    if (input.len == 0 or input.len != scale.len or input.len != grad_output.len or
        input.len != grad_input.len or input.len != grad_scale.len)
        return error.ShapeMismatch;
    if (!(epsilon > 0) or !std.math.isFinite(epsilon)) return error.InvalidEpsilon;

    var square_sum: f64 = 0;
    for (input) |x| square_sum += @as(f64, x) * @as(f64, x);
    const count: f64 = @floatFromInt(input.len);
    const inverse = 1.0 / @sqrt(square_sum / count + epsilon);
    var projection: f64 = 0;
    for (input, scale, grad_output) |x, gamma, dy| {
        if (!std.math.isFinite(x) or !std.math.isFinite(gamma) or !std.math.isFinite(dy))
            return error.NonFiniteTrainingValue;
        projection += @as(f64, dy) * @as(f64, gamma) * @as(f64, x);
    }
    const correction = inverse * inverse * inverse * projection / count;
    for (input, scale, grad_output, grad_input, grad_scale) |x, gamma, dy, *dx, *dgamma| {
        dx.* = @floatCast(inverse * @as(f64, gamma) * @as(f64, dy) - @as(f64, x) * correction);
        dgamma.* += dy * x * @as(f32, @floatCast(inverse));
    }
}

pub fn siluBackward(input: f32, grad_output: f32) f32 {
    const sigmoid = 1.0 / (1.0 + @exp(-input));
    return grad_output * sigmoid * (1.0 + input * (1.0 - sigmoid));
}

/// Backward for y = SiLU(gate) * up, elementwise.
pub fn swigluBackward(gate: []const f32, up: []const f32, grad_output: []const f32, grad_gate: []f32, grad_up: []f32) !void {
    if (gate.len == 0 or gate.len != up.len or gate.len != grad_output.len or
        gate.len != grad_gate.len or gate.len != grad_up.len)
        return error.ShapeMismatch;
    for (gate, up, grad_output, grad_gate, grad_up) |g, u, dy, *dg, *du| {
        if (!std.math.isFinite(g) or !std.math.isFinite(u) or !std.math.isFinite(dy))
            return error.NonFiniteTrainingValue;
        const sigmoid = 1.0 / (1.0 + @exp(-g));
        const silu = g * sigmoid;
        dg.* = dy * u * sigmoid * (1.0 + g * (1.0 - sigmoid));
        du.* = dy * silu;
    }
}

/// Residual y = x + branch. Both paths receive the upstream gradient.
pub fn residualBackward(grad_output: []const f32, grad_input: []f32, grad_branch: []f32) !void {
    if (grad_output.len == 0 or grad_output.len != grad_input.len or grad_output.len != grad_branch.len)
        return error.ShapeMismatch;
    for (grad_output, grad_input, grad_branch) |dy, *dx, *db| {
        dx.* += dy;
        db.* += dy;
    }
}

/// Applies the transpose of the RoPE rotation to an already transformed gradient.
pub fn ropeBackward(grad: []f32, heads: usize, theta: f32, position_offset: usize) !void {
    if (heads == 0 or grad.len == 0 or grad.len % heads != 0 or !(theta > 0))
        return error.InvalidRopeShape;
    const head_dim = grad.len / heads;
    if (head_dim % 2 != 0) return error.InvalidRopeShape;
    for (0..heads) |head| {
        const base = head * head_dim;
        var pair: usize = 0;
        while (pair < head_dim / 2) : (pair += 1) {
            const exponent = @as(f32, @floatFromInt(2 * pair)) / @as(f32, @floatFromInt(head_dim));
            const frequency = 1.0 / @exp(@log(theta) * exponent);
            const angle = @as(f32, @floatFromInt(position_offset)) * frequency;
            const cosine = @cos(angle);
            const sine = @sin(angle);
            const gx = grad[base + 2 * pair];
            const gy = grad[base + 2 * pair + 1];
            grad[base + 2 * pair] = gx * cosine + gy * sine;
            grad[base + 2 * pair + 1] = -gx * sine + gy * cosine;
        }
    }
}

/// Accumulates token-row gradients into a shared [vocabulary, hidden] embedding.
pub fn embeddingBackward(
    token_ids: []const u32,
    grad_hidden: []const f32,
    hidden_size: usize,
    vocabulary_size: usize,
    grad_embeddings: []f32,
) !void {
    if (hidden_size == 0 or token_ids.len == 0 or
        grad_hidden.len != token_ids.len * hidden_size or
        grad_embeddings.len != vocabulary_size * hidden_size)
        return error.ShapeMismatch;
    for (token_ids, 0..) |id, position| {
        if (id >= vocabulary_size) return error.TokenOutOfRange;
        const dst = grad_embeddings[@as(usize, id) * hidden_size ..][0..hidden_size];
        const src = grad_hidden[position * hidden_size ..][0..hidden_size];
        for (dst, src) |*d, s| d.* += s;
    }
}

/// Single-head causal scaled-dot-product attention backward.
/// q, k, v and grad_output are row-major [sequence, head_dimension].
/// Gradient buffers are zeroed by the caller and receive accumulated gradients.
pub fn causalAttentionBackward(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    sequence: usize,
    head_dim: usize,
    grad_output: []const f32,
    grad_q: []f32,
    grad_k: []f32,
    grad_v: []f32,
) !void {
    const elements = try std.math.mul(usize, sequence, head_dim);
    if (sequence == 0 or head_dim == 0 or q.len != elements or k.len != elements or
        v.len != elements or grad_output.len != elements or grad_q.len != elements or
        grad_k.len != elements or grad_v.len != elements)
        return error.ShapeMismatch;

    const probabilities = try allocator.alloc(f32, sequence);
    defer allocator.free(probabilities);
    const grad_probabilities = try allocator.alloc(f32, sequence);
    defer allocator.free(grad_probabilities);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    for (0..sequence) |position| {
        const qrow = q[position * head_dim ..][0..head_dim];
        const dy = grad_output[position * head_dim ..][0..head_dim];
        var maximum: f32 = -std.math.inf(f32);
        for (0..position + 1) |key_pos| {
            const krow = k[key_pos * head_dim ..][0..head_dim];
            var dot: f32 = 0;
            for (qrow, krow) |a, b| dot += a * b;
            probabilities[key_pos] = dot * scale;
            maximum = @max(maximum, probabilities[key_pos]);
        }
        var sum: f64 = 0;
        for (probabilities[0 .. position + 1]) |*score| {
            score.* = @floatCast(@exp(@as(f64, score.* - maximum)));
            sum += @as(f64, score.*);
        }
        for (probabilities[0 .. position + 1]) |*p| p.* = @floatCast(@as(f64, p.*) / sum);

        var weighted_gradient: f64 = 0;
        for (0..position + 1) |key_pos| {
            const vrow = v[key_pos * head_dim ..][0..head_dim];
            var dot: f64 = 0;
            for (dy, vrow) |a, b| dot += @as(f64, a) * b;
            grad_probabilities[key_pos] = @floatCast(dot);
            weighted_gradient += @as(f64, probabilities[key_pos]) * dot;
            const gv = grad_v[key_pos * head_dim ..][0..head_dim];
            for (gv, dy) |*dst, upstream| dst.* += probabilities[key_pos] * upstream;
        }
        const gq = grad_q[position * head_dim ..][0..head_dim];
        for (0..position + 1) |key_pos| {
            const p = probabilities[key_pos];
            const ds = p * (grad_probabilities[key_pos] - @as(f32, @floatCast(weighted_gradient)));
            const krow = k[key_pos * head_dim ..][0..head_dim];
            const gk = grad_k[key_pos * head_dim ..][0..head_dim];
            for (0..head_dim) |d| {
                gq[d] += ds * scale * krow[d];
                gk[d] += ds * scale * qrow[d];
            }
        }
    }
}

/// Grouped-query causal attention backward.
/// Q/dQ use [sequence, query_heads * head_dim]; K/V and their gradients
/// use [sequence, kv_heads * head_dim]. Query heads in each group share
/// the same KV head, so dK/dV accumulate contributions from every query head.
pub fn groupedCausalAttentionBackward(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    sequence: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    grad_output: []const f32,
    grad_q: []f32,
    grad_k: []f32,
    grad_v: []f32,
) !void {
    if (sequence == 0 or query_heads == 0 or kv_heads == 0 or head_dim == 0 or
        query_heads % kv_heads != 0)
        return error.InvalidAttentionShape;
    const q_width = try std.math.mul(usize, query_heads, head_dim);
    const kv_width = try std.math.mul(usize, kv_heads, head_dim);
    const q_count = try std.math.mul(usize, sequence, q_width);
    const kv_count = try std.math.mul(usize, sequence, kv_width);
    if (q.len != q_count or grad_output.len != q_count or grad_q.len != q_count or
        k.len != kv_count or v.len != kv_count or grad_k.len != kv_count or grad_v.len != kv_count)
        return error.ShapeMismatch;

    const probabilities = try allocator.alloc(f32, sequence);
    defer allocator.free(probabilities);
    const grad_probabilities = try allocator.alloc(f32, sequence);
    defer allocator.free(grad_probabilities);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const group_size = query_heads / kv_heads;

    for (0..sequence) |position| {
        for (0..query_heads) |query_head| {
            const kv_head = query_head / group_size;
            const q_offset = position * q_width + query_head * head_dim;
            const qrow = q[q_offset ..][0..head_dim];
            const dy = grad_output[q_offset ..][0..head_dim];
            var maximum: f32 = -std.math.inf(f32);
            for (0..position + 1) |key_position| {
                const k_offset = key_position * kv_width + kv_head * head_dim;
                const krow = k[k_offset ..][0..head_dim];
                var dot: f32 = 0;
                for (qrow, krow) |a, b| dot += a * b;
                probabilities[key_position] = dot * scale;
                maximum = @max(maximum, probabilities[key_position]);
            }
            var exponential_sum: f64 = 0;
            for (probabilities[0 .. position + 1]) |*score| {
                score.* = @floatCast(@exp(@as(f64, score.* - maximum)));
                exponential_sum += @as(f64, score.*);
            }
            for (probabilities[0 .. position + 1]) |*probability|
                probability.* = @floatCast(@as(f64, probability.*) / exponential_sum);

            var weighted_gradient: f64 = 0;
            for (0..position + 1) |key_position| {
                const kv_offset = key_position * kv_width + kv_head * head_dim;
                const vrow = v[kv_offset ..][0..head_dim];
                var dot: f64 = 0;
                for (dy, vrow) |a, b| dot += @as(f64, a) * b;
                grad_probabilities[key_position] = @floatCast(dot);
                weighted_gradient += @as(f64, probabilities[key_position]) * dot;
                const gv = grad_v[kv_offset ..][0..head_dim];
                for (gv, dy) |*dst, upstream| dst.* += probabilities[key_position] * upstream;
            }

            const gq = grad_q[q_offset ..][0..head_dim];
            for (0..position + 1) |key_position| {
                const kv_offset = key_position * kv_width + kv_head * head_dim;
                const p = probabilities[key_position];
                const ds = p * (grad_probabilities[key_position] - @as(f32, @floatCast(weighted_gradient)));
                const krow = k[kv_offset ..][0..head_dim];
                const gk = grad_k[kv_offset ..][0..head_dim];
                for (0..head_dim) |d| {
                    gq[d] += ds * scale * krow[d];
                    gk[d] += ds * scale * qrow[d];
                }
            }
        }
    }
}

/// Backward for a bias-free dense layer Y = X * transpose(W).
/// X=[rows,input], W=[output,input], dY=[rows,output].
/// dX and dW are accumulated into caller-zeroed buffers.
pub fn denseBackward(
    input: []const f32,
    weights: []const f32,
    grad_output: []const f32,
    rows: usize,
    input_size: usize,
    output_size: usize,
    grad_input: []f32,
    grad_weights: []f32,
) !void {
    const input_count = try std.math.mul(usize, rows, input_size);
    const weight_count = try std.math.mul(usize, output_size, input_size);
    const output_count = try std.math.mul(usize, rows, output_size);
    if (rows == 0 or input_size == 0 or output_size == 0 or
        input.len != input_count or weights.len != weight_count or
        grad_output.len != output_count or grad_input.len != input_count or
        grad_weights.len != weight_count)
        return error.ShapeMismatch;
    for (0..rows) |row| {
        for (0..output_size) |out| {
            const upstream = grad_output[row * output_size + out];
            if (!std.math.isFinite(upstream)) return error.NonFiniteTrainingValue;
            for (0..input_size) |column| {
                const weight_index = out * input_size + column;
                const input_index = row * input_size + column;
                grad_input[input_index] += upstream * weights[weight_index];
                grad_weights[weight_index] += upstream * input[input_index];
            }
        }
    }
}

test "dense backward accumulates input and weight gradients" {
    const input = [_]f32{ 1, 2 };
    const weights = [_]f32{ 2, 0, 0, 3 };
    const dy = [_]f32{ 1, 2 };
    var dx = [_]f32{ 0, 0 };
    var dw = [_]f32{ 0, 0, 0, 0 };
    try denseBackward(&input, &weights, &dy, 1, 2, 2, &dx, &dw);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 2, 6 }, &dx);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 2, 4 }, &dw);
}

test "RMSNorm backward produces finite gradients" {
    const x = [_]f32{ 3, 4 };
    const gamma = [_]f32{ 1, 1 };
    const dy = [_]f32{ 1, -1 };
    var dx = [_]f32{ 0, 0 };
    var dg = [_]f32{ 0, 0 };
    try rmsNormBackward(&x, &gamma, &dy, 0.00001, &dx, &dg);
    for (dx) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expect(dg[0] > 0 and dg[1] < 0);
}

test "SwiGLU backward differentiates both branches" {
    const gate = [_]f32{ 0.5, -0.5 };
    const up = [_]f32{ 2, 3 };
    const dy = [_]f32{ 1, 1 };
    var dg = [_]f32{ 0, 0 };
    var du = [_]f32{ 0, 0 };
    try swigluBackward(&gate, &up, &dy, &dg, &du);
    try std.testing.expect(dg[0] > 0 and du[0] > 0);
    try std.testing.expect(du[1] < 0);
}

test "residual backward propagates gradient to both branches" {
    const dy = [_]f32{ 2, -3 };
    var dx = [_]f32{ 1, 1 };
    var db = [_]f32{ 0, 0 };
    try residualBackward(&dy, &dx, &db);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 3, -2 }, &dx);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 2, -3 }, &db);
}

test "RoPE backward is inverse rotation for one head" {
    var grad = [_]f32{ 1, 2, 3, 4 };
    const original = grad;
    try ropeBackward(&grad, 1, 10_000, 0);
    try std.testing.expectEqualSlices(f32, &original, &grad);
}

test "embedding backward accumulates repeated token ids" {
    const ids = [_]u32{ 1, 1, 2 };
    const upstream = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var gradients = [_]f32{ 0, 0, 0, 0, 0, 0 };
    try embeddingBackward(&ids, &upstream, 2, 3, &gradients);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 0, 0, 4, 6, 5, 6 }, &gradients);
}

test "causal attention backward produces finite accumulated gradients" {
    const q = [_]f32{ 1, 0, 0, 1 };
    const k = [_]f32{ 1, 0, 0, 1 };
    const v = [_]f32{ 1, 2, 3, 4 };
    const dy = [_]f32{ 1, 1, 1, 1 };
    var dq = [_]f32{ 0, 0, 0, 0 };
    var dk = [_]f32{ 0, 0, 0, 0 };
    var dv = [_]f32{ 0, 0, 0, 0 };
    try causalAttentionBackward(std.testing.allocator, &q, &k, &v, 2, 2, &dy, &dq, &dk, &dv);
    for (dq) |value| try std.testing.expect(std.math.isFinite(value));
    for (dk) |value| try std.testing.expect(std.math.isFinite(value));
    for (dv) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expect(dv[0] > 0 and dv[2] > 0);
}

test "GQA backward accumulates shared KV-head gradients" {
    const q = [_]f32{ 1, 0 };
    const k = [_]f32{ 1 };
    const v = [_]f32{ 2 };
    const dy = [_]f32{ 1, 1 };
    var dq = [_]f32{ 0, 0 };
    var dk = [_]f32{ 0 };
    var dv = [_]f32{ 0 };
    try groupedCausalAttentionBackward(
        std.testing.allocator, &q, &k, &v, 1, 2, 1, 1,
        &dy, &dq, &dk, &dv,
    );
    try std.testing.expectEqual(@as(f32, 2), dv[0]);
    try std.testing.expect(std.math.isFinite(dk[0]));
    for (dq) |value| try std.testing.expect(std.math.isFinite(value));
}


/// Row-wise RMSNorm backward for matrices [rows, hidden].
/// Computes exact input and scale gradients; both destination buffers are
/// accumulated into and must be zero-initialized by the caller.
pub fn rmsNormRowsBackward(
    input: []const f32,
    scale: []const f32,
    grad_output: []const f32,
    rows: usize,
    hidden_size: usize,
    epsilon: f32,
    grad_input: []f32,
    grad_scale: []f32,
) !void {
    const elements = try std.math.mul(usize, rows, hidden_size);
    if (rows == 0 or hidden_size == 0 or input.len != elements or
        grad_output.len != elements or grad_input.len != elements or
        scale.len != hidden_size or grad_scale.len != hidden_size)
        return error.ShapeMismatch;
    if (!(epsilon > 0) or !std.math.isFinite(epsilon))
        return error.InvalidEpsilon;

    const count: f64 = @floatFromInt(hidden_size);
    for (0..rows) |row| {
        const offset = row * hidden_size;
        var square_sum: f64 = 0;
        for (input[offset .. offset + hidden_size]) |x| {
            if (!std.math.isFinite(x)) return error.NonFiniteTrainingValue;
            square_sum += @as(f64, x) * x;
        }
        const inverse = 1.0 / @sqrt(square_sum / count + epsilon);
        var projection: f64 = 0;
        for (0..hidden_size) |column| {
            const x = input[offset + column];
            const gamma = scale[column];
            const dy = grad_output[offset + column];
            if (!std.math.isFinite(gamma) or !std.math.isFinite(dy))
                return error.NonFiniteTrainingValue;
            projection += @as(f64, dy) * gamma * x;
            grad_scale[column] += dy * x * @as(f32, @floatCast(inverse));
        }
        const correction = inverse * inverse * inverse * projection / count;
        for (0..hidden_size) |column| {
            const index = offset + column;
            grad_input[index] += @floatCast(
                inverse * @as(f64, scale[column]) * grad_output[index] -
                @as(f64, input[index]) * correction,
            );
        }
    }
}

test "finite-difference validates four-wide row-wise RMSNorm input gradients" {
    const input = [_]f32{
        0.31, -0.72, 1.13, 0.48,
        -0.91, 0.27, 0.64, 1.42,
    };
    const scale = [_]f32{ 1.1, 0.8, 1.25, 0.65 };
    const upstream = [_]f32{
        0.3, -0.2, 0.5, 0.1,
        -0.4, 0.6, 0.2, -0.3,
    };
    const epsilon: f32 = 0.00001;
    var analytical = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var scale_gradient = [_]f32{ 0, 0, 0, 0 };
    try rmsNormRowsBackward(
        &input, &scale, &upstream, 2, 4, epsilon,
        &analytical, &scale_gradient,
    );

    const step: f32 = 0.01;
    for (input, 0..) |_, index| {
        var plus = input;
        var minus = input;
        plus[index] += step;
        minus[index] -= step;
        var loss_plus: f64 = 0;
        var loss_minus: f64 = 0;
        for (0..2) |row| {
            var plus_square: f64 = 0;
            var minus_square: f64 = 0;
            for (0..4) |column| {
                const px = plus[row * 4 + column];
                const mx = minus[row * 4 + column];
                plus_square += @as(f64, px) * px;
                minus_square += @as(f64, mx) * mx;
            }
            const plus_inverse = 1.0 / @sqrt(plus_square / 4.0 + epsilon);
            const minus_inverse = 1.0 / @sqrt(minus_square / 4.0 + epsilon);
            for (0..4) |column| {
                const offset = row * 4 + column;
                const plus_value = @as(f64, plus[offset]) * plus_inverse * scale[column];
                const minus_value = @as(f64, minus[offset]) * minus_inverse * scale[column];
                loss_plus += @as(f64, upstream[offset]) * plus_value;
                loss_minus += @as(f64, upstream[offset]) * minus_value;
            }
        }
        const numerical = (loss_plus - loss_minus) / (2.0 * @as(f64, step));
        try std.testing.expectApproxEqAbs(
            @as(f64, analytical[index]), numerical, 0.0005,
        );
    }
}

test "row-wise RMSNorm backward accumulates scale across tokens" {
    const input = [_]f32{ 3, 4, 0, 2 };
    const scale = [_]f32{ 1, 1 };
    const dy = [_]f32{ 1, -1, 2, 1 };
    var dx = [_]f32{ 0, 0, 0, 0 };
    var dscale = [_]f32{ 0, 0 };
    try rmsNormRowsBackward(&input, &scale, &dy, 2, 2, 0.00001, &dx, &dscale);
    for (dx) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expect(std.math.isFinite(dscale[0]));
    try std.testing.expect(std.math.isFinite(dscale[1]));
    try std.testing.expect(dscale[0] > 0);
    try std.testing.expect(dscale[1] > 0);
}


/// Backpropagates through the complete SwiGLU MLP branch:
/// norm_input -> gate/up projections -> SiLU(gate)*up -> down projection.
/// All gradient destinations are accumulators and must be zeroed by the caller.
pub fn swigluMlpBackward(
    allocator: std.mem.Allocator,
    norm_input: []const f32,
    gate_pre: []const f32,
    up_pre: []const f32,
    down_weights: []const f32,
    gate_weights: []const f32,
    up_weights: []const f32,
    grad_output: []const f32,
    rows: usize,
    hidden_size: usize,
    intermediate_size: usize,
    grad_norm_input: []f32,
    grad_gate_weights: []f32,
    grad_up_weights: []f32,
    grad_down_weights: []f32,
) !void {
    const input_count = try std.math.mul(usize, rows, hidden_size);
    const intermediate_count = try std.math.mul(usize, rows, intermediate_size);
    const down_weight_count = try std.math.mul(usize, hidden_size, intermediate_size);
    const branch_weight_count = try std.math.mul(usize, intermediate_size, hidden_size);
    if (rows == 0 or hidden_size == 0 or intermediate_size == 0 or
        norm_input.len != input_count or grad_norm_input.len != input_count or
        gate_pre.len != intermediate_count or up_pre.len != intermediate_count or
        grad_output.len != input_count or
        down_weights.len != down_weight_count or grad_down_weights.len != down_weight_count or
        gate_weights.len != branch_weight_count or up_weights.len != branch_weight_count or
        grad_gate_weights.len != branch_weight_count or grad_up_weights.len != branch_weight_count)
        return error.ShapeMismatch;

    const swiglu_activation = try allocator.alloc(f32, intermediate_count);
    defer allocator.free(swiglu_activation);
    for (0..intermediate_count) |index| {
        const sigmoid = 1.0 / (1.0 + @exp(-gate_pre[index]));
        swiglu_activation[index] = gate_pre[index] * sigmoid * up_pre[index];
    }
    const grad_swiglu = try allocator.alloc(f32, intermediate_count);
    defer allocator.free(grad_swiglu);
    @memset(grad_swiglu, 0);
    const grad_gate = try allocator.alloc(f32, intermediate_count);
    defer allocator.free(grad_gate);
    const grad_up = try allocator.alloc(f32, intermediate_count);
    defer allocator.free(grad_up);
    const grad_gate_input = try allocator.alloc(f32, input_count);
    defer allocator.free(grad_gate_input);
    @memset(grad_gate_input, 0);
    const grad_up_input = try allocator.alloc(f32, input_count);
    defer allocator.free(grad_up_input);
    @memset(grad_up_input, 0);

    try denseBackward(
        swiglu_activation,
        down_weights,
        grad_output,
        rows,
        intermediate_size,
        hidden_size,
        grad_swiglu,
        grad_down_weights,
    );
    try swigluBackward(gate_pre, up_pre, grad_swiglu, grad_gate, grad_up);
    try denseBackward(
        norm_input, gate_weights, grad_gate, rows, hidden_size, intermediate_size,
        grad_gate_input, grad_gate_weights,
    );
    try denseBackward(
        norm_input, up_weights, grad_up, rows, hidden_size, intermediate_size,
        grad_up_input, grad_up_weights,
    );
    for (grad_norm_input, grad_gate_input, grad_up_input) |*destination, gate_gradient, up_gradient| {
        destination.* += gate_gradient + up_gradient;
    }
}

test "SwiGLU MLP backward propagates through all three projections" {
    const input = [_]f32{ 1, 2 };
    const gate_pre = [_]f32{ 0.5, -0.5 };
    const up_pre = [_]f32{ 2, 3 };
    const gate_weights = [_]f32{ 0.5, 0, 0, 0.5 };
    const up_weights = [_]f32{ 1, 0, 0, 1 };
    const down_weights = [_]f32{ 1, 0, 0, 1 };
    const dy = [_]f32{ 1, 1 };
    var dx = [_]f32{ 0, 0 };
    var dgate = [_]f32{ 0, 0, 0, 0 };
    var dup = [_]f32{ 0, 0, 0, 0 };
    var ddown = [_]f32{ 0, 0, 0, 0 };
    try swigluMlpBackward(
        std.testing.allocator, &input, &gate_pre, &up_pre,
        &down_weights, &gate_weights, &up_weights, &dy,
        1, 2, 2, &dx, &dgate, &dup, &ddown,
    );
    for (dx) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expect(!std.mem.allEqual(f32, &dgate, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dup, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &ddown, 0));
}


/// Backpropagates through the attention output projection, GQA, RoPE,
/// and Q/K/V projections. q_rope and k_rope are the exact post-RoPE
/// tensors consumed by attention; all gradient buffers are accumulators.
pub fn groupedAttentionProjectionBackward(
    allocator: std.mem.Allocator,
    normalized_input: []const f32,
    q_rope: []const f32,
    k_rope: []const f32,
    v: []const f32,
    attended: []const f32,
    attention_output_weights: []const f32,
    query_weights: []const f32,
    key_weights: []const f32,
    value_weights: []const f32,
    grad_output: []const f32,
    rows: usize,
    hidden_size: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    grad_normalized_input: []f32,
    grad_attention_output_weights: []f32,
    grad_query_weights: []f32,
    grad_key_weights: []f32,
    grad_value_weights: []f32,
) !void {
    if (rows == 0 or hidden_size == 0 or query_heads == 0 or kv_heads == 0 or head_dim == 0 or
        query_heads % kv_heads != 0 or query_heads * head_dim != hidden_size or
        !(rope_theta > 0) or !std.math.isFinite(rope_theta) or head_dim % 2 != 0)
        return error.InvalidAttentionShape;

    const input_count = try std.math.mul(usize, rows, hidden_size);
    const q_count = try std.math.mul(usize, rows, query_heads * head_dim);
    const kv_count = try std.math.mul(usize, rows, kv_heads * head_dim);
    const weight_count = try std.math.mul(usize, hidden_size, hidden_size);
    if (normalized_input.len != input_count or grad_normalized_input.len != input_count or
        q_rope.len != q_count or grad_output.len != input_count or attended.len != input_count or
        v.len != kv_count or k_rope.len != kv_count or
        attention_output_weights.len != weight_count or query_weights.len != weight_count or
        key_weights.len != kv_heads * head_dim * hidden_size or
        value_weights.len != kv_heads * head_dim * hidden_size or
        grad_attention_output_weights.len != weight_count or
        grad_query_weights.len != weight_count or
        grad_key_weights.len != key_weights.len or grad_value_weights.len != value_weights.len)
        return error.ShapeMismatch;

    const grad_attended = try allocator.alloc(f32, input_count);
    defer allocator.free(grad_attended);
    const grad_q_rope = try allocator.alloc(f32, q_count);
    defer allocator.free(grad_q_rope);
    const grad_k_rope = try allocator.alloc(f32, kv_count);
    defer allocator.free(grad_k_rope);
    const grad_v = try allocator.alloc(f32, kv_count);
    defer allocator.free(grad_v);
    const grad_q = try allocator.alloc(f32, q_count);
    defer allocator.free(grad_q);
    const grad_k = try allocator.alloc(f32, kv_count);
    defer allocator.free(grad_k);
    const grad_q_input = try allocator.alloc(f32, input_count);
    defer allocator.free(grad_q_input);
    const grad_k_input = try allocator.alloc(f32, input_count);
    defer allocator.free(grad_k_input);
    const grad_v_input = try allocator.alloc(f32, input_count);
    defer allocator.free(grad_v_input);

    @memset(grad_attended, 0);
    @memset(grad_q_rope, 0);
    @memset(grad_k_rope, 0);
    @memset(grad_v, 0);
    @memset(grad_q, 0);
    @memset(grad_k, 0);
    @memset(grad_q_input, 0);
    @memset(grad_k_input, 0);
    @memset(grad_v_input, 0);

    try denseBackward(
        attended, attention_output_weights, grad_output,
        rows, hidden_size, hidden_size, grad_attended, grad_attention_output_weights,
    );
    try groupedCausalAttentionBackward(
        allocator, q_rope, k_rope, v, rows, query_heads, kv_heads, head_dim,
        grad_attended, grad_q_rope, grad_k_rope, grad_v,
    );

    @memcpy(grad_q, grad_q_rope);
    for (0..rows) |position| {
        try ropeBackward(
            grad_q[position * hidden_size ..][0..hidden_size],
            query_heads, rope_theta, position,
        );
        try ropeBackward(
            grad_k_rope[position * kv_heads * head_dim ..][0 .. kv_heads * head_dim],
            kv_heads, rope_theta, position,
        );
    }
    @memcpy(grad_k, grad_k_rope);

    try denseBackward(
        normalized_input, query_weights, grad_q,
        rows, hidden_size, hidden_size, grad_q_input, grad_query_weights,
    );
    try denseBackward(
        normalized_input, key_weights, grad_k,
        rows, hidden_size, kv_heads * head_dim, grad_k_input, grad_key_weights,
    );
    try denseBackward(
        normalized_input, value_weights, grad_v,
        rows, hidden_size, kv_heads * head_dim, grad_v_input, grad_value_weights,
    );
    for (grad_normalized_input, grad_q_input, grad_k_input, grad_v_input) |*dst, qg, kg, vg|
        dst.* += qg + kg + vg;
}


test "integrated GQA attention backward propagates value and output gradients" {
    const input = [_]f32{ 1, 2, 3, 4 };
    const q = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    const k = [_]f32{ 0.2, 0.1 };
    const v = [_]f32{ 1, 2 };
    const attended = [_]f32{ 1, 2, 1, 2 };
    const output_weights = [_]f32{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    const query_weights = output_weights;
    const key_weights = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0 };
    const value_weights = key_weights;
    const dy = [_]f32{ 1, 1, 1, 1 };
    var dx = [_]f32{ 0, 0, 0, 0 };
    var dout = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var dq_weights = [_]f32{
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    };
    var dk_weights = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var dv_weights = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };

    try groupedAttentionProjectionBackward(
        std.testing.allocator,
        &input, &q, &k, &v, &attended,
        &output_weights, &query_weights, &key_weights, &value_weights,
        &dy, 1, 4, 2, 1, 2, 10_000,
        &dx, &dout, &dq_weights, &dk_weights, &dv_weights,
    );
    for (dx) |value| try std.testing.expect(std.math.isFinite(value));
    for (dout) |value| try std.testing.expect(std.math.isFinite(value));
    for (dv_weights) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expect(!std.mem.allEqual(f32, &dout, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dv_weights, 0));
}


/// Complete MLP residual branch backward:
/// y = residual + Down(SiLU(Gate(RMSNorm(residual))) * Up(RMSNorm(residual))).
/// Parameter and residual destinations are accumulators supplied zeroed by caller.
pub fn swigluMlpResidualNormBackward(
    allocator: std.mem.Allocator,
    residual_input: []const f32,
    norm_input: []const f32,
    norm_scale: []const f32,
    gate_pre: []const f32,
    up_pre: []const f32,
    down_weights: []const f32,
    gate_weights: []const f32,
    up_weights: []const f32,
    grad_output: []const f32,
    rows: usize,
    hidden_size: usize,
    intermediate_size: usize,
    epsilon: f32,
    grad_residual: []f32,
    grad_norm_scale: []f32,
    grad_gate_weights: []f32,
    grad_up_weights: []f32,
    grad_down_weights: []f32,
) !void {
    const elements = try std.math.mul(usize, rows, hidden_size);
    if (residual_input.len != elements or norm_input.len != elements or
        grad_output.len != elements or grad_residual.len != elements or
        norm_scale.len != hidden_size or grad_norm_scale.len != hidden_size)
        return error.ShapeMismatch;

    const grad_norm_input = try allocator.alloc(f32, elements);
    defer allocator.free(grad_norm_input);
    const grad_from_norm = try allocator.alloc(f32, elements);
    defer allocator.free(grad_from_norm);
    @memset(grad_norm_input, 0);
    @memset(grad_from_norm, 0);

    try swigluMlpBackward(
        allocator, norm_input, gate_pre, up_pre, down_weights, gate_weights,
        up_weights, grad_output, rows, hidden_size, intermediate_size,
        grad_norm_input, grad_gate_weights, grad_up_weights, grad_down_weights,
    );
    try rmsNormRowsBackward(
        residual_input, norm_scale, grad_norm_input, rows, hidden_size,
        epsilon, grad_from_norm, grad_norm_scale,
    );
    for (grad_residual, grad_output, grad_from_norm) |*dst, direct, through_norm|
        dst.* += direct + through_norm;
}

/// Complete attention residual branch backward:
/// y = residual + O(GQA(RoPE(Q/K), V)), with Q/K/V projected from RMSNorm(residual).
pub fn groupedAttentionResidualNormBackward(
    allocator: std.mem.Allocator,
    residual_input: []const f32,
    norm_input: []const f32,
    norm_scale: []const f32,
    q_rope: []const f32,
    k_rope: []const f32,
    v: []const f32,
    attended: []const f32,
    attention_output_weights: []const f32,
    query_weights: []const f32,
    key_weights: []const f32,
    value_weights: []const f32,
    grad_output: []const f32,
    rows: usize,
    hidden_size: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    epsilon: f32,
    grad_residual: []f32,
    grad_norm_scale: []f32,
    grad_attention_output_weights: []f32,
    grad_query_weights: []f32,
    grad_key_weights: []f32,
    grad_value_weights: []f32,
) !void {
    const elements = try std.math.mul(usize, rows, hidden_size);
    if (residual_input.len != elements or norm_input.len != elements or
        grad_output.len != elements or grad_residual.len != elements or
        norm_scale.len != hidden_size or grad_norm_scale.len != hidden_size)
        return error.ShapeMismatch;

    const grad_norm_input = try allocator.alloc(f32, elements);
    defer allocator.free(grad_norm_input);
    const grad_from_norm = try allocator.alloc(f32, elements);
    defer allocator.free(grad_from_norm);
    @memset(grad_norm_input, 0);
    @memset(grad_from_norm, 0);

    try groupedAttentionProjectionBackward(
        allocator, norm_input, q_rope, k_rope, v, attended,
        attention_output_weights, query_weights, key_weights, value_weights,
        grad_output, rows, hidden_size, query_heads, kv_heads, head_dim,
        rope_theta, grad_norm_input, grad_attention_output_weights,
        grad_query_weights, grad_key_weights, grad_value_weights,
    );
    try rmsNormRowsBackward(
        residual_input, norm_scale, grad_norm_input, rows, hidden_size,
        epsilon, grad_from_norm, grad_norm_scale,
    );
    for (grad_residual, grad_output, grad_from_norm) |*dst, direct, through_norm|
        dst.* += direct + through_norm;
}

test "MLP residual and RMSNorm backward joins direct and normalized paths" {
    const residual = [_]f32{ 1, 2 };
    const normalized = [_]f32{ 0.5, 1 };
    const scale = [_]f32{ 1, 1 };
    const gate_pre = [_]f32{ 0.5, -0.5 };
    const up_pre = [_]f32{ 2, 3 };
    const gate_weights = [_]f32{ 0.5, 0, 0, 0.5 };
    const up_weights = [_]f32{ 1, 0, 0, 1 };
    const down_weights = [_]f32{ 1, 0, 0, 1 };
    const dy = [_]f32{ 1, 1 };
    var dx = [_]f32{ 0, 0 };
    var dscale = [_]f32{ 0, 0 };
    var dgate = [_]f32{ 0, 0, 0, 0 };
    var dup = [_]f32{ 0, 0, 0, 0 };
    var ddown = [_]f32{ 0, 0, 0, 0 };
    try swigluMlpResidualNormBackward(
        std.testing.allocator, &residual, &normalized, &scale,
        &gate_pre, &up_pre, &down_weights, &gate_weights, &up_weights,
        &dy, 1, 2, 2, 0.00001, &dx, &dscale, &dgate, &dup, &ddown,
    );
    for (dx) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expect(dx[0] > 0 and dx[1] > 0);
    try std.testing.expect(!std.mem.allEqual(f32, &dscale, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dgate, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dup, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &ddown, 0));
}


test "attention residual and RMSNorm backward joins direct and normalized paths" {
    const residual = [_]f32{ 1, 2 };
    const normalized = [_]f32{ 0.5, 1 };
    const scale = [_]f32{ 1, 1 };
    const q = [_]f32{ 0.1, 0.2 };
    const k = [_]f32{ 0.2, 0.1 };
    const v = [_]f32{ 1, 2 };
    const attended = [_]f32{ 1, 2 };
    const identity = [_]f32{ 1, 0, 0, 1 };
    const dy = [_]f32{ 1, 1 };
    var dx = [_]f32{ 0, 0 };
    var dscale = [_]f32{ 0, 0 };
    var dout = [_]f32{ 0, 0, 0, 0 };
    var dq = [_]f32{ 0, 0, 0, 0 };
    var dk = [_]f32{ 0, 0, 0, 0 };
    var dv = [_]f32{ 0, 0, 0, 0 };
    try groupedAttentionResidualNormBackward(
        std.testing.allocator, &residual, &normalized, &scale,
        &q, &k, &v, &attended, &identity, &identity, &identity, &identity,
        &dy, 1, 2, 1, 1, 2, 10_000, 0.00001,
        &dx, &dscale, &dout, &dq, &dk, &dv,
    );
    for (dx) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expect(dx[0] > 0 and dx[1] > 0);
    try std.testing.expect(!std.mem.allEqual(f32, &dscale, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dout, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dv, 0));
}


pub const DecoderLayerBackwardInput = struct {
    rows: usize,
    hidden_size: usize,
    intermediate_size: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    epsilon: f32,
    layer_input: []const f32,
    attention_norm_input: []const f32,
    attention_norm_scale: []const f32,
    q_rope: []const f32,
    k_rope: []const f32,
    v: []const f32,
    attended: []const f32,
    attention_output_weights: []const f32,
    query_weights: []const f32,
    key_weights: []const f32,
    value_weights: []const f32,
    ffn_residual_input: []const f32,
    ffn_norm_input: []const f32,
    ffn_norm_scale: []const f32,
    gate_pre: []const f32,
    up_pre: []const f32,
    down_weights: []const f32,
    gate_weights: []const f32,
    up_weights: []const f32,
    grad_output: []const f32,
};

pub const DecoderLayerGradients = struct {
    grad_input: []f32,
    grad_attention_norm_scale: []f32,
    grad_attention_output_weights: []f32,
    grad_query_weights: []f32,
    grad_key_weights: []f32,
    grad_value_weights: []f32,
    grad_ffn_norm_scale: []f32,
    grad_gate_weights: []f32,
    grad_up_weights: []f32,
    grad_down_weights: []f32,
};

/// Backpropagates one complete pre-norm decoder block in reverse order:
/// FFN residual/RMSNorm/SwiGLU, then attention residual/RMSNorm/GQA.
/// Every destination in gradients is an accumulator and must be zeroed by
/// the caller before the first layer contribution is added.
pub fn decoderLayerBackward(
    allocator: std.mem.Allocator,
    input: DecoderLayerBackwardInput,
    gradients: DecoderLayerGradients,
) !void {
    const elements = try std.math.mul(usize, input.rows, input.hidden_size);
    if (gradients.grad_input.len != elements) return error.ShapeMismatch;

    const grad_after_attention = try allocator.alloc(f32, elements);
    defer allocator.free(grad_after_attention);
    @memset(grad_after_attention, 0);

    try swigluMlpResidualNormBackward(
        allocator,
        input.ffn_residual_input,
        input.ffn_norm_input,
        input.ffn_norm_scale,
        input.gate_pre,
        input.up_pre,
        input.down_weights,
        input.gate_weights,
        input.up_weights,
        input.grad_output,
        input.rows,
        input.hidden_size,
        input.intermediate_size,
        input.epsilon,
        grad_after_attention,
        gradients.grad_ffn_norm_scale,
        gradients.grad_gate_weights,
        gradients.grad_up_weights,
        gradients.grad_down_weights,
    );

    try groupedAttentionResidualNormBackward(
        allocator,
        input.layer_input,
        input.attention_norm_input,
        input.attention_norm_scale,
        input.q_rope,
        input.k_rope,
        input.v,
        input.attended,
        input.attention_output_weights,
        input.query_weights,
        input.key_weights,
        input.value_weights,
        grad_after_attention,
        input.rows,
        input.hidden_size,
        input.query_heads,
        input.kv_heads,
        input.head_dim,
        input.rope_theta,
        input.epsilon,
        gradients.grad_input,
        gradients.grad_attention_norm_scale,
        gradients.grad_attention_output_weights,
        gradients.grad_query_weights,
        gradients.grad_key_weights,
        gradients.grad_value_weights,
    );
}


test "complete decoder layer backward composes FFN and attention residual branches" {
    const x = [_]f32{ 1, 2 };
    const norm = [_]f32{ 0.5, 1 };
    const scale = [_]f32{ 1, 1 };
    const q = [_]f32{ 0.1, 0.2 };
    const k = [_]f32{ 0.2, 0.1 };
    const v = [_]f32{ 1, 2 };
    const attended = [_]f32{ 1, 2 };
    const identity = [_]f32{ 1, 0, 0, 1 };
    const gate_pre = [_]f32{ 0.5, -0.5 };
    const up_pre = [_]f32{ 2, 3 };
    const dy = [_]f32{ 1, 1 };

    var dx = [_]f32{ 0, 0 };
    var da_norm = [_]f32{ 0, 0 };
    var da_out = [_]f32{ 0, 0, 0, 0 };
    var dq_weights = [_]f32{ 0, 0, 0, 0 };
    var dk_weights = [_]f32{ 0, 0, 0, 0 };
    var dv_weights = [_]f32{ 0, 0, 0, 0 };
    var df_norm = [_]f32{ 0, 0 };
    var dgate = [_]f32{ 0, 0, 0, 0 };
    var dup = [_]f32{ 0, 0, 0, 0 };
    var ddown = [_]f32{ 0, 0, 0, 0 };

    try decoderLayerBackward(std.testing.allocator, .{
        .rows = 1,
        .hidden_size = 2,
        .intermediate_size = 2,
        .query_heads = 1,
        .kv_heads = 1,
        .head_dim = 2,
        .rope_theta = 10_000,
        .epsilon = 0.00001,
        .layer_input = &x,
        .attention_norm_input = &norm,
        .attention_norm_scale = &scale,
        .q_rope = &q,
        .k_rope = &k,
        .v = &v,
        .attended = &attended,
        .attention_output_weights = &identity,
        .query_weights = &identity,
        .key_weights = &identity,
        .value_weights = &identity,
        .ffn_residual_input = &x,
        .ffn_norm_input = &norm,
        .ffn_norm_scale = &scale,
        .gate_pre = &gate_pre,
        .up_pre = &up_pre,
        .down_weights = &identity,
        .gate_weights = &identity,
        .up_weights = &identity,
        .grad_output = &dy,
    }, .{
        .grad_input = &dx,
        .grad_attention_norm_scale = &da_norm,
        .grad_attention_output_weights = &da_out,
        .grad_query_weights = &dq_weights,
        .grad_key_weights = &dk_weights,
        .grad_value_weights = &dv_weights,
        .grad_ffn_norm_scale = &df_norm,
        .grad_gate_weights = &dgate,
        .grad_up_weights = &dup,
        .grad_down_weights = &ddown,
    });

    for (dx) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expect(dx[0] > 0 and dx[1] > 0);
    try std.testing.expect(!std.mem.allEqual(f32, &da_norm, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &df_norm, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dgate, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &dup, 0));
    try std.testing.expect(!std.mem.allEqual(f32, &ddown, 0));
}


/// Traverses a stack of decoder blocks in reverse execution order.
/// inputs and gradients are stored in forward layer order. final_hidden_gradient
/// is dLoss/d(final decoder residual stream), before the model's final RMSNorm.
/// Each gradient destination must be zeroed before this call.
pub fn decoderStackBackward(
    allocator: std.mem.Allocator,
    inputs: []const DecoderLayerBackwardInput,
    gradients: []const DecoderLayerGradients,
    final_hidden_gradient: []const f32,
) ![]f32 {
    if (inputs.len == 0 or inputs.len != gradients.len)
        return error.InvalidLayerStack;
    const expected = try std.math.mul(
        usize,
        inputs[inputs.len - 1].rows,
        inputs[inputs.len - 1].hidden_size,
    );
    if (final_hidden_gradient.len != expected)
        return error.ShapeMismatch;

    var current = try allocator.dupe(f32, final_hidden_gradient);
    errdefer allocator.free(current);

    var index = inputs.len;
    while (index > 0) {
        index -= 1;
        var layer_input = inputs[index];
        layer_input.grad_output = current;
        try decoderLayerBackward(allocator, layer_input, gradients[index]);
        const next = try allocator.dupe(f32, gradients[index].grad_input);
        allocator.free(current);
        current = next;
    }
    return current;
}


test "finite-difference check validates dense backward input and weight gradients" {
    const input = [_]f32{ 0.3, -0.7 };
    const weights = [_]f32{ 0.2, -0.4, 0.6, 0.1, -0.3, 0.5 };
    const upstream = [_]f32{ 0.7, -0.2, 0.4 };
    var grad_input = [_]f32{ 0, 0 };
    var grad_weights = [_]f32{ 0, 0, 0, 0, 0, 0 };
    try denseBackward(&input, &weights, &upstream, 1, 2, 3, &grad_input, &grad_weights);

    const step: f32 = 0.001;
    for (input, 0..) |_, index| {
        var plus = input;
        var minus = input;
        plus[index] += step;
        minus[index] -= step;
        var loss_plus: f32 = 0;
        var loss_minus: f32 = 0;
        for (0..3) |out| {
            loss_plus += upstream[out] *
                (weights[out * 2] * plus[0] + weights[out * 2 + 1] * plus[1]);
            loss_minus += upstream[out] *
                (weights[out * 2] * minus[0] + weights[out * 2 + 1] * minus[1]);
        }
        const numerical = (loss_plus - loss_minus) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_input[index], numerical, 0.0005);
    }

    for (weights, 0..) |_, index| {
        var plus = weights;
        var minus = weights;
        plus[index] += step;
        minus[index] -= step;
        const out = index / 2;
        const column = index % 2;
        const loss_plus = upstream[out] *
            (plus[out * 2] * input[0] + plus[out * 2 + 1] * input[1]);
        const loss_minus = upstream[out] *
            (minus[out * 2] * input[0] + minus[out * 2 + 1] * input[1]);
        const numerical = (loss_plus - loss_minus) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_weights[index], numerical, 0.0005);
        _ = column;
    }
}

test "finite-difference check validates row-wise RMSNorm input and scale gradients" {
    const input = [_]f32{ 0.8, -0.3, 0.2, 1.1 };
    const scale = [_]f32{ 1.2, 0.7 };
    const upstream = [_]f32{ 0.4, -0.6, 0.3, 0.9 };
    const epsilon: f32 = 0.00001;
    var grad_input = [_]f32{ 0, 0, 0, 0 };
    var grad_scale = [_]f32{ 0, 0 };
    try rmsNormRowsBackward(
        &input, &scale, &upstream, 2, 2, epsilon, &grad_input, &grad_scale,
    );

    const step: f32 = 0.001;
    for (input, 0..) |_, index| {
        var plus = input;
        var minus = input;
        plus[index] += step;
        minus[index] -= step;
        var loss_plus: f32 = 0;
        var loss_minus: f32 = 0;
        for (0..2) |row| {
            var plus_square: f32 = 0;
            var minus_square: f32 = 0;
            for (0..2) |column| {
                plus_square += plus[row * 2 + column] * plus[row * 2 + column];
                minus_square += minus[row * 2 + column] * minus[row * 2 + column];
            }
            const plus_inverse = 1.0 / @sqrt(plus_square / 2.0 + epsilon);
            const minus_inverse = 1.0 / @sqrt(minus_square / 2.0 + epsilon);
            for (0..2) |column| {
                const offset = row * 2 + column;
                loss_plus += upstream[offset] * scale[column] * plus[offset] * plus_inverse;
                loss_minus += upstream[offset] * scale[column] * minus[offset] * minus_inverse;
            }
        }
        const numerical = (loss_plus - loss_minus) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_input[index], numerical, 0.001);
    }

    for (scale, 0..) |_, index| {
        var plus = scale;
        var minus = scale;
        plus[index] += step;
        minus[index] -= step;
        var loss_plus: f32 = 0;
        var loss_minus: f32 = 0;
        for (0..2) |row| {
            var square_sum: f32 = 0;
            for (0..2) |column| {
                const value = input[row * 2 + column];
                square_sum += value * value;
            }
            const inverse = 1.0 / @sqrt(square_sum / 2.0 + epsilon);
            for (0..2) |column| {
                const offset = row * 2 + column;
                loss_plus += upstream[offset] * plus[column] * input[offset] * inverse;
                loss_minus += upstream[offset] * minus[column] * input[offset] * inverse;
            }
        }
        const numerical = (loss_plus - loss_minus) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_scale[index], numerical, 0.001);
    }
}


fn causalAttentionLossForTest(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    upstream: []const f32,
    sequence: usize,
    head_dim: usize,
) f32 {
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    var loss: f32 = 0;
    for (0..sequence) |position| {
        var scores: [8]f32 = undefined;
        var maximum: f32 = -std.math.inf(f32);
        for (0..position + 1) |key_position| {
            var dot: f32 = 0;
            for (0..head_dim) |column| {
                dot += q[position * head_dim + column] *
                    k[key_position * head_dim + column];
            }
            scores[key_position] = dot * scale;
            maximum = @max(maximum, scores[key_position]);
        }
        var denominator: f32 = 0;
        for (0..position + 1) |key_position| {
            scores[key_position] = @exp(scores[key_position] - maximum);
            denominator += scores[key_position];
        }
        for (0..position + 1) |key_position| {
            const probability = scores[key_position] / denominator;
            for (0..head_dim) |column| {
                const output = probability * v[key_position * head_dim + column];
                loss += output * upstream[position * head_dim + column];
            }
        }
    }
    return loss;
}

test "finite-difference check validates causal attention Q K and V gradients" {
    const q = [_]f32{ 0.2, -0.4, 0.7, 0.1 };
    const k = [_]f32{ -0.3, 0.5, 0.6, -0.2 };
    const v = [_]f32{ 0.8, -0.1, 0.4, 0.9 };
    const upstream = [_]f32{ 0.3, -0.7, 0.5, 0.2 };
    var grad_q = [_]f32{ 0, 0, 0, 0 };
    var grad_k = [_]f32{ 0, 0, 0, 0 };
    var grad_v = [_]f32{ 0, 0, 0, 0 };
    try causalAttentionBackward(
        std.testing.allocator,
        &q, &k, &v, 2, 2, &upstream,
        &grad_q, &grad_k, &grad_v,
    );

    const step: f32 = 0.001;
    for (q, 0..) |_, index| {
        var plus = q;
        var minus = q;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (causalAttentionLossForTest(
            &plus, &k, &v, &upstream, 2, 2,
        ) - causalAttentionLossForTest(
            &minus, &k, &v, &upstream, 2, 2,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_q[index], numerical, 0.001);
    }
    for (k, 0..) |_, index| {
        var plus = k;
        var minus = k;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (causalAttentionLossForTest(
            &q, &plus, &v, &upstream, 2, 2,
        ) - causalAttentionLossForTest(
            &q, &minus, &v, &upstream, 2, 2,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_k[index], numerical, 0.001);
    }
    for (v, 0..) |_, index| {
        var plus = v;
        var minus = v;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (causalAttentionLossForTest(
            &q, &k, &plus, &upstream, 2, 2,
        ) - causalAttentionLossForTest(
            &q, &k, &minus, &upstream, 2, 2,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_v[index], numerical, 0.001);
    }
}


fn groupedAttentionLossForTest(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    upstream: []const f32,
    sequence: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) f32 {
    const q_width = query_heads * head_dim;
    const kv_width = kv_heads * head_dim;
    const group_size = query_heads / kv_heads;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    var loss: f32 = 0;
    for (0..sequence) |position| {
        for (0..query_heads) |head| {
            const kv_head = head / group_size;
            const q_offset = position * q_width + head * head_dim;
            const kv_offset = kv_head * head_dim;
            var scores: [8]f32 = undefined;
            var maximum: f32 = -std.math.inf(f32);
            for (0..position + 1) |key_position| {
                var dot: f32 = 0;
                for (0..head_dim) |d| {
                    dot += q[q_offset + d] *
                        k[key_position * kv_width + kv_offset + d];
                }
                scores[key_position] = dot * scale;
                maximum = @max(maximum, scores[key_position]);
            }
            var denominator: f32 = 0;
            for (0..position + 1) |key_position| {
                scores[key_position] = @exp(scores[key_position] - maximum);
                denominator += scores[key_position];
            }
            for (0..position + 1) |key_position| {
                const probability = scores[key_position] / denominator;
                for (0..head_dim) |d| {
                    const output = probability *
                        v[key_position * kv_width + kv_offset + d];
                    loss += output * upstream[q_offset + d];
                }
            }
        }
    }
    return loss;
}

test "finite-difference check validates GQA shared Q K and V gradients" {
    const q = [_]f32{ 0.2, -0.4, 0.1, 0.6, 0.7, 0.1, -0.3, 0.5 };
    const k = [_]f32{ -0.3, 0.5, 0.6, -0.2 };
    const v = [_]f32{ 0.8, -0.1, 0.4, 0.9 };
    const upstream = [_]f32{ 0.3, -0.7, 0.2, 0.4, 0.5, 0.2, -0.6, 0.1 };
    var grad_q = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var grad_k = [_]f32{ 0, 0, 0, 0 };
    var grad_v = [_]f32{ 0, 0, 0, 0 };
    try groupedCausalAttentionBackward(
        std.testing.allocator, &q, &k, &v, 2, 2, 1, 2,
        &upstream, &grad_q, &grad_k, &grad_v,
    );

    const step: f32 = 0.001;
    for (q, 0..) |_, index| {
        var plus = q;
        var minus = q;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (groupedAttentionLossForTest(
            &plus, &k, &v, &upstream, 2, 2, 1, 2,
        ) - groupedAttentionLossForTest(
            &minus, &k, &v, &upstream, 2, 2, 1, 2,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_q[index], numerical, 0.001);
    }
    for (k, 0..) |_, index| {
        var plus = k;
        var minus = k;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (groupedAttentionLossForTest(
            &q, &plus, &v, &upstream, 2, 2, 1, 2,
        ) - groupedAttentionLossForTest(
            &q, &minus, &v, &upstream, 2, 2, 1, 2,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_k[index], numerical, 0.001);
    }
    for (v, 0..) |_, index| {
        var plus = v;
        var minus = v;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (groupedAttentionLossForTest(
            &q, &k, &plus, &upstream, 2, 2, 1, 2,
        ) - groupedAttentionLossForTest(
            &q, &k, &minus, &upstream, 2, 2, 1, 2,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_v[index], numerical, 0.001);
    }
}

fn ropeLossForTest(
    input: []const f32,
    upstream: []const f32,
    heads: usize,
    theta: f32,
    position_offset: usize,
) f32 {
    const head_dim = input.len / heads;
    var transformed: [8]f32 = undefined;
    @memcpy(transformed[0..input.len], input);
    for (0..heads) |head| {
        const base = head * head_dim;
        var pair: usize = 0;
        while (pair < head_dim / 2) : (pair += 1) {
            const exponent = @as(f32, @floatFromInt(2 * pair)) /
                @as(f32, @floatFromInt(head_dim));
            const frequency = 1.0 / @exp(@log(theta) * exponent);
            const angle = @as(f32, @floatFromInt(position_offset)) * frequency;
            const cosine = @cos(angle);
            const sine = @sin(angle);
            const x = input[base + 2 * pair];
            const y = input[base + 2 * pair + 1];
            transformed[base + 2 * pair] = x * cosine - y * sine;
            transformed[base + 2 * pair + 1] = x * sine + y * cosine;
        }
    }
    var loss: f32 = 0;
    for (transformed[0..input.len], upstream) |value, gradient|
        loss += value * gradient;
    return loss;
}

test "finite-difference check validates RoPE input gradients" {
    const input = [_]f32{ 0.3, -0.7, 0.2, 0.9 };
    const upstream = [_]f32{ -0.4, 0.6, 0.8, -0.2 };
    // ropeBackward transforms the upstream gradient, not the original input.
    var analytical = upstream;
    try ropeBackward(&analytical, 1, 10_000, 3);

    const step: f32 = 0.001;
    for (input, 0..) |_, index| {
        var plus = input;
        var minus = input;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (ropeLossForTest(
            &plus, &upstream, 1, 10_000, 3,
        ) - ropeLossForTest(
            &minus, &upstream, 1, 10_000, 3,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(analytical[index], numerical, 0.001);
    }
}


fn swigluMlpLossForTest(
    input: []const f32,
    gate_weights: []const f32,
    up_weights: []const f32,
    down_weights: []const f32,
    upstream: []const f32,
) f32 {
    var activation: [2]f32 = undefined;
    for (0..2) |i| {
        var gate: f32 = 0;
        var up: f32 = 0;
        for (0..2) |j| {
            gate += gate_weights[i * 2 + j] * input[j];
            up += up_weights[i * 2 + j] * input[j];
        }
        const sigmoid = 1.0 / (1.0 + @exp(-gate));
        activation[i] = gate * sigmoid * up;
    }
    var loss: f32 = 0;
    for (0..2) |out| {
        var value: f32 = 0;
        for (0..2) |i| value += down_weights[out * 2 + i] * activation[i];
        loss += value * upstream[out];
    }
    return loss;
}

test "finite-difference check validates complete SwiGLU MLP input and projection gradients" {
    const input = [_]f32{ 0.35, -0.6 };
    const gate_weights = [_]f32{ 0.4, -0.2, 0.1, 0.3 };
    const up_weights = [_]f32{ -0.3, 0.5, 0.6, 0.2 };
    const down_weights = [_]f32{ 0.7, -0.4, 0.2, 0.8 };
    const upstream = [_]f32{ 0.6, -0.25 };
    var gate_pre = [_]f32{ 0, 0 };
    var up_pre = [_]f32{ 0, 0 };
    for (0..2) |i| {
        for (0..2) |j| {
            gate_pre[i] += gate_weights[i * 2 + j] * input[j];
            up_pre[i] += up_weights[i * 2 + j] * input[j];
        }
    }

    var grad_input = [_]f32{ 0, 0 };
    var grad_gate = [_]f32{ 0, 0, 0, 0 };
    var grad_up = [_]f32{ 0, 0, 0, 0 };
    var grad_down = [_]f32{ 0, 0, 0, 0 };
    try swigluMlpBackward(
        std.testing.allocator, &input, &gate_pre, &up_pre,
        &down_weights, &gate_weights, &up_weights, &upstream,
        1, 2, 2, &grad_input, &grad_gate, &grad_up, &grad_down,
    );

    const step: f32 = 0.001;
    for (input, 0..) |_, index| {
        var plus = input;
        var minus = input;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (swigluMlpLossForTest(
            &plus, &gate_weights, &up_weights, &down_weights, &upstream,
        ) - swigluMlpLossForTest(
            &minus, &gate_weights, &up_weights, &down_weights, &upstream,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_input[index], numerical, 0.001);
    }

    for (gate_weights, 0..) |_, index| {
        var plus = gate_weights;
        var minus = gate_weights;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (swigluMlpLossForTest(
            &input, &plus, &up_weights, &down_weights, &upstream,
        ) - swigluMlpLossForTest(
            &input, &minus, &up_weights, &down_weights, &upstream,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_gate[index], numerical, 0.001);
    }

    for (up_weights, 0..) |_, index| {
        var plus = up_weights;
        var minus = up_weights;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (swigluMlpLossForTest(
            &input, &gate_weights, &plus, &down_weights, &upstream,
        ) - swigluMlpLossForTest(
            &input, &gate_weights, &minus, &down_weights, &upstream,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_up[index], numerical, 0.001);
    }

    for (down_weights, 0..) |_, index| {
        var plus = down_weights;
        var minus = down_weights;
        plus[index] += step;
        minus[index] -= step;
        const numerical = (swigluMlpLossForTest(
            &input, &gate_weights, &up_weights, &plus, &upstream,
        ) - swigluMlpLossForTest(
            &input, &gate_weights, &up_weights, &minus, &upstream,
        )) / (2 * step);
        try std.testing.expectApproxEqAbs(grad_down[index], numerical, 0.001);
    }
}
