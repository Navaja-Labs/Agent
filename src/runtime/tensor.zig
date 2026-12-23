//! Small, dependency-free FP32 tensor primitives for the NVB runtime.
//! Matrices are row-major and own their allocation.
const std = @import("std");

pub const Matrix = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    data: []f32,

    pub fn init(allocator: std.mem.Allocator, rows: usize, cols: usize) !Matrix {
        if (rows == 0 or cols == 0) return error.InvalidShape;
        const count = try std.math.mul(usize, rows, cols);
        const data = try allocator.alloc(f32, count);
        @memset(data, 0);
        return .{ .allocator = allocator, .rows = rows, .cols = cols, .data = data };
    }

    pub fn deinit(self: *Matrix) void {
        self.allocator.free(self.data);
        self.data = undefined;
        self.rows = 0;
        self.cols = 0;
    }

    pub fn at(self: *Matrix, row: usize, col: usize) *f32 {
        std.debug.assert(row < self.rows and col < self.cols);
        return &self.data[row * self.cols + col];
    }

    pub fn get(self: Matrix, row: usize, col: usize) f32 {
        std.debug.assert(row < self.rows and col < self.cols);
        return self.data[row * self.cols + col];
    }

    pub fn fill(self: *Matrix, value: f32) void {
        @memset(self.data, value);
    }
};

/// Computes C = A * B using cache-sized tiles. The scheduler chooses
/// conservative tiles; the CPU remains responsible for its actual caches.
pub fn matmul(allocator: std.mem.Allocator, a: Matrix, b: Matrix, tile: usize) !Matrix {
    if (a.cols != b.rows) return error.ShapeMismatch;
    const out = try Matrix.init(allocator, a.rows, b.cols);
    const block = @max(tile, 1);
    var ii: usize = 0;
    while (ii < a.rows) : (ii += block) {
        const i_end = @min(ii + block, a.rows);
        var kk: usize = 0;
        while (kk < a.cols) : (kk += block) {
            const k_end = @min(kk + block, a.cols);
            var jj: usize = 0;
            while (jj < b.cols) : (jj += block) {
                const j_end = @min(jj + block, b.cols);
                for (ii..i_end) |i| {
                    for (kk..k_end) |k| {
                        const av = a.data[i * a.cols + k];
                        const b_row = k * b.cols;
                        const out_row = i * out.cols;
                        for (jj..j_end) |j| {
                            out.data[out_row + j] += av * b.data[b_row + j];
                        }
                    }
                }
            }
        }
    }
    return out;
}

/// Computes C = A * transpose(B), useful for linear layers whose weights
/// are stored as [output_features, input_features].
pub fn matmulTransposedRight(allocator: std.mem.Allocator, a: Matrix, b: Matrix, tile: usize) !Matrix {
    if (a.cols != b.cols) return error.ShapeMismatch;
    const out = try Matrix.init(allocator, a.rows, b.rows);
    const block = @max(tile, 1);
    var ii: usize = 0;
    while (ii < a.rows) : (ii += block) {
        const i_end = @min(ii + block, a.rows);
        var jj: usize = 0;
        while (jj < b.rows) : (jj += block) {
            const j_end = @min(jj + block, b.rows);
            var kk: usize = 0;
            while (kk < a.cols) : (kk += block) {
                const k_end = @min(kk + block, a.cols);
                for (ii..i_end) |i| {
                    for (jj..j_end) |j| {
                        var sum = out.data[i * out.cols + j];
                        for (kk..k_end) |k| {
                            sum += a.data[i * a.cols + k] * b.data[j * b.cols + k];
                        }
                        out.data[i * out.cols + j] = sum;
                    }
                }
            }
        }
    }
    return out;
}

pub fn addInPlace(destination: *Matrix, source: Matrix) !void {
    if (destination.rows != source.rows or destination.cols != source.cols)
        return error.ShapeMismatch;
    for (destination.data, source.data) |*dst, src| dst.* += src;
}

pub fn rmsNormRows(input: Matrix, scale: []const f32, epsilon: f32, output: *Matrix) !void {
    if (input.cols != scale.len or output.rows != input.rows or output.cols != input.cols)
        return error.ShapeMismatch;
    if (!(epsilon > 0)) return error.InvalidEpsilon;
    // Accumulate the RMS in f64. The training backward pass uses f64
    // reductions as well; matching the forward reduction avoids avoidable
    // numerical disagreement in finite-difference gradient checks.
    const count: f64 = @floatFromInt(input.cols);
    for (0..input.rows) |row| {
        const offset = row * input.cols;
        var square_sum: f64 = 0;
        for (input.data[offset .. offset + input.cols]) |value| {
            if (!std.math.isFinite(value)) return error.NonFiniteTensorValue;
            square_sum += @as(f64, value) * value;
        }
        const inverse = 1.0 / @sqrt(square_sum / count + @as(f64, epsilon));
        for (0..input.cols) |col| {
            output.data[offset + col] = @floatCast(
                @as(f64, input.data[offset + col]) * inverse * scale[col],
            );
        }
    }
}

pub fn softmax(values: []f32) !void {
    if (values.len == 0) return error.EmptyVector;
    var maximum = values[0];
    for (values[1..]) |value| maximum = @max(maximum, value);
    var sum: f32 = 0;
    for (values) |*value| {
        value.* = @exp(value.* - maximum);
        sum += value.*;
    }
    if (!(sum > 0) or !std.math.isFinite(sum)) return error.InvalidSoftmax;
    for (values) |*value| value.* /= sum;
}

pub fn silu(value: f32) f32 {
    return value / (1.0 + @exp(-value));
}

/// Applies rotary position embeddings in-place to one row per token.
pub fn applyRope(matrix: *Matrix, heads: usize, position_offset: usize, theta: f32) !void {
    if (heads == 0 or matrix.cols % heads != 0 or !(theta > 0))
        return error.InvalidRopeShape;
    const head_dim = matrix.cols / heads;
    if (head_dim % 2 != 0) return error.InvalidRopeShape;
    for (0..matrix.rows) |position| {
        for (0..heads) |head| {
            const base = position * matrix.cols + head * head_dim;
            var pair: usize = 0;
            while (pair < head_dim / 2) : (pair += 1) {
                const exponent = @as(f32, @floatFromInt(2 * pair)) / @as(f32, @floatFromInt(head_dim));
                const frequency = 1.0 / @exp(@log(theta) * exponent);
                const angle = @as(f32, @floatFromInt(position_offset + position)) * frequency;
                const cosine = @cos(angle);
                const sine = @sin(angle);
                const x = matrix.data[base + 2 * pair];
                const y = matrix.data[base + 2 * pair + 1];
                matrix.data[base + 2 * pair] = x * cosine - y * sine;
                matrix.data[base + 2 * pair + 1] = x * sine + y * cosine;
            }
        }
    }
}

test "matrix multiplication produces expected values" {
    var a = try Matrix.init(std.testing.allocator, 2, 3);
    defer a.deinit();
    @memcpy(a.data, &[_]f32{ 1, 2, 3, 4, 5, 6 });
    var b = try Matrix.init(std.testing.allocator, 3, 2);
    defer b.deinit();
    @memcpy(b.data, &[_]f32{ 7, 8, 9, 10, 11, 12 });
    var c = try matmul(std.testing.allocator, a, b, 2);
    defer c.deinit();
    try std.testing.expectEqualSlices(f32, &[_]f32{ 58, 64, 139, 154 }, c.data);
}

test "transposed matrix multiplication works" {
    var a = try Matrix.init(std.testing.allocator, 1, 2);
    defer a.deinit();
    @memcpy(a.data, &[_]f32{ 1, 2 });
    var b = try Matrix.init(std.testing.allocator, 2, 2);
    defer b.deinit();
    @memcpy(b.data, &[_]f32{ 3, 4, 5, 6 });
    var c = try matmulTransposedRight(std.testing.allocator, a, b, 4);
    defer c.deinit();
    try std.testing.expectEqualSlices(f32, &[_]f32{ 11, 17 }, c.data);
}

test "softmax is normalized and numerically stable" {
    var values = [_]f32{ 1000, 1001, 1002 };
    try softmax(&values);
    try std.testing.expectApproxEqAbs(@as(f32, 1), values[0] + values[1] + values[2], 0.0001);
}

test "RMSNorm and SwiGLU activation primitives" {
    var input = try Matrix.init(std.testing.allocator, 1, 2);
    defer input.deinit();
    @memcpy(input.data, &[_]f32{ 3, 4 });
    var output = try Matrix.init(std.testing.allocator, 1, 2);
    defer output.deinit();
    try rmsNormRows(input, &[_]f32{ 1, 1 }, 0.00001, &output);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8485), output.data[0], 0.001);
    try std.testing.expect(silu(1) > 0.7 and silu(1) < 0.8);
}
