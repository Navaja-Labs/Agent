const std = @import("std");

pub const TensorError = error{
    InvalidShape,
    DimensionOverflow,
    DataLengthMismatch,
    ShapeMismatch,
    InvalidMatMulDimensions,
};

pub const Tensor = struct {
    allocator: std.mem.Allocator,
    shape: []usize,
    data: []f32,

    pub fn init(allocator: std.mem.Allocator, shape: []const usize) !Tensor {
        const owned_shape = try allocator.dupe(usize, shape);
        errdefer allocator.free(owned_shape);

        var count: usize = 1;
        for (shape) |dimension| {
            if (dimension == 0) return TensorError.InvalidShape;
            count = std.math.mul(usize, count, dimension) catch
                return TensorError.DimensionOverflow;
        }

        const data = try allocator.alloc(f32, count);
        @memset(data, 0.0);

        return .{
            .allocator = allocator,
            .shape = owned_shape,
            .data = data,
        };
    }

    pub fn fromSlice(
        allocator: std.mem.Allocator,
        shape: []const usize,
        values: []const f32,
    ) !Tensor {
        var result = try Tensor.init(allocator, shape);
        errdefer result.deinit();

        if (result.data.len != values.len) return TensorError.DataLengthMismatch;
        @memcpy(result.data, values);
        return result;
    }

    pub fn deinit(self: *Tensor) void {
        self.allocator.free(self.data);
        self.allocator.free(self.shape);
        self.* = undefined;
    }

    pub fn add(a: *const Tensor, b: *const Tensor) !Tensor {
        if (!std.mem.eql(usize, a.shape, b.shape)) return TensorError.ShapeMismatch;

        const result = try Tensor.init(a.allocator, a.shape);
        for (result.data, 0..) |*value, i| {
            value.* = a.data[i] + b.data[i];
        }
        return result;
    }

    pub fn multiplyElementwise(a: *const Tensor, b: *const Tensor) !Tensor {
        if (!std.mem.eql(usize, a.shape, b.shape)) return TensorError.ShapeMismatch;

        const result = try Tensor.init(a.allocator, a.shape);
        for (result.data, 0..) |*value, i| {
            value.* = a.data[i] * b.data[i];
        }
        return result;
    }

    pub fn sum(self: *const Tensor) f32 {
        var total: f32 = 0.0;
        for (self.data) |value| total += value;
        return total;
    }

    pub fn matmul(a: *const Tensor, b: *const Tensor) !Tensor {
        if (a.shape.len != 2 or b.shape.len != 2)
            return TensorError.InvalidMatMulDimensions;

        const rows = a.shape[0];
        const inner = a.shape[1];
        const b_inner = b.shape[0];
        const columns = b.shape[1];

        if (inner != b_inner) return TensorError.ShapeMismatch;

        const output_shape = [_]usize{ rows, columns };
        var result = try Tensor.init(a.allocator, &output_shape);

        for (0..rows) |row| {
            for (0..columns) |column| {
                var value: f32 = 0.0;
                for (0..inner) |k| {
                    value += a.data[row * inner + k] * b.data[k * columns + column];
                }
                result.data[row * columns + column] = value;
            }
        }

        return result;
    }
};

test "tensor creates zero-filled storage and preserves shape" {
    var tensor = try Tensor.init(std.testing.allocator, &.{ 2, 2 });
    defer tensor.deinit();

    try std.testing.expectEqual(@as(usize, 4), tensor.data.len);
    try std.testing.expectEqual(@as(usize, 2), tensor.shape[0]);
    try std.testing.expectEqual(@as(f32, 0.0), tensor.data[0]);
}

test "tensor addition and elementwise multiplication" {
    var a = try Tensor.fromSlice(std.testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    defer a.deinit();
    var b = try Tensor.fromSlice(std.testing.allocator, &.{ 2, 2 }, &.{ 5, 6, 7, 8 });
    defer b.deinit();

    var added = try Tensor.add(&a, &b);
    defer added.deinit();
    try std.testing.expectEqualSlices(f32, &.{ 6, 8, 10, 12 }, added.data);

    var multiplied = try Tensor.multiplyElementwise(&a, &b);
    defer multiplied.deinit();
    try std.testing.expectEqualSlices(f32, &.{ 5, 12, 21, 32 }, multiplied.data);
}

test "tensor reduction sums all elements" {
    var tensor = try Tensor.fromSlice(std.testing.allocator, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer tensor.deinit();

    try std.testing.expectEqual(@as(f32, 21.0), tensor.sum());
}

test "matrix multiplication computes expected result" {
    var a = try Tensor.fromSlice(std.testing.allocator, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer a.deinit();
    var b = try Tensor.fromSlice(std.testing.allocator, &.{ 3, 2 }, &.{ 7, 8, 9, 10, 11, 12 });
    defer b.deinit();

    var result = try Tensor.matmul(&a, &b);
    defer result.deinit();

    try std.testing.expectEqualSlices(f32, &.{ 58, 64, 139, 154 }, result.data);
}

test "tensor rejects incompatible shapes and mismatched data" {
    try std.testing.expectError(
        TensorError.DataLengthMismatch,
        Tensor.fromSlice(std.testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 3 }),
    );

    var a = try Tensor.init(std.testing.allocator, &.{ 2, 2 });
    defer a.deinit();
    var b = try Tensor.init(std.testing.allocator, &.{ 4 });
    defer b.deinit();

    try std.testing.expectError(TensorError.ShapeMismatch, Tensor.add(&a, &b));
}
