//! NVB tokenizer V1: byte fallback plus an ordered, locally supplied BPE merge table.
//! Token IDs 0..255 are raw bytes, 256 is BOS, 257 is EOS, and 258 is UNK.
//! Merge IDs start at 259. No network access or external tokenizer is required.
const std = @import("std");

pub const bos_id: u32 = 256;
pub const eos_id: u32 = 257;
pub const unk_id: u32 = 258;
pub const first_merge_id: u32 = 259;

pub const Merge = struct {
    left: u32,
    right: u32,
    result: u32,
};

pub const Tokenizer = struct {
    allocator: std.mem.Allocator,
    merges: []const Merge,
    vocab_size: u32,

    pub fn init(allocator: std.mem.Allocator, vocab_size: u32, merges: []const Merge) !Tokenizer {
        if (vocab_size < first_merge_id) return error.InvalidVocabularySize;
        var expected = first_merge_id;
        for (merges) |merge| {
            if (merge.left >= expected or merge.right >= expected or merge.result != expected or
                merge.left == bos_id or merge.left == eos_id or merge.left == unk_id or
                merge.right == bos_id or merge.right == eos_id or merge.right == unk_id)
                return error.InvalidMergeTable;
            expected += 1;
        }
        if (expected > vocab_size) return error.InvalidMergeTable;
        const owned = try allocator.dupe(Merge, merges);
        return .{ .allocator = allocator, .merges = owned, .vocab_size = vocab_size };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.allocator.free(self.merges);
        self.merges = &.{};
    }

    /// Encodes UTF-8 text as bytes and applies merges in rank order.
    /// The output is caller-owned and always fits within input byte length.
    pub fn encode(self: Tokenizer, text: []const u8, add_bos: bool, add_eos: bool) ![]u32 {
        const extra: usize = @as(usize, @intFromBool(add_bos)) + @as(usize, @intFromBool(add_eos));
        const capacity = try std.math.add(usize, text.len, extra);
        const tokens = try self.allocator.alloc(u32, capacity);
        errdefer self.allocator.free(tokens);
        var length: usize = 0;
        if (add_bos) {
            tokens[length] = bos_id;
            length += 1;
        }
        for (text) |byte| {
            tokens[length] = byte;
            length += 1;
        }

        for (self.merges) |merge| {
            var read: usize = @intFromBool(add_bos);
            var write: usize = read;
            while (read < length) {
                if (read + 1 < length and tokens[read] == merge.left and tokens[read + 1] == merge.right) {
                    tokens[write] = merge.result;
                    write += 1;
                    read += 2;
                } else {
                    tokens[write] = tokens[read];
                    write += 1;
                    read += 1;
                }
            }
            length = write;
        }
        if (add_eos) {
            tokens[length] = eos_id;
            length += 1;
        }
        return try self.allocator.realloc(tokens, length);
    }

    /// Decodes byte tokens and recursively expands BPE merge tokens.
    pub fn decode(self: Tokenizer, ids: []const u32) ![]u8 {
        var output: std.ArrayList(u8) = .empty;
        errdefer output.deinit(self.allocator);
        for (ids) |id| try self.appendToken(&output, id, 0);
        return output.toOwnedSlice(self.allocator);
    }

    fn appendToken(self: Tokenizer, output: *std.ArrayList(u8), id: u32, depth: usize) anyerror!void {
        if (id < 256) {
            try output.append(self.allocator, @intCast(id));
            return;
        }
        if (id == bos_id or id == eos_id) return;
        if (id == unk_id) {
            try output.appendSlice(self.allocator, "[UNK]");
            return;
        }
        if (depth > self.merges.len) return error.InvalidMergeTable;
        for (self.merges) |merge| {
            if (merge.result == id) {
                try self.appendToken(output, merge.left, depth + 1);
                try self.appendToken(output, merge.right, depth + 1);
                return;
            }
        }
        return error.InvalidTokenId;
    }
};

test "byte fallback round-trips UTF-8 without external files" {
    var tokenizer = try Tokenizer.init(std.testing.allocator, 32_000, &.{});
    defer tokenizer.deinit();
    const source = "Navaja Labs — NVB";
    const ids = try tokenizer.encode(source, true, true);
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(bos_id, ids[0]);
    try std.testing.expectEqual(eos_id, ids[ids.len - 1]);
    const decoded = try tokenizer.decode(ids);
    defer std.testing.allocator.free(decoded);
    try std.testing.expectEqualStrings(source, decoded);
}

test "BPE merge tables cannot consume reserved special tokens" {
    const invalid = [_]Merge{.{ .left = bos_id, .right = 'a', .result = first_merge_id }};
    try std.testing.expectError(error.InvalidMergeTable, Tokenizer.init(std.testing.allocator, 320, &invalid));
}

test "ordered BPE merges compress repeated byte pairs" {
    const merges = [_]Merge{
        .{ .left = 'a', .right = 'b', .result = first_merge_id },
        .{ .left = first_merge_id, .right = 'c', .result = first_merge_id + 1 },
    };
    var tokenizer = try Tokenizer.init(std.testing.allocator, 320, &merges);
    defer tokenizer.deinit();
    const ids = try tokenizer.encode("abcabc", false, false);
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 2), ids.len);
    const decoded = try tokenizer.decode(ids);
    defer std.testing.allocator.free(decoded);
    try std.testing.expectEqualStrings("abcabc", decoded);
}
