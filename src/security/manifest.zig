const std = @import("std");

pub const Entry = struct { path: []const u8, sha256_hex: []const u8 };
pub const Manifest = struct {
    package: []const u8,
    version: []const u8,
    platform: []const u8,
    entries: []Entry,
};

const max_manifest_bytes = 1024 * 1024;
const max_entries = 4096;

pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !Manifest {
    if (bytes.len == 0 or bytes.len > max_manifest_bytes) return error.InvalidManifestSize;
    if (std.mem.indexOfScalar(u8, bytes, '\r') != null) return error.NonCanonicalLineEnding;
    if (bytes[bytes.len - 1] != '\n') return error.MissingFinalNewline;

    var lines = std.mem.splitScalar(u8, bytes, '\n');
    if (!std.mem.eql(u8, lines.next() orelse return error.EmptyManifest, "NAVAJA-NVB-MANIFEST-V1"))
        return error.UnsupportedManifestVersion;

    const package = try fieldValue(lines.next() orelse return error.MissingPackage, "package=");
    const version = try fieldValue(lines.next() orelse return error.MissingVersion, "version=");
    const platform = try fieldValue(lines.next() orelse return error.MissingPlatform, "platform=");
    if (!validIdentifier(package) or !validIdentifier(version) or !validIdentifier(platform))
        return error.InvalidMetadata;

    var entries = std.ArrayList(Entry).init(allocator);
    errdefer entries.deinit();
    var previous_path: ?[]const u8 = null;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        if (entries.items.len >= max_entries) return error.TooManyEntries;
        if (!std.mem.startsWith(u8, line, "file=")) return error.InvalidEntry;
        const body = line[5..];
        const tab = std.mem.indexOfScalar(u8, body, '\t') orelse return error.InvalidEntry;
        const hash = body[0..tab];
        const path = body[tab + 1 ..];
        if (hash.len != 64 or !isLowerHex(hash)) return error.InvalidHash;
        if (!validRelativePath(path)) return error.InvalidPath;
        if (previous_path) |previous| {
            if (std.mem.order(u8, previous, path) != .lt) return error.EntriesNotStrictlySorted;
        }
        try entries.append(.{ .path = path, .sha256_hex = hash });
        previous_path = path;
    }
    if (entries.items.len == 0) return error.EmptyFileList;
    return .{
        .package = package,
        .version = version,
        .platform = platform,
        .entries = try entries.toOwnedSlice(),
    };
}

pub fn verifyFileHash(expected_hex: []const u8, contents: []const u8) !void {
    if (expected_hex.len != 64 or !isLowerHex(expected_hex)) return error.InvalidHash;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(contents, &digest, .{});
    const actual = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, expected_hex, &actual)) return error.FileHashMismatch;
}

fn fieldValue(line: []const u8, prefix: []const u8) ![]const u8 {
    if (!std.mem.startsWith(u8, line, prefix)) return error.InvalidMetadata;
    const value = line[prefix.len..];
    if (value.len == 0 or std.mem.indexOfAny(u8, value, " \t") != null) return error.InvalidMetadata;
    return value;
}
fn validIdentifier(value: []const u8) bool {
    if (value.len == 0) return false;
    for (value) |c| {
        if (!((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or c == '-' or c == '_' or c == '.')) return false;
    }
    return true;
}
fn isLowerHex(value: []const u8) bool {
    for (value) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}
fn validRelativePath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/' or path[0] == '\\' or
        std.mem.indexOfScalar(u8, path, '\\') != null or
        std.mem.indexOfScalar(u8, path, ':') != null) return false;
    var components = std.mem.splitScalar(u8, path, '/');
    while (components.next()) |component| {
        if (component.len == 0 or std.mem.eql(u8, component, ".") or
            std.mem.eql(u8, component, "..")) return false;
    }
    return true;
}

test "parses canonical manifest" {
    const allocator = std.testing.allocator;
    const bytes = "NAVAJA-NVB-MANIFEST-V1\n" ++
        "package=nvb-nano-q4-1b\nversion=0.1.0\nplatform=linux-x86_64\n" ++
        "file=0000000000000000000000000000000000000000000000000000000000000000\tmodel.gguf\n";
    const parsed = try parse(allocator, bytes);
    defer allocator.free(parsed.entries);
    try std.testing.expectEqualStrings("nvb-nano-q4-1b", parsed.package);
    try std.testing.expectEqual(@as(usize, 1), parsed.entries.len);
}
test "rejects traversal and absolute paths" {
    const allocator = std.testing.allocator;
    const prefix = "NAVAJA-NVB-MANIFEST-V1\npackage=nvb\nversion=1\nplatform=linux\n";
    const traversal = prefix ++ "file=0000000000000000000000000000000000000000000000000000000000000000\t../evil\n";
    try std.testing.expectError(error.InvalidPath, parse(allocator, traversal));
    const absolute = prefix ++ "file=0000000000000000000000000000000000000000000000000000000000000000\t/etc/passwd\n";
    try std.testing.expectError(error.InvalidPath, parse(allocator, absolute));
}
test "rejects unsorted entries and malformed hashes" {
    const allocator = std.testing.allocator;
    const prefix = "NAVAJA-NVB-MANIFEST-V1\npackage=nvb\nversion=1\nplatform=linux\n";
    const unsorted = prefix ++
        "file=0000000000000000000000000000000000000000000000000000000000000000\tz.bin\n" ++
        "file=0000000000000000000000000000000000000000000000000000000000000000\ta.bin\n";
    try std.testing.expectError(error.EntriesNotStrictlySorted, parse(allocator, unsorted));
    const bad_hash = prefix ++ "file=XYZ\tmodel.gguf\n";
    try std.testing.expectError(error.InvalidHash, parse(allocator, bad_hash));
}
test "verifies SHA-256 file digest" {
    try verifyFileHash("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824", "hello");
    try std.testing.expectError(error.FileHashMismatch, verifyFileHash(
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824", "hello!",
    ));
}
