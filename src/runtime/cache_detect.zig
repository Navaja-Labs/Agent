//! Platform cache topology detection for Linux and Windows.
//! Windows uses GetLogicalProcessorInformation; Linux uses sysfs.
const std = @import("std");
const scheduler = @import("smart_cache.zig");

pub const Detection = struct {
    info: scheduler.CacheInfo,
    source: []const u8,
};

fn cpuCount() usize {
    return std.Thread.getCpuCount() catch 1;
}

fn parseSize(text: []const u8) ?usize {
    if (text.len == 0) return null;
    var end = text.len;
    var multiplier: usize = 1;
    const suffix = text[text.len - 1];
    if (suffix == 'K' or suffix == 'k') { multiplier = 1024; end -= 1; }
    if (suffix == 'M' or suffix == 'm') { multiplier = 1024 * 1024; end -= 1; }
    const number = std.fmt.parseInt(usize, text[0..end], 10) catch return null;
    return std.math.mul(usize, number, multiplier) catch null;
}

fn linuxDetect(allocator: std.mem.Allocator) ?scheduler.CacheInfo {
    var dir = std.fs.openDirAbsolute("/sys/devices/system/cpu/cpu0/cache", .{ .iterate = true }) catch return null;
    defer dir.close();
    var result = scheduler.CacheInfo{ .logical_cores = cpuCount(), .detected = false };
    var found = false;
    var seen_l1 = false;
    var seen_l2 = false;
    var seen_l3 = false;
    var iterator = dir.iterate();
    while (tryNext(&iterator)) |entry| {
        if (entry.kind != .directory) continue;
        const base = std.fmt.allocPrint(allocator, "/sys/devices/system/cpu/cpu0/cache/{s}", .{entry.name}) catch continue;
        defer allocator.free(base);
        const level_path = std.fmt.allocPrint(allocator, "{s}/level", .{base}) catch continue;
        defer allocator.free(level_path);
        const type_path = std.fmt.allocPrint(allocator, "{s}/type", .{base}) catch continue;
        defer allocator.free(type_path);
        const size_path = std.fmt.allocPrint(allocator, "{s}/size", .{base}) catch continue;
        defer allocator.free(size_path);
        const level_text = std.fs.cwd().readFileAlloc(allocator, level_path, 32) catch continue;
        defer allocator.free(level_text);
        const type_text = std.fs.cwd().readFileAlloc(allocator, type_path, 64) catch continue;
        defer allocator.free(type_text);
        const size_text = std.fs.cwd().readFileAlloc(allocator, size_path, 64) catch continue;
        defer allocator.free(size_text);
        const level = std.fmt.parseInt(u8, std.mem.trim(u8, level_text, " \r\n\t"), 10) catch continue;
        const cache_type = std.mem.trim(u8, type_text, " \r\n\t");
        const size = parseSize(std.mem.trim(u8, size_text, " \r\n\t")) orelse continue;
        if (level == 1 and std.mem.eql(u8, cache_type, "Data")) { result.l1_data_bytes = if (seen_l1) @max(result.l1_data_bytes, size) else size; seen_l1 = true; }
        if (level == 2) { result.l2_bytes = if (seen_l2) @max(result.l2_bytes, size) else size; seen_l2 = true; }
        if (level == 3) { result.l3_bytes = if (seen_l3) @max(result.l3_bytes, size) else size; seen_l3 = true; }
        found = true;
    }
    if (!found) return null;
    result.detected = true;
    return result;
}

fn tryNext(iterator: *std.fs.Dir.Iterator) ?std.fs.Dir.Entry {
    return iterator.next() catch null;
}

const windows = struct {
    extern "kernel32" fn GetLogicalProcessorInformation(buffer: [*]u8, returned_length: *u32) callconv(.winapi) i32;
};

fn windowsDetect(allocator: std.mem.Allocator) ?scheduler.CacheInfo {
    var required: u32 = 0;
    _ = windows.GetLogicalProcessorInformation(@ptrFromInt(0), &required);
    if (required == 0 or required > 1024 * 1024) return null;
    const buffer = allocator.alloc(u8, required) catch return null;
    defer allocator.free(buffer);
    if (windows.GetLogicalProcessorInformation(buffer.ptr, &required) == 0) return null;

    const pointer_bytes = @sizeOf(usize);
    const union_offset = pointer_bytes + 4;
    const record_size = if (pointer_bytes == 8) 32 else 20;
    var result = scheduler.CacheInfo{ .logical_cores = cpuCount(), .detected = false };
    var seen_l1 = false;
    var seen_l2 = false;
    var seen_l3 = false;
    var offset: usize = 0;
    var found = false;
    while (offset + record_size <= required) : (offset += record_size) {
        const relationship = readU32(buffer[offset + pointer_bytes ..][0..4]);
        if (relationship != 2) continue; // RelationCache
        const level = buffer[offset + union_offset];
        const size = readU32(buffer[offset + union_offset + 4 ..][0..4]);
        if (size == 0) continue;
        if (level == 1) { result.l1_data_bytes = if (seen_l1) @max(result.l1_data_bytes, size) else size; seen_l1 = true; }
        if (level == 2) { result.l2_bytes = if (seen_l2) @max(result.l2_bytes, size) else size; seen_l2 = true; }
        if (level == 3) { result.l3_bytes = if (seen_l3) @max(result.l3_bytes, size) else size; seen_l3 = true; }
        found = true;
    }
    if (!found) return null;
    result.detected = true;
    return result;
}

fn readU32(bytes: []const u8) u32 {
    return std.mem.readInt(u32, bytes[0..4], .little);
}

pub fn detect(allocator: std.mem.Allocator) Detection {
    const arch = @import("builtin").os.tag;
    if (arch == .linux) {
        if (linuxDetect(allocator)) |info| return .{ .info = info, .source = "Linux sysfs" };
    } else if (arch == .windows) {
        if (windowsDetect(allocator)) |info| return .{ .info = info, .source = "Windows GetLogicalProcessorInformation" };
    }
    var fallback = scheduler.CacheInfo.conservativeFallback();
    fallback.logical_cores = cpuCount();
    return .{ .info = fallback, .source = "conservative fallback" };
}

test "cache size parser supports K and M suffixes" {
    try std.testing.expectEqual(@as(?usize, 32 * 1024), parseSize("32K"));
    try std.testing.expectEqual(@as(?usize, 8 * 1024 * 1024), parseSize("8M"));
    try std.testing.expectEqual(@as(?usize, 123), parseSize("123"));
    try std.testing.expectEqual(@as(?usize, null), parseSize("invalid"));
}
