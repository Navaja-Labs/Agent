const std = @import("std");
const Ed25519 = std.crypto.sign.Ed25519;

extern "c" fn getchar() c_int;
const CFile = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*CFile;
extern "c" fn fseek(file: *CFile, offset: c_long, origin: c_int) c_int;
extern "c" fn ftell(file: *CFile) c_long;
extern "c" fn fread(ptr: [*]u8, size: usize, count: usize, file: *CFile) usize;
extern "c" fn fclose(file: *CFile) c_int;
extern "c" fn ferror(file: *CFile) c_int;

const allocator = std.heap.page_allocator;
const max_manifest_size = 1024 * 1024;
const max_model_size = 2 * 1024 * 1024 * 1024;
const trusted_public_key: [Ed25519.PublicKey.encoded_length]u8 = @splat(0);

const VerifiedManifest = struct {
    package: []const u8,
    version: []const u8,
    expected_hash: []const u8,
    model_name: []const u8,
};

fn readLineAlloc(a: std.mem.Allocator) ![]u8 {
    var line: std.ArrayList(u8) = .empty;
    errdefer line.deinit(a);
    while (true) {
        const ch = getchar();
        if (ch == -1 or ch == 10) break;
        if (ch != 13) try line.append(a, @intCast(ch));
        if (line.items.len > 4096) return error.InputTooLong;
    }
    return try line.toOwnedSlice(a);
}

fn openFile(path: []const u8, open_error: anyerror) !*CFile {
    const path_z = try allocator.alloc(u8, path.len + 1);
    defer allocator.free(path_z);
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;
    const path_ptr: [*:0]const u8 = @ptrCast(path_z.ptr);
    return fopen(path_ptr, "rb") orelse open_error;
}

fn readSmallFile(path: []const u8, limit: usize, open_error: anyerror) ![]u8 {
    const file = try openFile(path, open_error);
    defer _ = fclose(file);
    if (fseek(file, 0, 2) != 0) return error.FileSeekFailed;
    const end = ftell(file);
    if (end < 0) return error.FileSizeFailed;
    const size: usize = @intCast(end);
    if (size > limit) return error.FileTooLarge;
    if (fseek(file, 0, 0) != 0) return error.FileSeekFailed;
    const buffer = try allocator.alloc(u8, size);
    errdefer allocator.free(buffer);
    if (size != 0 and fread(buffer.ptr, 1, size, file) != size)
        return error.FileReadFailed;
    return buffer;
}

fn readGgufHeader(path: []const u8) !void {
    const file = try openFile(path, error.ModelFileOpenFailed);
    defer _ = fclose(file);
    var header: [24]u8 = undefined;
    if (fread(&header, 1, header.len, file) != header.len)
        return error.GgufTooSmall;
    try verifyGguf(&header);
}

fn verifyFileHash(path: []const u8, expected: []const u8) !void {
    const file = try openFile(path, error.ModelFileOpenFailed);
    defer _ = fclose(file);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buffer: [64 * 1024]u8 = undefined;
    var total: usize = 0;

    while (true) {
        const amount = fread(&buffer, 1, buffer.len, file);
        if (amount != 0) {
            if (amount > max_model_size - total) return error.ModelTooLarge;
            total += amount;
            hasher.update(buffer[0..amount]);
        }
        if (amount < buffer.len) {
            if (ferror(file) != 0) return error.FileReadFailed;
            break;
        }
    }

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const actual = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, expected, &actual)) return error.ModelHashMismatch;
}

fn verifyGguf(bytes: []const u8) !void {
    if (bytes.len < 24) return error.GgufTooSmall;
    if (!std.mem.eql(u8, bytes[0..4], "GGUF")) return error.InvalidGgufMagic;
    const version = readU32Le(bytes[4..8]);
    if (version < 2 or version > 3) return error.UnsupportedGgufVersion;
    const tensor_count = readU64Le(bytes[8..16]);
    const metadata_count = readU64Le(bytes[16..24]);
    if (tensor_count > 1_000_000 or metadata_count > 1_000_000)
        return error.InvalidGgufHeader;
}

fn parseManifest(bytes: []const u8) !VerifiedManifest {
    if (bytes.len == 0 or bytes.len > max_manifest_size) return error.InvalidManifestSize;
    if (bytes[bytes.len - 1] != 10 or std.mem.indexOfScalar(u8, bytes, 13) != null)
        return error.NonCanonicalManifest;
    var lines = std.mem.splitScalar(u8, bytes, 10);
    if (!std.mem.eql(u8, lines.next() orelse return error.InvalidManifest, "NAVAJA-NVB-MANIFEST-V1"))
        return error.InvalidManifestVersion;
    const package_line = lines.next() orelse return error.MissingPackage;
    const version_line = lines.next() orelse return error.MissingVersion;
    const platform_line = lines.next() orelse return error.MissingPlatform;
    if (!std.mem.startsWith(u8, package_line, "package=") or
        !std.mem.startsWith(u8, version_line, "version=") or
        !std.mem.startsWith(u8, platform_line, "platform=")) return error.InvalidManifestMetadata;
    const package = package_line[8..];
    const version = version_line[8..];
    if (!validIdentifier(package) or !validIdentifier(version) or
        !validIdentifier(platform_line[9..])) return error.InvalidManifestMetadata;
    const file_line = lines.next() orelse return error.MissingModelEntry;
    if (!std.mem.startsWith(u8, file_line, "file=")) return error.InvalidModelEntry;
    const body = file_line[5..];
    const tab = std.mem.indexOfScalar(u8, body, 9) orelse return error.InvalidModelEntry;
    const hash = body[0..tab];
    const model_name = body[tab + 1 ..];
    if (hash.len != 64 or !isLowerHex(hash)) return error.InvalidManifestHash;
    if (!safeFilename(model_name) or !std.mem.endsWith(u8, model_name, ".gguf"))
        return error.InvalidManifestPath;
    const trailing_line = lines.next() orelse return error.InvalidManifest;
    if (trailing_line.len != 0) return error.MultipleManifestEntries;
    if (lines.next()) |_| return error.MultipleManifestEntries;
    return .{ .package = package, .version = version, .expected_hash = hash, .model_name = model_name };
}

fn readU32Le(s: []const u8) u32 {
    return @as(u32, s[0]) | (@as(u32, s[1]) << 8) | (@as(u32, s[2]) << 16) | (@as(u32, s[3]) << 24);
}
fn readU64Le(s: []const u8) u64 {
    var value: u64 = 0;
    for (s[0..8], 0..) |byte, index| value |= @as(u64, byte) << @intCast(index * 8);
    return value;
}
fn allZero(s: []const u8) bool {
    for (s) |byte| if (byte != 0) return false;
    return true;
}

fn validIdentifier(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9')) and c != '-' and c != '_' and c != '.') return false;
    }
    return true;
}
fn safeFilename(s: []const u8) bool {
    if (s.len == 0 or std.mem.indexOfAny(u8, s, "/\\:") != null or
        std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return false;
    return true;
}
fn isLowerHex(s: []const u8) bool {
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    return true;
}
fn verifySignature(manifest: []const u8, signature_bytes: []const u8) !void {
    if (trusted_public_key.len != Ed25519.PublicKey.encoded_length or
        allZero(&trusted_public_key)) return error.TrustedKeyNotConfigured;
    if (signature_bytes.len != Ed25519.Signature.encoded_length) return error.InvalidSignatureLength;
    const key = try Ed25519.PublicKey.fromBytes(trusted_public_key);
    var sig_raw: [Ed25519.Signature.encoded_length]u8 = undefined;
    @memcpy(&sig_raw, signature_bytes);
    const sig = Ed25519.Signature.fromBytes(sig_raw);
    try sig.verify(manifest, key);
}

fn pathBasename(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfAny(u8, path, "/\\\\")) |index| return path[index + 1 ..];
    return path;
}

fn verifyModel(path: []const u8) !void {
    try readGgufHeader(path);

    const manifest_path = try std.fmt.allocPrint(allocator, "{s}.nvb-manifest", .{path});
    defer allocator.free(manifest_path);
    const signature_path = try std.fmt.allocPrint(allocator, "{s}.sig", .{manifest_path});
    defer allocator.free(signature_path);

    const manifest_bytes = try readSmallFile(manifest_path, max_manifest_size, error.ManifestNotFound);
    defer allocator.free(manifest_bytes);
    const signature = try readSmallFile(signature_path, Ed25519.Signature.encoded_length, error.SignatureNotFound);
    defer allocator.free(signature);

    const manifest = try parseManifest(manifest_bytes);
    const basename = pathBasename(path);
    if (!std.mem.eql(u8, basename, manifest.model_name)) return error.ManifestModelNameMismatch;
    try verifyFileHash(path, manifest.expected_hash);
    try verifySignature(manifest_bytes, signature);
    std.debug.print("\nModelo autentico: {s} v{s}\n", .{ manifest.package, manifest.version });
}

pub fn main() void {
    std.debug.print(
        \\========================================
        \\       NVB LAUNCHER | NAVAJA LABS
        \\========================================
        \\Autenticacion local de modelos GGUF
        \\Escribe la ruta del archivo .gguf.
        \\Ruta: 
    , .{});
    const path = readLineAlloc(allocator) catch {
        std.debug.print("\nNo se pudo leer la ruta.\n", .{});
        return;
    };
    defer allocator.free(path);
    if (path.len == 0) {
        std.debug.print("No se indico ningun archivo.\n", .{});
        return;
    }
    if (!std.mem.endsWith(u8, path, ".gguf")) {
        std.debug.print("Rechazado: el archivo debe terminar en .gguf.\n", .{});
        return;
    }
    verifyModel(path) catch |err| {
        std.debug.print("Verificacion rechazada: {s}\n", .{@errorName(err)});
        if (err == error.TrustedKeyNotConfigured) {
            std.debug.print("La clave publica raiz de Navaja Labs aun no esta configurada. No se acepta el modelo.\n", .{});
        }
        return;
    };
    std.debug.print("Integridad y firma verificadas. Runtime de inferencia: pendiente de integrar.\n", .{});
}

test "identifies GGUF magic and supported versions" {
    var header: [24]u8 = @splat(0);
    @memcpy(header[0..4], "GGUF");
    std.mem.writeInt(u32, header[4..8], 3, .little);
    try verifyGguf(&header);
    header[0] = 'X';
    try std.testing.expectError(error.InvalidGgufMagic, verifyGguf(&header));
}
test "manifest parser accepts canonical one-model manifest" {
    const data = "NAVAJA-NVB-MANIFEST-V1\npackage=nvb-nano-q4-1b\nversion=0.1.0\nplatform=linux-x86_64\nfile=0000000000000000000000000000000000000000000000000000000000000000\tmodel.gguf\n";
    const parsed = try parseManifest(data);
    try std.testing.expectEqualStrings("nvb-nano-q4-1b", parsed.package);
    try std.testing.expectEqualStrings("model.gguf", parsed.model_name);
}
test "manifest rejects path traversal" {
    const data = "NAVAJA-NVB-MANIFEST-V1\npackage=nvb\nversion=1\nplatform=linux\nfile=0000000000000000000000000000000000000000000000000000000000000000\t../model.gguf\n";
    try std.testing.expectError(error.InvalidManifestPath, parseManifest(data));
}
