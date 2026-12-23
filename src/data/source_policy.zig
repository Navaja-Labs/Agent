const std = @import("std");

/// Política de adquisición: solo HTTPS y hosts expresamente permitidos.
/// La lista es deliberadamente pequeña; añadir un host requiere revisión.
pub const allowed_hosts = [_][]const u8{
    "huggingface.co",
    "www.gutenberg.org",
    "data.commoncrawl.org",
};

pub const Source = struct {
    id: []const u8,
    url: []const u8,
    license: []const u8,
    sha256: []const u8,
    approved_by_operator: bool = false,
};

pub const PolicyError = error{
    EmptyIdentifier,
    InvalidIdentifier,
    OperatorApprovalRequired,
    HttpsRequired,
    HostNotAllowed,
    CredentialsNotAllowed,
    UnsupportedLicense,
    InvalidSha256,
};

/// No descarga ni ejecuta contenido. Valida una entrada de catálogo antes
/// de que una futura capa de transporte pueda solicitarla.
pub fn validateSource(source: Source) PolicyError!void {
    if (source.id.len == 0) return error.EmptyIdentifier;
    for (source.id) |c| {
        if (!((c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '-' or c == '_'))
            return error.InvalidIdentifier;
    }
    if (!source.approved_by_operator) return error.OperatorApprovalRequired;
    if (!std.mem.startsWith(u8, source.url, "https://")) return error.HttpsRequired;

    const authority_and_path = source.url["https://".len..];
    const authority_end = std.mem.indexOfAny(u8, authority_and_path, "/?#") orelse authority_and_path.len;
    const authority = authority_and_path[0..authority_end];
    if (authority.len == 0 or std.mem.indexOfScalar(u8, authority, '@') != null)
        return error.CredentialsNotAllowed;

    const host = if (std.mem.endsWith(u8, authority, ":443"))
        authority[0 .. authority.len - 4]
    else
        authority;
    if (std.mem.indexOfScalar(u8, host, ':') != null) return error.HostNotAllowed;

    var host_allowed = false;
    for (allowed_hosts) |allowed| {
        if (std.ascii.eqlIgnoreCase(host, allowed)) {
            host_allowed = true;
            break;
        }
    }
    if (!host_allowed) return error.HostNotAllowed;

    if (!isAllowedLicense(source.license)) return error.UnsupportedLicense;
    if (!isSha256(source.sha256)) return error.InvalidSha256;
}

pub fn isAllowedLicense(value: []const u8) bool {
    const approved = [_][]const u8{
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "MIT",
        "Apache-2.0",
        "Public-Domain",
    };
    for (approved) |license| {
        if (std.mem.eql(u8, value, license)) return true;
    }
    return false;
}

fn isSha256(value: []const u8) bool {
    if (value.len != 64) return false;
    for (value) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

test "accepts only an explicitly approved HTTPS source on an allowlisted host" {
    try validateSource(.{
        .id = "es-corpus-001",
        .url = "https://huggingface.co/datasets/example/corpus",
        .license = "CC-BY-4.0",
        .sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        .approved_by_operator = true,
    });
}

test "rejects unapproved source, HTTP, credentials, unknown hosts and unknown licenses" {
    const digest = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    try std.testing.expectError(error.OperatorApprovalRequired, validateSource(.{
        .id = "dataset",
        .url = "https://huggingface.co/datasets/example",
        .license = "CC0-1.0",
        .sha256 = digest,
    }));
    try std.testing.expectError(error.HttpsRequired, validateSource(.{
        .id = "dataset",
        .url = "http://huggingface.co/datasets/example",
        .license = "CC0-1.0",
        .sha256 = digest,
        .approved_by_operator = true,
    }));
    try std.testing.expectError(error.CredentialsNotAllowed, validateSource(.{
        .id = "dataset",
        .url = "https://user@huggingface.co/datasets/example",
        .license = "CC0-1.0",
        .sha256 = digest,
        .approved_by_operator = true,
    }));
    try std.testing.expectError(error.HostNotAllowed, validateSource(.{
        .id = "dataset",
        .url = "https://example.com/data",
        .license = "CC0-1.0",
        .sha256 = digest,
        .approved_by_operator = true,
    }));
    try std.testing.expectError(error.UnsupportedLicense, validateSource(.{
        .id = "dataset",
        .url = "https://huggingface.co/datasets/example",
        .license = "unknown",
        .sha256 = digest,
        .approved_by_operator = true,
    }));
}

test "rejects malformed identifiers and hashes" {
    try std.testing.expectError(error.InvalidIdentifier, validateSource(.{
        .id = "../dataset",
        .url = "https://huggingface.co/data",
        .license = "CC0-1.0",
        .sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        .approved_by_operator = true,
    }));
    try std.testing.expectError(error.InvalidSha256, validateSource(.{
        .id = "dataset",
        .url = "https://huggingface.co/data",
        .license = "CC0-1.0",
        .sha256 = "not-a-hash",
        .approved_by_operator = true,
    }));
}
