const std = @import("std");

/// Identificador decimal de 50 dígitos derivado de SHA-256(public_key).
/// IMPORTANTE: es una huella legible, NO sustituye la firma Ed25519.
pub const Fingerprint = [50]u8;
const modulus: u256 = 10_000_000_000_000_000_000_000_000_000_000_000_000_000_000_000_000_000;

pub fn fromPublicKey(public_key: []const u8) Fingerprint {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(public_key, &digest, .{});

    var value: u256 = 0;
    for (digest[0..25]) |byte| {
        value = value * 256 + byte;
    }
    value %= modulus;

    var out: Fingerprint = @splat('0');
    var n = value;
    var i: usize = out.len;
    while (n > 0 and i > 0) {
        i -= 1;
        out[i] = @intCast('0' + (n % 10));
        n /= 10;
    }
    return out;
}

pub fn isValid(value: []const u8) bool {
    if (value.len != 50) return false;
    for (value) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

test "fingerprint is exactly 50 decimal digits" {
    const fp = fromPublicKey("Navaja Labs test public key");
    try std.testing.expect(isValid(&fp));
}
