const std = @import("std");
const Ed25519 = std.crypto.sign.Ed25519;

pub const public_key_length = Ed25519.PublicKey.encoded_length;
pub const signature_length = Ed25519.Signature.encoded_length;

/// Verifica una firma Ed25519 sobre los bytes exactos del manifiesto.
pub fn verify(
    message: []const u8,
    signature_bytes: []const u8,
    public_key_bytes: []const u8,
) !void {
    if (signature_bytes.len != signature_length) return error.InvalidSignatureLength;
    if (public_key_bytes.len != public_key_length) return error.InvalidPublicKeyLength;

    const sig_raw: [signature_length]u8 = signature_bytes[0..signature_length].*;
    const key_raw: [public_key_length]u8 = public_key_bytes[0..public_key_length].*;
    const public_key = try Ed25519.PublicKey.fromBytes(key_raw);
    const signature = Ed25519.Signature.fromBytes(sig_raw);
    try signature.verify(message, public_key);
}

test "Ed25519 accepts authentic message and rejects altered message" {
    var seed: [Ed25519.KeyPair.seed_length]u8 = undefined;
    @memset(&seed, 0x42);
    const key_pair = try Ed25519.KeyPair.generateDeterministic(seed);
    const message = "NAVAJA-NVB-MANIFEST-V1\npackage=nvb-nano-q4-1b";
    const signature = try key_pair.sign(message, null);
    const signature_bytes = signature.toBytes();
    const public_key_bytes = key_pair.public_key.toBytes();

    try verify(message, &signature_bytes, &public_key_bytes);
    try std.testing.expectError(
        error.SignatureVerificationFailed,
        verify("altered manifest", &signature_bytes, &public_key_bytes),
    );
}

test "Ed25519 rejects malformed lengths" {
    const short_key = [_]u8{0};
    try std.testing.expectError(
        error.InvalidSignatureLength,
        verify("x", "short", &short_key),
    );
}
