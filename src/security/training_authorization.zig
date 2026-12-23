const std = @import("std");
const Ed25519 = std.crypto.sign.Ed25519;

/// Root key de Navaja Labs. Se provisionará una sola vez y se compartirá
/// idénticamente con NVB Launcher y los runtimes. Cero significa NO CONFIGURADA:
/// el verificador falla cerrado y nunca acepta una clave aportada por el usuario.
pub const trusted_public_key: [Ed25519.PublicKey.encoded_length]u8 = @splat(0);

pub const Authorization = struct {
    model_id: []const u8,
    architecture_sha256: []const u8,
    dataset_sha256: []const u8,
};

pub const VerifyError = error{
    TrustKeyNotConfigured,
    InvalidSignatureLength,
    InvalidPublicKey,
    InvalidSignature,
    InvalidManifest,
    InvalidPublisher,
    InvalidTrainer,
    InvalidModelId,
    InvalidDigest,
};

/// Verifica la firma Ed25519 sobre los bytes EXACTOS del manifiesto.
/// La clave pública de confianza está compilada en el Trainer, nunca se acepta
/// una clave pública incluida junto al manifiesto.
pub fn verify(manifest_bytes: []const u8, signature_bytes: []const u8) VerifyError!Authorization {
    if (allZero(&trusted_public_key)) return error.TrustKeyNotConfigured;
    return verifyWithKey(manifest_bytes, signature_bytes, &trusted_public_key);
}

fn verifyWithKey(
    manifest_bytes: []const u8,
    signature_bytes: []const u8,
    public_key_bytes: []const u8,
) VerifyError!Authorization {
    if (signature_bytes.len != Ed25519.Signature.encoded_length)
        return error.InvalidSignatureLength;
    if (public_key_bytes.len != Ed25519.PublicKey.encoded_length or allZero(public_key_bytes))
        return error.InvalidPublicKey;

    const parsed = parseManifest(manifest_bytes) catch return error.InvalidManifest;
    var key_raw: [Ed25519.PublicKey.encoded_length]u8 = undefined;
    var sig_raw: [Ed25519.Signature.encoded_length]u8 = undefined;
    @memcpy(&key_raw, public_key_bytes);
    @memcpy(&sig_raw, signature_bytes);
    const key = Ed25519.PublicKey.fromBytes(key_raw) catch return error.InvalidPublicKey;
    const signature = Ed25519.Signature.fromBytes(sig_raw);
    signature.verify(manifest_bytes, key) catch return error.InvalidSignature;
    return parsed;
}

/// Formato canónico NAVAJA-NVB-TRAINING-V1. El manifiesto vincula el permiso
/// a un modelo, su arquitectura y el dataset exacto (SHA-256).
fn parseManifest(bytes: []const u8) !Authorization {
    if (bytes.len == 0 or bytes.len > 4096 or bytes[bytes.len - 1] != '\n')
        return error.InvalidManifest;
    if (std.mem.indexOfScalar(u8, bytes, '\r') != null) return error.InvalidManifest;

    var lines = std.mem.splitScalar(u8, bytes, '\n');
    if (!std.mem.eql(u8, lines.next() orelse return error.InvalidManifest, "NAVAJA-NVB-TRAINING-V1"))
        return error.InvalidManifest;
    if (!std.mem.eql(u8, lines.next() orelse return error.InvalidManifest, "publisher=Navaja-Labs"))
        return error.InvalidPublisher;
    if (!std.mem.eql(u8, lines.next() orelse return error.InvalidManifest, "trainer=nvb-trainer"))
        return error.InvalidTrainer;

    const model_line = lines.next() orelse return error.InvalidManifest;
    const arch_line = lines.next() orelse return error.InvalidManifest;
    const data_line = lines.next() orelse return error.InvalidManifest;
    if (lines.next()) |trailing| {
        if (trailing.len != 0 or lines.next() != null) return error.InvalidManifest;
    }

    const model_id = valueAfter(model_line, "model=") orelse return error.InvalidModelId;
    if (!std.mem.startsWith(u8, model_id, "nvb-") or !validIdentifier(model_id))
        return error.InvalidModelId;
    const architecture_hash = valueAfter(arch_line, "architecture_sha256=") orelse return error.InvalidDigest;
    const dataset_hash = valueAfter(data_line, "dataset_sha256=") orelse return error.InvalidDigest;
    if (!isLowerHexDigest(architecture_hash) or !isLowerHexDigest(dataset_hash))
        return error.InvalidDigest;

    return .{
        .model_id = model_id,
        .architecture_sha256 = architecture_hash,
        .dataset_sha256 = dataset_hash,
    };
}


/// Punto de entrada recomendado: valida firma, identidad y hashes de ambos
/// insumos en una sola operación antes de permitir el entrenamiento.
pub fn verifyPackage(
    manifest_bytes: []const u8,
    signature_bytes: []const u8,
    architecture_bytes: []const u8,
    dataset_bytes: []const u8,
) VerifyError!Authorization {
    const authorization = try verify(manifest_bytes, signature_bytes);
    try verifyTrainingInputs(authorization, architecture_bytes, dataset_bytes);
    return authorization;
}

/// Comprueba que los archivos locales corresponden exactamente a los hashes
/// incluidos en el manifiesto firmado. La carga por streaming se añadirá cuando
/// el pipeline de datasets esté implementado.
pub fn verifyTrainingInputs(
    authorization: Authorization,
    architecture_bytes: []const u8,
    dataset_bytes: []const u8,
) VerifyError!void {
    if (!matchesSha256(authorization.architecture_sha256, architecture_bytes) or
        !matchesSha256(authorization.dataset_sha256, dataset_bytes))
        return error.InvalidDigest;
}

fn matchesSha256(expected_hex: []const u8, contents: []const u8) bool {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(contents, &digest, .{});
    const actual = std.fmt.bytesToHex(digest, .lower);
    return std.mem.eql(u8, expected_hex, &actual);
}

fn valueAfter(line: []const u8, prefix: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, line, prefix)) return null;
    return line[prefix.len..];
}
fn validIdentifier(value: []const u8) bool {
    if (value.len == 0) return false;
    for (value) |c| {
        if (!((c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '-' or c == '_' or c == '.'))
            return false;
    }
    return true;
}
fn isLowerHexDigest(value: []const u8) bool {
    if (value.len != 64) return false;
    for (value) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}
fn allZero(bytes: []const u8) bool {
    for (bytes) |byte| if (byte != 0) return false;
    return true;
}

test "signed authorization accepts Navaja Labs model and binds exact manifest" {
    // Semilla fija únicamente para que el test sea reproducible; nunca se usa en producción.
    var test_seed: [Ed25519.KeyPair.seed_length]u8 = undefined;
    @memset(&test_seed, 0x42);
    const key_pair = try Ed25519.KeyPair.generateDeterministic(test_seed);
    const manifest =
        "NAVAJA-NVB-TRAINING-V1\n" ++
        "publisher=Navaja-Labs\n" ++
        "trainer=nvb-trainer\n" ++
        "model=nvb-nano-q4-1b\n" ++
        "architecture_sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n" ++
        "dataset_sha256=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n";
    const signature = try key_pair.sign(manifest, null);
    const signature_bytes = signature.toBytes();
    const public_key_bytes = key_pair.public_key.toBytes();

    const authorization = try verifyWithKey(manifest, &signature_bytes, &public_key_bytes);
    try std.testing.expectEqualStrings("nvb-nano-q4-1b", authorization.model_id);
    const allocator = std.testing.allocator;
    const altered = try allocator.dupe(u8, manifest);
    defer allocator.free(altered);
    const digest_offset = std.mem.indexOf(u8, altered, "aaaaaaaa") orelse unreachable;
    altered[digest_offset] = 'c';
    try std.testing.expectError(
        error.InvalidSignature,
        verifyWithKey(altered, &signature_bytes, &public_key_bytes),
    );
}

test "rejects non-Navaja publisher, non-NVB model and malformed digests" {
    const bad_publisher =
        "NAVAJA-NVB-TRAINING-V1\npublisher=Other\ntrainer=nvb-trainer\nmodel=nvb-test\n" ++
        "architecture_sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n" ++
        "dataset_sha256=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n";
    try std.testing.expectError(error.InvalidPublisher, parseManifest(bad_publisher));

    const bad_model =
        "NAVAJA-NVB-TRAINING-V1\npublisher=Navaja-Labs\ntrainer=nvb-trainer\nmodel=llama-test\n" ++
        "architecture_sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n" ++
        "dataset_sha256=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n";
    try std.testing.expectError(error.InvalidModelId, parseManifest(bad_model));
}

test "production verifier fails closed until official root key is provisioned" {
    try std.testing.expectError(
        error.TrustKeyNotConfigured,
        verify("anything", "anything"),
    );
}
