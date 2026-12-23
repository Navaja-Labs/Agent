const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe = b.addExecutable(.{
        .name = "nvb-trainer",
        .root_module = exe_module,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    const run_step = b.step("run", "Run NVB Trainer offline");
    run_step.dependOn(&run_cmd.step);

    const test_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tests = b.addTest(.{
        .root_module = test_module,
    });
    const run_tests = b.addRunArtifact(tests);

    const security_module = b.createModule(.{
        .root_source_file = b.path("src/security/training_authorization.zig"),
        .target = target,
        .optimize = optimize,
    });
    const security_tests = b.addTest(.{ .root_module = security_module });
    const run_security_tests = b.addRunArtifact(security_tests);

    const test_step = b.step("test", "Run all NVB Trainer and security tests");
    test_step.dependOn(&run_tests.step);
    test_step.dependOn(&run_security_tests.step);
}
