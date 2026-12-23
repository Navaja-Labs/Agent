const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe = b.addExecutable(.{
        .name = "nvb-nano",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(exe);

    const run_exe = b.addRunArtifact(exe);
    const run_step = b.step("run", "Run NVB Nano Q4 1B");
    run_step.dependOn(&run_exe.step);

    const security_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/security/ed25519.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const manifest_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/security/manifest.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const smart_cache_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/runtime/smart_cache.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const detection_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/runtime/cache_detect.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const model_config_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/model/config.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const tensor_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/runtime/tensor.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const tokenizer_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/model/tokenizer.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const tensor_module = b.createModule(.{
        .root_source_file = b.path("src/runtime/tensor.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tokenizer_module = b.createModule(.{
        .root_source_file = b.path("src/model/tokenizer.zig"),
        .target = target,
        .optimize = optimize,
    });
    const transformer_module = b.createModule(.{
        .root_source_file = b.path("src/model/transformer.zig"),
        .target = target,
        .optimize = optimize,
    });
    transformer_module.addImport("tensor", tensor_module);

    const inference_module = b.createModule(.{
        .root_source_file = b.path("src/runtime/inference.zig"),
        .target = target,
        .optimize = optimize,
    });
    inference_module.addImport("transformer", transformer_module);
    inference_module.addImport("tokenizer", tokenizer_module);

    const transformer_tests = b.addTest(.{ .root_module = transformer_module });
    const inference_tests = b.addTest(.{ .root_module = inference_module });

    const memory_plan_module = b.createModule(.{
        .root_source_file = b.path("src/training/memory_plan.zig"),
        .target = target,
        .optimize = optimize,
    });
    const memory_config_module = b.createModule(.{
        .root_source_file = b.path("src/model/config.zig"),
        .target = target,
        .optimize = optimize,
    });
    memory_plan_module.addImport("config", memory_config_module);
    const memory_plan_tests = b.addTest(.{ .root_module = memory_plan_module });

    const backward_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/training/backward.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });

    const adamw_module = b.createModule(.{
        .root_source_file = b.path("src/training/adamw.zig"),
        .target = target,
        .optimize = optimize,
    });
    const optimizer_tests = b.addTest(.{ .root_module = adamw_module });

    const objective_module = b.createModule(.{
        .root_source_file = b.path("src/training/objective.zig"),
        .target = target,
        .optimize = optimize,
    });
    objective_module.addImport("adamw", adamw_module);
    const objective_tests = b.addTest(.{ .root_module = objective_module });

    const causal_lm_module = b.createModule(.{
        .root_source_file = b.path("src/training/causal_lm.zig"),
        .target = target,
        .optimize = optimize,
    });
    causal_lm_module.addImport("transformer", transformer_module);
    causal_lm_module.addImport("objective", objective_module);
    causal_lm_module.addImport("adamw", adamw_module);
    const backward_module = b.createModule(.{
        .root_source_file = b.path("src/training/backward.zig"),
        .target = target,
        .optimize = optimize,
    });
    causal_lm_module.addImport("backward", backward_module);
    causal_lm_module.addImport("tensor", tensor_module);
    const causal_lm_tests = b.addTest(.{ .root_module = causal_lm_module });

    const run_security = b.addRunArtifact(security_tests);
    const run_manifest = b.addRunArtifact(manifest_tests);
    const run_smart_cache = b.addRunArtifact(smart_cache_tests);
    const run_detection = b.addRunArtifact(detection_tests);
    const run_model_config = b.addRunArtifact(model_config_tests);
    const run_tensor = b.addRunArtifact(tensor_tests);
    const run_tokenizer = b.addRunArtifact(tokenizer_tests);
    const run_transformer = b.addRunArtifact(transformer_tests);
    const run_inference = b.addRunArtifact(inference_tests);
    const run_optimizer = b.addRunArtifact(optimizer_tests);
    const run_objective = b.addRunArtifact(objective_tests);
    const run_causal_lm = b.addRunArtifact(causal_lm_tests);
    const run_memory_plan = b.addRunArtifact(memory_plan_tests);
    const run_backward = b.addRunArtifact(backward_tests);

    const test_step = b.step("test", "Run NVB security, manifest, and runtime tests");
    test_step.dependOn(&run_security.step);
    test_step.dependOn(&run_manifest.step);
    test_step.dependOn(&run_smart_cache.step);
    test_step.dependOn(&run_detection.step);
    test_step.dependOn(&run_model_config.step);
    test_step.dependOn(&run_tensor.step);
    test_step.dependOn(&run_tokenizer.step);
    test_step.dependOn(&run_transformer.step);
    test_step.dependOn(&run_inference.step);
    test_step.dependOn(&run_optimizer.step);
    test_step.dependOn(&run_objective.step);
    test_step.dependOn(&run_causal_lm.step);
    test_step.dependOn(&run_backward.step);
    test_step.dependOn(&run_memory_plan.step);
}
