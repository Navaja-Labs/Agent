const std = @import("std");
const trainer = @import("linear_trainer.zig");

pub fn main() !void {
    const stdout = std.io.getStdOut().writer();
    const samples = [_]trainer.Sample{
        .{ .input = -2, .target = -3 },
        .{ .input = -1, .target = -1 },
        .{ .input = 0, .target = 1 },
        .{ .input = 1, .target = 3 },
        .{ .input = 2, .target = 5 },
    };

    var model = trainer.LinearModel.init(2026);
    const report = try model.train(&samples, .{
        .epochs = 1200,
        .learning_rate = 0.05,
        .seed = 2026,
    });

    try stdout.print(
        "NVB Trainer — Navaja Labs\n" ++
            "Entrenamiento local de demostracion (regresion lineal)\n" ++
            "Epocas: {d}\nLoss inicial: {d:.8}\nLoss final: {d:.8}\n" ++
            "Parametros aprendidos: weight={d:.5}, bias={d:.5}\n" ++
            "Sin dependencias externas ni acceso a Internet.\n",
        .{
            report.epochs_completed,
            report.initial_loss,
            report.final_loss,
            model.weight,
            model.bias,
        },
    );
}

test {
    _ = @import("tensor.zig");
    _ = @import("linear_trainer.zig");
}
