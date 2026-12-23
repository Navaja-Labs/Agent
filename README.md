# NVB Trainer

**Navaja Labs — entrenamiento de modelos desde cero.**

NVB Trainer es el proyecto propio de Navaja Labs para diseñar, entrenar, evaluar y guardar modelos neuronales cuyos pesos comienzan desde una inicialización aleatoria. No descarga ni incorpora pesos de Qwen, Llama u otros modelos.

## Objetivo

Construir un motor de entrenamiento en Zig, incluyendo tensores, operaciones numéricas, diferenciación automática, optimizadores, datasets, tokenización, checkpoints y métricas.

## Estado actual

El primer núcleo tensorial f32 está implementado en `src/tensor.zig`. Incluye almacenamiento contiguo, validación de dimensiones, suma, multiplicación elemento a elemento, multiplicación matricial, reducción total y pruebas unitarias.

**Importante:** el código todavía no está verificado mediante compilación ni ejecución de pruebas. Autodiff y el entrenamiento real siguen pendientes. Consulta `TRAINER-ROADMAP.md` y `TRAINING-ARCHITECTURE.md`.

## Principios

1. Los pesos se inicializan desde cero.
2. No se presentan demos ni estructuras vacías como entrenamiento funcional.
3. Cada etapa debe incluir pruebas reproducibles.
4. Los checkpoints deben identificar arquitectura, configuración y estado del optimizador.
5. GGUF será un formato de exportación posterior, no el formato maestro de entrenamiento.

## Desarrollo

Requisito inicial: Zig 0.13.0.

```sh
zig build
zig build run
zig build test
```

La primera versión se orienta a Linux x86_64. El posible uso de la GPU de PS4 se investigará por separado y no se considera soportado hasta demostrarlo con una prueba real.
