# NVB Trainer

**Navaja Labs — entrenamiento de modelos desde cero.**

NVB Trainer será la herramienta propia de Navaja Labs para diseñar, entrenar,
evaluar y guardar modelos neuronales cuyos pesos comienzan desde una
inicialización aleatoria. No descarga ni incorpora pesos de Qwen, Llama u
otros modelos.

## Objetivo inicial

Construir un motor de entrenamiento en Zig, empezando por una base verificable:

- configuración explícita de experimentos;
- tensores y operaciones numéricas;
- diferenciación automática y cálculo de gradientes;
- optimizador y ciclo de entrenamiento;
- datasets y tokenización;
- checkpoints reanudables;
- métricas de pérdida y consumo de recursos.

## Estado

Esta rama acaba de inicializarse. El motor de entrenamiento todavía no está
implementado. Las etapas y los criterios de aceptación están en
[`TRAINER-ROADMAP.md`](TRAINER-ROADMAP.md) y el diseño técnico en
[`TRAINING-ARCHITECTURE.md`](TRAINING-ARCHITECTURE.md).

## Principios

1. Los pesos se inicializan desde cero.
2. No se presentan demos ni estructuras vacías como entrenamiento funcional.
3. Cada etapa debe incluir pruebas reproducibles.
4. Los checkpoints deben identificar arquitectura, configuración y estado
   del optimizador.
5. El entrenamiento y la inferencia son componentes distintos. El formato
   GGUF será un formato de exportación posterior, no el formato maestro de
   entrenamiento.

## Desarrollo

Requisito inicial: Zig 0.13.0.

```sh
zig build
zig build run
```

La primera versión se orienta a Linux x86_64. El posible uso de la GPU de PS4
se investigará por separado y no se considera soportado hasta demostrarlo
con una prueba real.
