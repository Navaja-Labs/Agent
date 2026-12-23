# NVB Trainer

**Navaja Labs — entrenamiento local de modelos propios desde cero.**

NVB Trainer es el sistema de entrenamiento de Navaja Labs. Su objetivo final es entrenar nuestros propios modelos de lenguaje desde inicialización aleatoria, sin importar pesos de Qwen, Llama u otros modelos.

## Estado actual

La primera base ejecutable incluye:

- Núcleo tensorial f32: almacenamiento contiguo, validación de dimensiones, suma, multiplicación elemento a elemento, reducción y multiplicación matricial.
- Primer bucle de entrenamiento real: regresión lineal, inicialización determinista desde una semilla, pérdida MSE, gradientes analíticos y SGD full-batch.
- Pruebas para operaciones tensoriales, validaciones y reducción de pérdida durante el aprendizaje.
- Demostración ejecutable con un conjunto sintético pequeño.

Esta regresión lineal es una prueba del pipeline de aprendizaje, **no es todavía un Transformer ni un modelo conversacional**.

## Compilar y ejecutar

Requisito: Zig 0.13.0 instalado localmente.

```sh
zig build
zig build run
zig build test
```

El proyecto no declara paquetes externos ni dependencias remotas. Con Zig instalado y el repositorio disponible localmente, estos comandos no necesitan Internet. La compilación no puede ejecutarse en este entorno de edición, por lo que la compatibilidad con Zig 0.13.0 todavía debe verificarse en una máquina que tenga ese compilador.

## Principios

1. Los modelos comienzan con pesos inicializados aleatoriamente.
2. No se presentan demostraciones pequeñas como modelos de lenguaje terminados.
3. Cada etapa debe incluir pruebas reproducibles.
4. Los datos se cargarán desde archivos locales; no se exigirá conexión a servicios externos.
5. Los checkpoints nativos serán la fuente de verdad durante el entrenamiento.
6. GGUF será un formato de exportación posterior para inferencia.

## Próximas etapas

Autodiff general, parámetros tensoriales, optimizadores, datasets locales por streaming, tokenizer propio, Transformer causal, checkpoints reanudables y exportación GGUF validada.
