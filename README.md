# NVB Trainer

**Navaja Labs — entrenamiento local de modelos propios desde cero.**

NVB Trainer es el sistema de entrenamiento de Navaja Labs. Su objetivo final es entrenar nuestros propios modelos de lenguaje desde inicialización aleatoria, sin importar pesos de Qwen, Llama u otros modelos.

## Seguridad de entrenamiento

El Trainer incluye un verificador Ed25519 para manifiestos de autorización NVB. La autorización liga el identificador del modelo, el hash de la arquitectura y el hash del dataset; los hashes locales se comprueban con SHA-256. La clave pública raíz debe estar fijada dentro del programa y será compartida con NVB Launcher. Como la clave oficial de Navaja Labs aún no se ha provisionado, el verificador falla cerrado con `TrustKeyNotConfigured`: no acepta firmas todavía. Consulta [TRAINING-AUTHORIZATION.md](TRAINING-AUTHORIZATION.md).

La demostración de regresión lineal no carga modelos ni datasets externos; no representa el pipeline real de entrenamiento de IA. El futuro pipeline Transformer deberá exigir esta autorización antes de entrenar o guardar checkpoints.

## Estado actual

La primera base ejecutable incluye:

- Núcleo tensorial f32: almacenamiento contiguo, validación de dimensiones, suma, multiplicación elemento a elemento, reducción y multiplicación matricial.
- Primer bucle de entrenamiento real: regresión lineal, inicialización determinista desde una semilla, pérdida MSE, gradientes analíticos y SGD full-batch.
- Pruebas para operaciones tensoriales, validaciones y reducción de pérdida durante el aprendizaje.
- Demostración ejecutable con un conjunto sintético pequeño.

Esta regresión lineal es una prueba del pipeline de aprendizaje, **no es todavía un Transformer ni un modelo conversacional**.

## Compilar y ejecutar

Requisito: Zig 0.17.1 instalado localmente (versión usada en la primera prueba local).

```sh
zig build
zig build run
zig build test
```

El proyecto no declara paquetes externos ni dependencias remotas. Con Zig instalado y el repositorio disponible localmente, estos comandos no necesitan Internet. La rama ya fue compilada y ejecutada localmente con Zig 0.17.1; las nuevas pruebas de autorización deben ejecutarse después de actualizar.

## Principios

1. Los modelos comienzan con pesos inicializados aleatoriamente.
2. No se presentan demostraciones pequeñas como modelos de lenguaje terminados.
3. Cada etapa debe incluir pruebas reproducibles.
4. Los datos se cargarán desde archivos locales; no se exigirá conexión a servicios externos.
5. Los checkpoints nativos serán la fuente de verdad durante el entrenamiento.
6. GGUF será un formato de exportación posterior para inferencia.

## Próximas etapas

Autodiff general, parámetros tensoriales, optimizadores, datasets locales por streaming, tokenizer propio, Transformer causal, checkpoints reanudables y exportación GGUF validada.

## Pipeline de datos — primera etapa

Se añadió `src/data/source_policy.zig`, una política local que valida aprobación manual, HTTPS, hosts permitidos, licencias y SHA-256 esperado. No descarga ni ejecuta contenido. El cliente HTTP seguro, la verificación incremental de archivos y el importador JSONL siguen pendientes; consulta [DATA-PIPELINE.md](DATA-PIPELINE.md) para el alcance exacto.
