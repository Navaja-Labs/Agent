# NVB Trainer — Arquitectura técnica

## Objetivo

Construir un motor propio de entrenamiento en Zig. El Trainer produce checkpoints nativos; NVB Runtime se encargará de la inferencia y GGUF será el formato de distribución posterior.

## Diseño por capas

```
CLI / configuración de experimento
              |
      Experiment Runner
              |
     Dataset local / batches
              |
       Modelo / parámetros
              |
      Operaciones tensoriales
              |
       Autodiff / gradientes
              |
        Optimizadores
              |
     Checkpoints / métricas
```

## Estado implementado

La base actual contiene un tensor f32 y una prueba de aprendizaje de regresión lineal. El primer entrenador calcula MSE, deriva directamente respecto a peso y sesgo, y actualiza ambos mediante SGD full-batch. Su dataset se suministra como memoria local; todavía no existe lector CSV ni pipeline de lenguaje.

## Política offline

- No declarar dependencias remotas innecesarias.
- Preferir la biblioteca estándar de Zig.
- Si una biblioteca externa se vuelve imprescindible, incluir una copia local y fijar su versión.
- No descargar paquetes, datasets, tokenizers ni pesos durante build o ejecución.
- Leer datasets y checkpoints desde almacenamiento local.
- Zig y cualquier herramienta necesaria deben instalarse o transferirse previamente al equipo sin conexión.

La disponibilidad de Internet nunca será requisito para las funciones principales. GitHub puede utilizarse desde una máquina conectada para distribuir versiones, pero el programa no dependerá de GitHub en tiempo de ejecución.

## Núcleo numérico

- Validar dimensiones y overflow antes de reservar memoria.
- Mantener propiedad y liberación de memoria explícitas.
- Propagar errores en lugar de producir resultados parciales.
- Probar operaciones con valores pequeños verificables.
- Añadir reverse-mode autodiff y comparar gradientes con diferencias finitas.

## Datos y reproducibilidad

Cada experimento registrará semilla, arquitectura, configuración, dataset y su procedencia, hiperparámetros, versión del Trainer, pasos y estado del optimizador. Reanudar deberá restaurar pesos, optimizador y RNG.

## Checkpoints y exportación

El checkpoint nativo es la fuente de verdad durante el entrenamiento. GGUF se genera después de fijar la arquitectura y validar el mapeo de tensores y metadatos.
