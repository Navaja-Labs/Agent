# NVB Nano Q4 1B

Primer modelo de lenguaje generalista de Navaja Labs. El proyecto está escrito en Zig y se desarrolla con un enfoque offline-first.

## Arquitectura

La arquitectura V1 está definida en [ARCHITECTURE.md](ARCHITECTURE.md) y en `src/model/config.zig`:
- Decoder-only Transformer causal.
- 19 capas, dimensión oculta 2048.
- 16 cabezas Q y 16 cabezas KV; dimensión por cabeza 128.
- MLP SwiGLU de dimensión intermedia 5504.
- RMSNorm pre-norm, RoPE y embeddings compartidos.
- Vocabulario objetivo de 32,000 y contexto inicial de 2,048.
- Conteo calculado: **1,026,897,920 parámetros**.

La arquitectura está especificada, pero todavía debe validarse ejecutando las pruebas con Zig 0.17.1. No existen pesos entrenados.

## Formato oficial

El formato de distribución es **GGUF**, con exactamente un modelo por archivo. No se desarrollará un contenedor propietario `.ia`. NVB Launcher verifica el manifiesto externo firmado y el SHA-256 antes de cargar el GGUF.

## Estado real

- Arquitectura V1: especificada; tests escritos, ejecución pendiente.
- Tokenizer propio: pendiente.
- Motor Transformer e inferencia Zig: pendiente.
- Lector GGUF y cuantización Q4: pendiente.
- Corpus y entrenamiento desde inicialización aleatoria: pendiente.
- Pesos NVB Nano: todavía no existen.

El objetivo es entrenar pesos originales de Navaja Labs. No se importarán pesos de Qwen, Llama ni otros modelos.

## Compilación y pruebas

Requiere Zig 0.17.1 en el entorno de desarrollo actual:

```sh
zig build
zig build test
```

La compatibilidad Windows/Linux y el presupuesto de memoria se considerarán confirmados únicamente después de pruebas reales.
