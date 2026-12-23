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

## Componentes implementados

- **Tensor FP32:** matrices row-major, asignación controlada, multiplicación matricial bloqueada, multiplicación por transpuesta, suma residual, RMSNorm, softmax, SiLU y RoPE.
- **Tokenizer NVB V1:** fallback de bytes UTF-8 (IDs 0–255), BOS/EOS/UNK y aplicación de una tabla BPE ordenada. La tabla de merges debe ser suministrada localmente; todavía no hay un vocabulario BPE entrenado de 32,000 tokens.
- **Transformer:** forward pass decoder-only con Q/K/V/O, atención causal, RoPE, RMSNorm, SwiGLU, residuales y embeddings de entrada/salida compartidos.
- **Inferencia:** generación autoregresiva, greedy y muestreo por temperatura. Esta primera versión vuelve a calcular el contexto completo en cada token; todavía no implementa KV cache.
- **Optimizador de entrenamiento:** AdamW local en Zig, con momentos por parámetro, corrección de sesgo, weight decay desacoplado, clipping de norma global y validación de valores no finitos. Se prueba con tensores pequeños; el backward pass del Transformer y el bucle completo de entrenamiento todavía están pendientes.
- **SmartCache:** selección conservadora de tamaños de bloque; no reserva ni controla físicamente la caché de CPU.

## Estado real y límites

Los componentes se pueden probar con modelos pequeños sintéticos. La configuración NVB Nano 1B requiere varios GiB solo para pesos FP32 y **no se instancia automáticamente** al ejecutar la CLI. El repositorio todavía no contiene pesos entrenados ni un cargador de pesos GGUF, por lo que la CLI informa del estado pero no conversa todavía con NVB Nano 1B.

El entrenamiento desde inicialización aleatoria queda fuera de esta etapa. No se importarán pesos de Qwen, Llama ni otros modelos.

## Formato oficial

El formato de distribución es **GGUF**, con exactamente un modelo por archivo. No se desarrollará un contenedor propietario `.ia`. NVB Launcher verifica el manifiesto externo firmado y el SHA-256 antes de cargar el GGUF.

## Compilación y pruebas

Requiere Zig 0.17.1 en el entorno de desarrollo actual y no necesita dependencias remotas:

```sh
zig build
zig build test
zig build run
```

La compatibilidad Windows/Linux y el presupuesto de memoria se considerarán confirmados únicamente después de pruebas reales.

## Identidad lingüística

NVB Nano se desarrolla con el español como idioma nativo y principal, con identidad hondureña/catracha dentro del español latinoamericano.

- Priorizar corpus originales y legalmente utilizables en español latinoamericano, incluyendo fuentes hondureñas.
- Aprender el voseo y expresiones hondureñas en su contexto natural, sin abusar de modismos ni caricaturizar el habla.
- Mantener español claro y adaptable a usuarios de otros países latinoamericanos.
- El tokenizer BPE definitivo debe entrenarse sobre el corpus multirregional en español; el idioma y el acento no se resuelven únicamente con el tokenizer, sino también con los datos de preentrenamiento y ajuste conversacional.
- El inglés y otros idiomas serán capacidades secundarias, sin desplazar al español como lengua principal.

### Training status

The training objective currently provides stable softmax cross-entropy, gradients
for the tied output projection, and the corresponding gradient with respect to
the final hidden vector. A single output-head update can be applied with AdamW.
This is a tested training component, **not full Transformer backpropagation**:
gradients are not yet propagated through RMSNorm, RoPE, causal attention,
SwiGLU blocks, residual paths, or token embeddings. Full end-to-end training
must not be considered available until those backward paths and an integrated
sequence/batch trainer are implemented and tested.

### Backward-kernel progress

The training module now includes derivative kernels for RMSNorm (including
scale gradients), SwiGLU, residual additions, the inverse RoPE rotation,
embedding-gradient accumulation, and single-head causal scaled-dot-product
attention. The language-model objective also supports averaged mini-batches
for the tied output head and applies one AdamW update per batch.

**Scope limitation:** these kernels are not yet wired into a complete reverse
pass over `Model.forward`. The current attention backward kernel is single-head;
the production model uses grouped/multi-head attention. Q/K/V/O and SwiGLU
projection weight gradients, multi-layer activation storage/recomputation,
full GQA head mapping, final sequence loss integration, and checkpointed
end-to-end training remain unfinished. Do not use this branch to claim that
NVB Nano can currently train end-to-end.


### Training memory planning

`src/training/memory_plan.zig` estimates the FP32 memory needed for model
weights, full gradients, both AdamW moment arrays, and a conservative
per-layer activation/backward workspace. It performs arithmetic only and
allocates no model buffers. The estimator is included in `zig build test`.

An 8 GiB zram device is compressed swap, not 8 GiB of additional physical RAM:
using it for multi-gigabyte tensor working sets can become extremely slow and
can still end in OOM. For the 1,026,897,920-parameter FP32 model, weights alone
are over 4 GiB; gradients plus AdamW moments add another 12+ GiB before
activations. Full FP32 training therefore must not be launched blindly on the
current laptop. Use tiny configs for correctness tests until mixed precision,
optimizer/gradient sharding or offload, activation checkpointing, and a
budget-enforced training runner exist.
