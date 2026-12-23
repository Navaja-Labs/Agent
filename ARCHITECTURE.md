# NVB Nano Q4 1B — Arquitectura V1

**Estado:** arquitectura V1 definida como línea base del modelo. Los pesos no existen todavía; esta especificación no implica que el modelo esté entrenado.

## Identidad

- Nombre: NVB Nano Q4 1B.
- Identificador GGUF propio: `nvb_transformer`.
- Versión de arquitectura: `1`.
- Familia: Transformer decoder-only, causal y autoregresivo.
- Objetivo de parámetros: aproximadamente 1.03 mil millones.
- Cuantización de distribución prevista: Q4, aplicada después del entrenamiento.
- Implementación objetivo: runtime e inferencia propios en Zig, sin llama.cpp.

## Dimensiones congeladas para V1

| Parámetro | Valor |
|---|---:|
| Vocabulario | 32,000 tokens |
| Capas decoder | 19 |
| Dimensión oculta | 2,048 |
| Cabezas de consulta | 16 |
| Cabezas Key/Value | 16 |
| Dimensión por cabeza | 128 |
| Dimensión intermedia SwiGLU | 5,504 |
| Contexto máximo inicial | 2,048 tokens |
| RoPE theta | 10,000 |
| RMSNorm epsilon | 0.00001 |
| Embeddings | Compartidos (tied) |
| Bias en proyecciones | No |
| Atención | Multi-head causal |
| Normalización | Pre-norm RMSNorm |
| MLP | SwiGLU |

Los 16 KV heads hacen que V1 use atención multi-head estándar, no GQA. La configuración permite representar menos KV heads en pruebas y futuras variantes, pero no cambia la definición congelada de V1.

## Bloque decoder

Cada bloque aplica, en este orden:

1. RMSNorm al flujo residual.
2. Proyecciones lineales sin bias para Q, K y V.
3. RoPE sobre Q y K.
4. Atención causal escalada: cada posición solo puede atender a posiciones anteriores o a sí misma.
5. Proyección de salida sin bias y conexión residual.
6. RMSNorm.
7. MLP SwiGLU sin bias: proyección gate, proyección up, activación SiLU en gate, producto elemento a elemento y proyección down.
8. Segunda conexión residual.

Después de las 19 capas se aplica RMSNorm final y una proyección al vocabulario. La matriz de salida comparte pesos con la matriz de embeddings.

## Contabilidad de parámetros

Para V1 con embeddings compartidos:

- Embedding: 32,000 × 2,048 = 65,536,000.
- Atención por capa: Q + K + V + O = 16,777,216.
- SwiGLU por capa: gate + up + down = 33,816,576.
- Dos RMSNorm por capa: 4,096.
- Total por capa: 50,597,888.
- 19 capas: 961,359,872.
- RMSNorm final: 2,048.
- **Total: 1,026,897,920 parámetros.**

La cifra se calcula en `src/model/config.zig` con operaciones comprobadas contra overflow y pruebas automatizadas. Si los embeddings no se compartieran, se añadirían 65,536,000 parámetros.

## Contexto y memoria

El contexto inicial de 2,048 tokens es una decisión conservadora para V1. No se afirma que el modelo completo quepa en 1.25 GB de RAM. La memoria de ejecución también incluye escalas Q4, alineación, buffers temporales, KV cache, tokenizer y runtime. Se medirá por separado en el lector GGUF y en la inferencia real.

El tamaño Q4 exacto depende del tipo de bloque y metadatos GGUF que se elijan cuando existan los kernels de cuantización y dequantización. Q4 no reduce el número de parámetros.

## Implementación del runtime (etapas 1–5)

La rama incluye ahora una primera implementación en Zig de los componentes previos al entrenamiento:

1. **Tensor:** matrices FP32 row-major con multiplicación bloqueada, multiplicación por transpuesta, suma residual, RMSNorm, softmax, SiLU y RoPE en `src/runtime/tensor.zig`.
2. **Operaciones matriciales:** kernels CPU portables, sin BLAS ni dependencias externas. El tamaño de bloque se proporciona al runtime; SmartCache no controla físicamente las cachés.
3. **Tokenizer:** byte fallback UTF-8, IDs reservados BOS/EOS/UNK y aplicación de merges BPE ordenados en `src/model/tokenizer.zig`. La tabla BPE final de 32,000 tokens todavía debe suministrarse como recurso local; no se ha entrenado ni incluido un vocabulario final.
4. **Transformer:** forward pass causal con Q/K/V/O, atención causal, RoPE, RMSNorm pre-norm, SwiGLU, residuales y embeddings compartidos en `src/model/transformer.zig`.
5. **Inferencia:** generación autoregresiva greedy o por temperatura en `src/runtime/inference.zig`. Esta versión recalcula el contexto completo por token y todavía no tiene KV cache.

Los tests nuevos usan configuraciones diminutas sintéticas para comprobar las operaciones sin reservar los varios GiB que exigiría instanciar todos los pesos FP32 de NVB Nano 1B. La inicialización determinista de esos tests **no es entrenamiento ni produce pesos conversacionales**.

**Pendiente antes de una inferencia real con NVB Nano:** cargador de pesos autenticados y GGUF, tabla BPE local definitiva, KV cache y pruebas de rendimiento/memoria. La etapa 6 (entrenamiento del modelo desde cero) no forma parte de esta implementación.

## Compatibilidad GGUF

El runtime NVB será responsable de interpretar el identificador `nvb_transformer` y sus metadatos. No se debe etiquetar el modelo como arquitectura Llama ni reutilizar pesos de otros modelos. El exportador debe escribir las dimensiones, RoPE, RMSNorm, SwiGLU, contexto, tokenizer y tensores con nombres y formas acordados por el runtime NVB.

## Criterios para cerrar el paso 1

- [x] Arquitectura y dimensiones V1 documentadas.
- [x] Fórmula de parámetros documentada y cubierta por tests.
- [x] Validación de dimensiones de atención y RoPE.
- [ ] Compilar y ejecutar los tests con Zig 0.17.1.
- [ ] Confirmar el contrato exacto de metadatos y tensores junto con el diseño del lector GGUF.

El paso de arquitectura queda implementado en el repositorio, pero no se marcará como completamente validado hasta que los tests se ejecuten con la versión de Zig objetivo.

## Identidad lingüística

NVB Nano se desarrolla con el español como idioma nativo y principal, con identidad hondureña/catracha dentro del español latinoamericano.

- Priorizar corpus originales y legalmente utilizables en español latinoamericano, incluyendo fuentes hondureñas.
- Aprender el voseo y expresiones hondureñas en su contexto natural, sin abusar de modismos ni caricaturizar el habla.
- Mantener español claro y adaptable a usuarios de otros países latinoamericanos.
- El tokenizer BPE definitivo debe entrenarse sobre el corpus multirregional en español; el idioma y el acento no se resuelven únicamente con el tokenizer, sino también con los datos de preentrenamiento y ajuste conversacional.
- El inglés y otros idiomas serán capacidades secundarias, sin desplazar al español como lengua principal.
