# Plan de entrenamiento — NVB Nano Q4 1B

## Resultado esperado

Producir los pesos originales de un modelo causal generalista de aproximadamente 1B parámetros, ajustarlos para seguir instrucciones y exportar una cuantización Q4 a `NVB-Nano-Q4-1B.gguf`.

El entrenamiento y la cuantización son etapas diferentes: Q4 reduce la precisión/almacenamiento de los pesos después de entrenar; no crea conocimiento ni sustituye el entrenamiento.

## Decisiones que deben cerrarse antes de entrenar

- Arquitectura exacta y configuración de dimensiones.
- Tokenizer y vocabulario compatibles con el runtime.
- Longitud de contexto inicial.
- Fuentes de datos, licencias y política de privacidad.
- Hardware, memoria disponible, almacenamiento y tiempo de cómputo.
- Framework temporal de entrenamiento/exportación y formato de checkpoint.
- Métricas y conjuntos de evaluación independientes.

No fijar hiperparámetros o afirmar que 1B cabe en 1.25 GB sin medir. El entrenamiento de un modelo de 1B desde cero requiere recursos sustancialmente mayores que ejecutar una versión cuantizada.

## Etapas

1. **Preparación de corpus:** deduplicación, normalización, detección de idioma, filtrado de datos personales y material no autorizado; registrar procedencia y licencias.
2. **Tokenizer:** entrenar o seleccionar un tokenizer compatible, congelar vocabulario e IDs especiales y crear pruebas de ida y vuelta.
3. **Preentrenamiento:** inicialización reproducible, entrenamiento causal por lotes, checkpoints y seguimiento de pérdida.
4. **Ajuste de instrucciones:** ejemplos propios y licenciados de conversación, explicación, programación, matemáticas y uso de herramientas.
5. **Evaluación:** pérdida en datos retenidos, comprensión, seguimiento de instrucciones, matemáticas, código, traducción, factualidad y robustez.
6. **Seguridad:** evaluar rechazos apropiados, prompt injection, abuso de herramientas y cumplimiento de consentimiento.
7. **Exportación:** convertir pesos y tokenizer a GGUF con metadatos exactos de la arquitectura.
8. **Cuantización Q4:** comparar calidad y memoria antes/después; elegir un tipo Q4 que el runtime haya implementado y probado.
9. **Validación final:** comparar logits/generación entre referencia de entrenamiento y runtime Zig con tolerancias definidas.

## Reproducibilidad

Cada corrida debe registrar:
- versión del código y configuración;
- versión/hash del tokenizer;
- fuentes y versiones del corpus;
- semilla;
- hardware y precisión numérica;
- pasos, tokens procesados y métricas;
- hash de checkpoints y artefactos exportados.

No incluir claves privadas, datos personales ni datasets con licencias incompatibles en el repositorio.

## Restricción de honestidad

Un archivo GGUF válido no demuestra que el modelo esté entrenado ni que sea útil. Solo se considera modelo funcional cuando pasa evaluaciones publicadas y genera respuestas coherentes en el runtime propio.
