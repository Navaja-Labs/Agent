# NVB Trainer — Roadmap

## Misión

Entrenar modelos originales de Navaja Labs desde inicialización aleatoria. El entrenador no es un wrapper de frameworks externos ni descargará pesos de terceros.

## Fase 0 — Base, seguridad y operación offline

- [x] Crear estructura del proyecto y documentación.
- [x] Evitar dependencias externas declaradas.\n- [x] Añadir verificación Ed25519 de autorizaciones de entrenamiento NVB.\n- [x] Vincular manifiestos firmados a hashes SHA-256 de arquitectura y dataset.\n- [ ] Provisionar la clave pública raíz oficial compartida con Launcher/runtime.\n- [ ] Añadir verificación SHA-256 incremental para datasets grandes.
- [ ] Verificar compilación reproducible con Zig 0.17.1.
- [ ] Añadir CI reproducible cuando exista un entorno adecuado.

## Fase 1 — Núcleo numérico

- [x] Tensor f32 con forma, almacenamiento contiguo y validación de tamaños.
- [x] Suma, multiplicación elemento a elemento, multiplicación matricial y reducción.
- [x] Gestión explícita de memoria en el núcleo tensorial.
- [x] Pruebas unitarias escritas para operaciones y errores.
- [ ] Strides y vistas sin copia.
- [ ] Ejecutar y verificar todas las pruebas en Zig 0.13.0.
- [ ] Reverse-mode autodiff y acumulación de gradientes.
- [ ] Gradient checking mediante diferencias finitas.

## Fase 2 — Pipeline de aprendizaje comprobable

- [x] Inicialización determinista desde semilla para el primer modelo de prueba.
- [x] Pérdida MSE y gradientes analíticos para regresión lineal.
- [x] SGD full-batch.
- [x] Prueba sintética que exige reducción significativa de la pérdida.
- [ ] Parámetros entrenables tensoriales.
- [ ] SGD general y Adam.
- [ ] Minibatches, métricas y registro de experimentos.
- [ ] Entrenamiento desde archivos de dataset locales.

**Criterio de salida:** pesos inicializados aleatoriamente cambian mediante gradientes y reducen la pérdida en un problema reproducible.

## Fase 3 — Datos y tokenizer

- [ ] Formato de dataset local documentado y validado.
- [ ] Lectura incremental/streaming.
- [ ] Tokenizer propio y vocabulario versionado.
- [ ] División reproducible de entrenamiento y validación.
- [ ] Registro de procedencia, licencias y transformaciones de datos.

## Fase 4 — Modelo de lenguaje

- [ ] Embeddings y capas lineales.
- [ ] Normalización.
- [ ] Atención causal y máscara.
- [ ] Bloques Transformer.
- [ ] Entrenamiento de un modelo de lenguaje diminuto desde cero.
- [ ] Evaluación de predicción del siguiente token.

## Fase 5 — Checkpoints y operación

- [ ] Guardar y reanudar pesos, optimizador, paso y RNG.
- [ ] Escrituras seguras y validación de integridad.
- [ ] Límites configurables de memoria y batch.
- [ ] Métricas de CPU, RAM y rendimiento.

## Fase 6 — Exportación

- [ ] Formato maestro de checkpoint documentado.
- [ ] Conversor GGUF para una arquitectura NVB ya validada.
- [ ] Verificación de tensores y metadatos exportados.
- [ ] Prueba de equivalencia numérica entre checkpoint y GGUF.

## Investigación separada — PlayStation 4

No se anunciará soporte de GPU para PS4 hasta demostrar una operación de cómputo real con herramientas y drivers compatibles.

## Fuera del alcance inicial

- Afirmar que la regresión lineal de demostración es un LLM.
- Prometer entrenar NVB Nano 1B en una laptop o PS4.
- Importar pesos de terceros y presentarlos como entrenamiento desde cero.
- Requerir Internet para compilar o ejecutar las funciones principales.
