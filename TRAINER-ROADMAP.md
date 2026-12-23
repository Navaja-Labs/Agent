# NVB Trainer — Roadmap

## Misión

Crear una herramienta de Navaja Labs que entrene redes neuronales desde
inicialización aleatoria. Esta herramienta no será un simple lanzador de
frameworks externos.

## Fase 0 — Base del proyecto

- [x] Crear la rama NVB-Trainer.
- [x] Definir alcance y principios.
- [ ] Establecer compilación reproducible en Zig.
- [ ] Añadir pruebas automatizadas en CI.

## Fase 1 — Núcleo numérico

- [x] Tensor f32 con forma, almacenamiento contiguo y validación de tamaños.
- [x] Suma, multiplicación elemento a elemento, multiplicación matricial
      y reducción total.
- [x] Gestión explícita de memoria y errores en el núcleo tensorial.
- [x] Pruebas unitarias escritas para operaciones y errores.
- [ ] Añadir strides y vistas sin copia.
- [ ] Ejecutar y verificar las pruebas en Zig 0.13.0.
- [ ] Diferenciación automática: grafo de operaciones y backward pass.
- [ ] Comprobación de gradientes mediante diferencias finitas.

**Criterio de salida:** una función matemática pequeña puede ejecutarse,
calcular gradientes y superar pruebas numéricas reproducibles.

## Fase 2 — Entrenamiento mínimo real

- [ ] Parámetros entrenables e inicialización aleatoria reproducible.
- [ ] Función de pérdida y gradientes.
- [ ] SGD y Adam.
- [ ] Bucle de entrenamiento con batches.
- [ ] Registro de loss, learning rate, pasos y tiempo.
- [ ] Prueba de sobreajuste de un dataset sintético pequeño.

**Criterio de salida:** el programa modifica pesos desde valores iniciales
aleatorios y reduce la pérdida de un problema sintético conocido.

## Fase 3 — Datos y tokenizer

- [ ] Formato de dataset documentado y validado.
- [ ] Carga por streaming para no exigir que todo el corpus quepa en RAM.
- [ ] Tokenizer propio y vocabulario versionado.
- [ ] División reproducible de entrenamiento y validación.
- [ ] Registro de procedencia y licencias de los datos.

## Fase 4 — Modelos secuenciales

- [ ] Embeddings.
- [ ] Capas lineales y normalización.
- [ ] Atención causal.
- [ ] Bloques Transformer.
- [ ] Máscara causal y pruebas de formas.
- [ ] Entrenamiento de un modelo de lenguaje diminuto desde cero.

## Fase 5 — Checkpoints y operación

- [ ] Guardar y reanudar pesos, optimizador, paso y RNG.
- [ ] Escrituras seguras mediante archivo temporal y reemplazo.
- [ ] Validación de versión, dimensiones y checksum.
- [ ] Límites configurables de RAM y tamaño de batch.
- [ ] Métricas de CPU, RAM y rendimiento.

## Fase 6 — Exportación

- [ ] Formato maestro de checkpoint documentado.
- [ ] Conversor a GGUF después de fijar una arquitectura compatible.
- [ ] Verificación de tensores y metadatos exportados.
- [ ] Prueba de equivalencia numérica entre checkpoint y exportación.

## Investigación separada — PlayStation 4

La PS4 Slim dispone de una GPU AMD basada en GCN, pero eso no implica que
pueda usarse directamente desde el entorno disponible para entrenamiento
general. Primero se estudiarán el acceso permitido al hardware, los drivers,
las herramientas compatibles y la memoria disponible.

No se anunciará soporte de GPU para PS4 hasta completar una prueba que ejecute
una operación de cómputo verificable y mida su resultado.

## Fuera del alcance inicial

- Entrenar NVB Nano 1B completo en una laptop o PS4.
- Prometer una calidad comparable a modelos comerciales.
- Importar pesos de terceros y presentarlos como entrenamiento desde cero.
- Exportar GGUF antes de definir y validar la arquitectura.
