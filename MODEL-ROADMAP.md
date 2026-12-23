# NVB Nano Q4 1B — producto y hoja de ruta

## Objetivo del producto

NVB Nano Q4 1B debe ser un modelo de lenguaje real, generalista y utilizable como asistente conversacional y como agente local. No es solamente un lector GGUF, un launcher ni una demostración. El modelo entrenado es el producto principal; el Launcher y el runtime son la infraestructura para distribuirlo y ejecutarlo.

La referencia de producto es la categoría de modelos generalistas utilizables como Qwen: conversación, seguimiento de instrucciones, conocimientos, razonamiento, programación y uso de herramientas. Esto expresa el objetivo, no una afirmación de que un modelo de 1B parámetros igualará las capacidades de modelos mayores.

## Identidad de distribución

- Nombre del modelo: NVB Nano Q4 1B.
- Archivo final: `NVB-Nano-Q4-1B.gguf`.
- Formato oficial: GGUF.
- Cuantización objetivo: 4 bits, eligiendo un tipo GGUF concreto después de definir arquitectura y kernels.
- Runtime: propio, escrito en Zig; llama.cpp no será dependencia de inferencia.
- Sistemas objetivo: Linux y Windows 10 x86_64, sujeto a pruebas reales.
- Memoria: 1.25 GB es un presupuesto experimental, no una promesa. Se medirán pesos, buffers, KV cache y memoria del proceso por separado.

## Principio de desarrollo

No declarar terminado un componente solo porque exista su archivo o interfaz. Cada fase debe tener pruebas, fixtures y un criterio de aceptación. El proyecto debe avanzar hacia un modelo entrenado que genere texto útil, no quedarse en infraestructura.

## Fases

### A. Definición del modelo
- Elegir una arquitectura Transformer causal pequeña y documentar cada dimensión.
- Fijar tokenizer, vocabulario, IDs especiales y plantilla de conversación.
- Definir configuración reproducible: capas, dimensiones, cabezas, contexto y RoPE u otra codificación posicional.
- Verificar que la arquitectura elegida pueda representarse en GGUF y que el runtime soporte exactamente sus metadatos y tensores.

### B. Runtime Zig
- Lector GGUF con límites, validación de versiones, tipos y alineación.
- Mapeo/lectura de tensores sin cargar copias innecesarias.
- Operaciones numéricas probadas: dot product, RMSNorm/LayerNorm según arquitectura, RoPE, softmax estable, atención causal, MLP y embeddings.
- Decodificador del tipo Q4 elegido.
- Ejecutor Transformer con pruebas de referencia y tolerancias numéricas.
- KV cache, muestreo, parada, streaming y gestión de contexto.
- SmartCache se conecta a kernels medidos; la detección L1/L2/L3 por sí sola no acelera inferencia.

### C. Datos y entrenamiento
- Crear y documentar un corpus legal, con procedencia, licencias y filtros.
- Entrenar tokenizer y modelo base desde pesos inicializados; no inventar que el modelo ya sabe cosas.
- Registrar configuración, semillas, checkpoints, métricas y evaluación.
- Hacer entrenamiento por etapas: preentrenamiento, ajuste de instrucciones y evaluación de seguridad/calidad.
- Si el presupuesto de hardware no permite entrenar 1B desde cero, detenerse y evaluar opciones legítimas de datos, cómputo o colaboración; no presentar un modelo aleatorio como IA entrenada.

### D. Capacidades de agente
- Salida estructurada de llamadas a herramientas.
- Catálogo explícito de herramientas con esquemas y permisos.
- Bucle agente: interpretar solicitud → proponer herramienta → validar argumentos → política externa → aprobación del usuario → broker → resultado → respuesta.
- Ningún comando de sistema, escritura, instalación o cambio de configuración se ejecuta sin aprobación explícita.
- El modelo nunca controla ni modifica el policy engine.

### E. Empaquetado y lanzamiento
- Exportar y cuantizar pesos entrenados a GGUF.
- Verificar arquitectura, tokenizer, dimensiones, tensores y checksum.
- Crear paquete con un único archivo llamado `NVB-Nano-Q4-1B.gguf`, manifiesto canónico y firma Ed25519 externa.
- Publicar en GitHub Releases solo después de pasar pruebas de carga, generación, calidad y seguridad.

## Criterios de lanzamiento

No publicar como versión funcional hasta que:
1. El modelo tenga pesos entrenados y documentados.
2. El runtime Zig cargue el GGUF sin depender de llama.cpp.
3. Un conjunto de pruebas demuestre generación coherente y tokenizer correcto.
4. Se mida memoria y rendimiento en Linux y Windows 10.
5. El modo agente respete el consentimiento y el registro de acciones.
6. La firma y SHA-256 se verifiquen desde el flujo real de carga.
