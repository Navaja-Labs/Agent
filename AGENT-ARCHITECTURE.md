# Arquitectura de agente local NVB

## Objetivo

NVB Nano debe poder funcionar como agente local y usar herramientas de la PC, además de conversar. El acceso a herramientas no se concede directamente al modelo: un controlador confiable independiente impone permisos y consentimiento.

## Bucle de agente

1. Recibir solicitud y contexto permitido.
2. El modelo responde con texto o una llamada estructurada a herramienta.
3. Validar nombre de herramienta, esquema, tipos, límites y argumentos.
4. Clasificar la operación mediante el motor de políticas externo.
5. Para cualquier modificación, mostrar una vista previa comprensible con objetivo, rutas/ajustes afectados y consecuencias.
6. Esperar aprobación explícita para esa operación concreta; permitir cancelar.
7. Un broker de privilegios mínimos ejecuta únicamente la acción aprobada.
8. Registrar solicitud, decisión, alcance, resultado y errores.
9. Devolver el resultado al modelo para que explique lo ocurrido.

## Niveles de operación

- **Lectura limitada:** solo datos que el usuario haya autorizado y que sean necesarios para la tarea.
- **Preparación:** redactar cambios, generar archivos temporales o proponer comandos sin aplicarlos.
- **Modificación:** requiere aprobación explícita por operación, después de mostrar exactamente qué cambiará.
- **Operación privilegiada:** denegada por defecto; nunca elevar privilegios automáticamente.

## Reglas obligatorias

- No ofrecer al modelo shell irrestricto ni acceso directo al filesystem.
- No ejecutar instrucciones arbitrarias generadas por el modelo.
- Validar rutas, impedir traversal y limitar el acceso a directorios autorizados.
- No permitir que el modelo cambie, desactive o sustituya el motor de políticas, el broker, los permisos o los registros.
- Las aprobaciones son específicas; una aprobación anterior no autoriza acciones futuras diferentes.
- Ante ambigüedad, error o resultado inesperado, detenerse y pedir instrucciones.
- El registro debe ser legible y no almacenar secretos innecesarios.

## Componentes Zig previstos

- `agent/protocol.zig`: tipos de mensajes y llamadas a herramientas.
- `agent/tool_registry.zig`: herramientas permitidas y sus esquemas.
- `agent/policy.zig`: decisión externa al modelo.
- `agent/approval.zig`: consentimiento explícito y cancelación.
- `agent/broker.zig`: ejecución limitada y validada.
- `agent/audit.zig`: registro de operaciones.

Estos módulos deben probarse con herramientas simuladas antes de habilitar acciones reales. El modelo nunca decide por sí solo que una acción está autorizada.
