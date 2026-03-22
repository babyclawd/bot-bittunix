# 🚀 Propuesta de Mejora para el Bot de Trading Bitunix

Este documento detalla el funcionamiento actual del bot y las estrategias propuestas para maximizar el **PnL** (Profit and Loss) y el **WR** (Win Rate).

---

### Flujo de Ejecución

1. **Sincronización:** Descarga de velas (Klines) y cálculo de indicadores técnicos.
2. **Análisis:** La estrategia evalúa si se cumplen las condiciones de entrada.
3. **Validación:** Verifica balance, posición abierta actual y restricciones de calendario.
4. **Ejecución:** Envía orden de mercado y establece automáticamente **Take Profit (TP)** y **Stop Loss (SL)** basados en el ATR.

---

## 🚀 Estrategias para aumentar PnL y Win Rate

### 1. Optimización de Entradas (Win Rate)

* **Filtro Multi-Timeframe:** Confirmar señales de 5m con la tendencia de 1h. Si la de 1h es bajista, solo permitir señales de SELL en 5m.

### 2. Optimización de Salidas (PnL)

* **Trailing Stop Automático:** Una vez el trade esté en beneficio (ej. 1x ATR), mover el Stop Loss a precio de entrada (Break Even) y seguir el precio con un margen dinámico.
* **TP Escalonado:** Cerrar el 50% de la posición en TP1 y dejar correr el resto con un Trailing Stop para capturar movimientos grandes.

## 🛠️ Plan de Acción Recomendado

1. **Bug Fix:** Corregir el formato de los logs en `main_bot.py` para que el TP/SL no muestre `$0.00` cuando existen.
2. **Trailing Stop:** Implementar la lógica de actualización de órdenes en el exchange para asegurar ganancias.
3. **Backtesting:** Usar los datos históricos de Bitunix para validar si un filtro de tendencia de 1h realmente aumenta el Win Rate.
4. **Dashboard de Métricas:** Crear un sistema simple de registro en CSV para analizar qué días y horas son los más rentables.

---
*Documento generado para la optimización del Bot Bitunix V3.*
