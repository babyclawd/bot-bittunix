# 🚀 Propuesta de Mejora para el Bot de Trading Bitunix

Este documento detalla el funcionamiento actual del bot y las estrategias propuestas para maximizar el **PnL** (Profit and Loss) y el **WR** (Win Rate).

---

## 📋 Cómo funciona el bot actualmente

| Componente | Función Principal | Detalle de Implementación |
|------------|-------------------|---------------------------|
| **`bot/config.py`** | Configuración Estática | Define el par (`ETHUSDT`), el margen (`USDT`), el apalancamiento (3x) y los días de inactividad (Lunes). |
| **`bot/bitunix_client.py`** | Conexión con Exchange | Maneja la autenticación y las peticiones a la API de Bitunix. Se ha configurado por defecto para usar la wallet de **USDT**. |
| **`bot/main_bot.py`** | Orquestador | Gestiona el bucle principal: descarga de precios, cálculo de indicadores, validación de señales y ejecución de órdenes. |
| **`bot/risk_manager.py`** | Gestión de Riesgo | Calcula el tamaño de la posición basándose en el balance disponible y la precisión decimal (`QTY_DECIMALS=3`). |
| **`bot/strategy.py`** | Generación de Señales | Decide cuándo entrar (BUY/SELL) basándose en una combinación de medias móviles (EMA) y volatilidad (ATR). |
| **`bot/telegram_notifier.py`** | Notificaciones y Control | Envía estados a Telegram y permite comandos remotos para detener o consultar el bot. |

### Flujo de Ejecución

1. **Sincronización:** Descarga de velas (Klines) y cálculo de indicadores técnicos.
2. **Análisis:** La estrategia evalúa si se cumplen las condiciones de entrada.
3. **Validación:** Verifica balance, posición abierta actual y restricciones de calendario.
4. **Ejecución:** Envía orden de mercado y establece automáticamente **Take Profit (TP)** y **Stop Loss (SL)** basados en el ATR.

---

## 🚀 Estrategias para aumentar PnL y Win Rate

### 1. Optimización de Entradas (Win Rate)

* **Filtro Multi-Timeframe:** Confirmar señales de 5m con la tendencia de 1h. Si la de 1h es bajista, solo permitir señales de SELL en 5m.
* **Filtro de Volatilidad (ATR):** Evitar operar cuando el mercado está "muerto" (rango estrecho). Solo entrar si el ATR actual es mayor a su media de 20 periodos.
* **Frecuencia de Sesión:** Limitar la operativa a las horas de mayor volumen (Sesión de NY o Londres) para evitar señales falsas en horario de baja liquidez.

### 2. Optimización de Salidas (PnL)

* **Trailing Stop Automático:** Una vez el trade esté en beneficio (ej. 1x ATR), mover el Stop Loss a precio de entrada (Break Even) y seguir el precio con un margen dinámico.
* **TP Escalonado:** Cerrar el 50% de la posición en TP1 y dejar correr el resto con un Trailing Stop para capturar movimientos grandes.
* **Cierre por Tiempo:** Si un trade no llega a TP ni a SL en X velas, cerrarlo manualmente para liberar capital de una operación estancada.

### 3. Gestión de Riesgo Dinámica

* **Riesgo por Volatilidad:** Reducir el tamaño de la posición si el ATR es muy alto (mercado muy agresivo) y aumentarlo si es bajo.
* **Circuit Breaker Diario:** Si el bot alcanza una pérdida máxima diaria (ej. -3%), dejar de operar hasta el día siguiente.

---

## 🛠️ Plan de Acción Recomendado

1. **Bug Fix:** Corregir el formato de los logs en `main_bot.py` para que el TP/SL no muestre `$0.00` cuando existen.
2. **Trailing Stop:** Implementar la lógica de actualización de órdenes en el exchange para asegurar ganancias.
3. **Backtesting:** Usar los datos históricos de Bitunix para validar si un filtro de tendencia de 1h realmente aumenta el Win Rate.
4. **Dashboard de Métricas:** Crear un sistema simple de registro en CSV para analizar qué días y horas son los más rentables.

---
*Documento generado para la optimización del Bot Bitunix V3.*
