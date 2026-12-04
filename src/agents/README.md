# Agents Module

## Overview

This module contains the intelligent agents that power the forecasting system.

## Components

### 1. `orchestrator.py` - OrchestratorAgent

The **master coordinator** of the ensemble system.

**Key Methods:**
- `process_query(user_query, df)`: Main entry point
  - Parses natural language queries
  - Coordinates LSTM and LLM experts
  - Synthesizes final report
  
**Workflow:**
```
User Query → Parse → LSTM Forecast → LLM Analysis → Synthesize → Final Report
```

### 2. `inventory_agent.py` - InventoryAgent

The **LLM expert** for qualitative analysis.

**Key Methods:**
- `analyze_and_forecast(product_id, store_id, historical_data, forecast_periods, lstm_forecast)`: 
  - Analyzes historical patterns
  - Incorporates LSTM predictions
  - Generates detailed analysis in Spanish
  
**Features:**
- Optimized prompts for forecasting
- Confidence scoring
- Risk assessment
- Actionable recommendations

## Usage Example

```python
from agents.orchestrator import OrchestratorAgent

# Initialize
orchestrator = OrchestratorAgent(model_name="qwen2.5:7b")

# Process query
result = orchestrator.process_query(
    "Forecast sales for product P0001 for 30 days",
    df  # Your DataFrame
)

# Access results
print(result['final_report'])
print(result['lstm_forecast'])
print(result['llm_analysis'])
```

## Architecture

The agents work in concert:

1. **Orchestrator** receives the query
2. **Orchestrator** invokes **LSTM Engine** for quantitative forecast
3. **Orchestrator** invokes **InventoryAgent** (LLM Expert) for qualitative analysis
4. **Orchestrator** synthesizes both into a unified report

This ensemble approach combines the best of both worlds:
- **LSTM**: Precise numerical predictions
- **LLM**: Contextual understanding and reasoning
