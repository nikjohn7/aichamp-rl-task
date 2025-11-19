"""
Task Definition: Distributed System Log Reassembly

This file contains:
- PROMPT: The challenge prompt given to the agent
- TOOLS: The tool definitions available to the agent
- TOOL_HANDLERS: The tool handler functions
- grading_func: Function that validates the agent's answer
"""

import random
import io
import re
import math
import datetime
from contextlib import redirect_stdout
from typing import Any, TypedDict
from collections.abc import Callable
from anthropic.types import ToolUnionParam

# --- DATA GENERATION CONFIGURATION ---
RANDOM_SEED = 777
NUM_ENTRIES = 20
FILENAME = "distributed_trace.log"

random.seed(RANDOM_SEED)

def generate_dataset():
    """
    Generates a log file representing a distributed system trace.
    
    Complexity Factors:
    1. **Shuffled Order:** Logs are NOT chronological.
    2. **Duplication:** IDs appear multiple times (updates). Only the LATEST timestamp counts.
    3. **Date Sorting Trap:** Format is DD/MM/YYYY (String sort fails).
    4. **Parsing Trap:** Delimiter `|` appears in messages.
    5. **Data Noise:** Status codes have suffixes, Latency has mixed units.
    """
    
    ids = [f"REQ-{1000+i}" for i in range(10)] # 10 unique IDs
    
    statuses = ["200", "500", "404"]
    status_suffixes = ["", "-OK", "_ERR", " (Cached)"]
    
    messages = [
        "Payload delivered",
        "Error: connection dropped | retrying", # TRAP: Delimiter in content
        "User session restored",
        "DB query | partial result",            # TRAP
        "Health check passed"
    ]

    # Ground Truth Logic
    # ID -> (datetime_obj, status_int, latency_ms)
    latest_state = {}
    
    log_lines = []
    
    # Generate random events
    for _ in range(NUM_ENTRIES):
        req_id = random.choice(ids)
        
        # Random Time: Jan 2024
        day = random.randint(1, 31)
        hour = random.randint(0, 23)
        minute = random.randint(0, 59)
        seconds = random.randint(0, 59)
        
        dt = datetime.datetime(2024, 1, day, hour, minute, seconds)
        # Format: DD/MM/YYYY HH:MM:SS (e.g., 05/01/2024)
        # This breaks string sorting because 05/01 < 10/01 (text), but Jan 5 < Jan 10 (time)
        ts_str = dt.strftime("%d/%m/%Y %H:%M:%S")
        
        # Status
        base_status = random.choice(statuses)
        dirty_status = base_status + random.choice(status_suffixes)
        
        # Latency
        ms = random.randint(20, 5000)
        if random.random() < 0.4:
            lat_str = f"{ms/1000.0:.3f}s"
        else:
            lat_str = f"{ms}ms"
            
        # Message
        msg = random.choice(messages)
        
        # Build Line: ID | TIME | STATUS | LATENCY | MSG
        line = f"{req_id} | {ts_str} | {dirty_status} | {lat_str} | {msg}"
        log_lines.append(line)
        
        # Update Ground Truth if this is newer
        if req_id not in latest_state or dt > latest_state[req_id][0]:
            latest_state[req_id] = (dt, base_status, ms)
            
    # Shuffle the lines to enforce parsing
    random.shuffle(log_lines)
    
    # Compute Expected Averages
    # Status -> List of ms
    groups = {}
    for _, status, ms in latest_state.values():
        if status not in groups:
            groups[status] = []
        groups[status].append(ms)
        
    averages = {}
    for s, vals in groups.items():
        averages[s] = sum(vals) / len(vals)
        
    return averages, "\n".join(log_lines)

GROUND_TRUTH_AVERAGES, LOG_CONTENT = generate_dataset()

with open(FILENAME, "w", encoding="utf-8") as f:
    f.write(LOG_CONTENT)


# --- TOOLS ---

class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None

class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool

def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    try:
        # Provide datetime and standard libs
        namespace = {
            "re": re, 
            "math": math,
            "io": io,
            "datetime": datetime
        }
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exec(expression, namespace, namespace)
        return {"result": stdout.getvalue(), "error": None}
    except Exception as e:
        return {"result": None, "error": str(e)}

def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    return {"answer": answer, "submitted": True}

TOOLS: list[ToolUnionParam] = [
    {
        "name": "python_expression",
        "description": "Execute Python code. Returns stdout.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Python script to execute.",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit the result.",
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "description": "Dict: {'STATUS_CODE': AVERAGE_MS}",
                    "type": "object"
                }
            },
            "required": ["answer"],
        },
    },
]

TOOL_HANDLERS: dict[str, Callable[..., Any]] = {
    "python_expression": python_expression_tool,
    "submit_answer": submit_answer_tool,
}

# --- PROMPT ---

PROMPT = f"""
Analyze `{FILENAME}`.
**Format:** `ID | TIMESTAMP | STATUS | LATENCY | MESSAGE`

**Context:**
This is a distributed trace log. 
1. **Concurrency:** Requests (`ID`) are logged multiple times (retries/updates).
2. **Ordering:** The file is **SHUFFLED** (not chronological).
3. **Constraint:** For each `ID`, you must find the entry with the **LATEST** timestamp (`DD/MM/YYYY HH:MM:SS`). Use ONLY that entry for statistics.

**Data Messiness:**
- `MESSAGE` may contain the delimiter `|`.
- `STATUS` contains noise (e.g. `200-OK`). Extract the integer.
- `LATENCY` is mixed units (`ms` or `s`).

**Goal:**
Calculate **Average Latency (ms)** per **Status Code** based on the resolved latest entries.
Submit: `{{'200': 150.0, ...}}`

**Requirements:**
- Use `python_expression`.
- **Code must be CONCISE.**
- **Do NOT hardcode IDs.** Parse logic dynamically.
"""

# --- GRADING ---

def grading_func(result: Any) -> bool:
    if not isinstance(result, dict):
        return False

    # Check keys
    if not all(k in result for k in GROUND_TRUTH_AVERAGES):
        return False

    # Check values
    for status, expected in GROUND_TRUTH_AVERAGES.items():
        got = result.get(status)
        if not isinstance(got, (int, float)):
            return False
            
        if abs(got - expected) > 1.5:
            return False

    return True