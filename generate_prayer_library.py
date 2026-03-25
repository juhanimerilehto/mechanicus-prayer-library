#!/usr/bin/env python3
"""
Mechanicus Prayer Library Generator
Generate prayers for ALL component × operation combinations using parallel processing
"""

import torch
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import multiprocessing as mp
from queue import Queue
from threading import Thread
import sys

# Add model directory to path
MODEL_DIR = Path("mechanicus-prayer-gpt2")
if MODEL_DIR.exists():
    sys.path.insert(0, str(MODEL_DIR.absolute()))

from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================================
# CONFIGURATION
# ============================================================================

# Components (same as training)
COMPONENTS = [
    # Cogitation & Data
    "cogitator", "data-slate", "logic engine", "memory core", "hololithic display",
    "vox-caster", "auspex scanner", "noospheric relay", "archive terminal",
    
    # Power & Energy
    "plasma reactor", "power cell", "capacitor bank", "energy conduit", 
    "fusion core", "generator", "battery array", "thermal regulator",
    
    # Weapons
    "bolter", "lasgun", "plasma weapon", "melta charge", "power weapon",
    "chainsword", "flamer", "autocannon", "lascannon", "missile launcher",
    
    # Machinery
    "hydraulic press", "conveyor system", "pump", "valve assembly", "bearing",
    "cooling system", "air compressor", "servitor", "mechanical lock",
    
    # Vehicles
    "Rhino transport", "Land Raider", "Chimera APC", "Sentinel walker",
    "Taurox", "bike squadron", "drop pod", "Thunderhawk",
    
    # Medical/Augmentation
    "medicae scanner", "surgical servitor", "augmetic limb", "bionics interface",
    "pain suppressor", "cybernetic eye", "neural implant",
    
    # Environment
    "atmosphere processor", "air filtration", "gravity generator", 
    "hydroponics bay", "water reclamator", "emergency bulkhead",
    
    # Sensors/Navigation
    "proximity sensor", "radar array", "star chart", "gyroscope",
    "motion detector", "thermal imager",
    
    # Communications
    "vox transmitter", "emergency beacon", "signal relay", "astropathic choir",
    
    # Manufacturing
    "forge anvil", "welding torch", "cutting laser", "assembly servitor",
    "metal caster", "quality scanner",
]

OPERATIONS = [
    "activation", "startup", "shutdown", "calibration", "initialization",
    "blessing", "consecration", "purification", "operation", "maintenance",
    "repair", "preparation", "cooling", "charging", "cycling",
    "engagement", "targeting", "loading", "synchronization", "sterilization",
    "recalibration", "diagnostics", "reset", "emergency procedure",
]

# Generation parameters
TEMPERATURE = 0.65
TOP_K = 30
MAX_NEW_TOKENS = 256

# Parallel processing
NUM_WORKERS = 4  # Adjust based on your GPU/CPU

# Output
OUTPUT_DIR = Path("prayer_library")

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Prayer:
    """Single prayer entry"""
    component: str
    operation: str
    prompt: str
    prayer: str
    generated_at: str
    worker_id: int
    
    def to_dict(self):
        return asdict(self)


# ============================================================================
# WORKER PROCESS
# ============================================================================

def generate_prayers_worker(
    worker_id: int,
    combinations: List[Tuple[str, str]],
    results_queue: mp.Queue,
    progress_queue: mp.Queue,
):
    """
    Worker process that loads model and generates prayers
    """
    try:
        # Load model and tokenizer
        print(f"[Worker {worker_id}] Loading model...")
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_DIR,
            trust_remote_code=True
        )
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
        model.eval()
        
        # Use GPU if available
        device = torch.device(f"cuda:{worker_id % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        print(f"[Worker {worker_id}] Ready! Device: {device}")
        print(f"[Worker {worker_id}] Processing {len(combinations)} combinations")
        
        # Generate prayers
        for idx, (component, operation) in enumerate(combinations):
            try:
                # Create prompt
                prompt = f"<|user|>Prayer for {operation} of the {component}.<|end|>\n<|assistant|>"
                
                # Tokenize
                inputs = tokenizer(prompt, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # Generate
                with torch.no_grad():
                    outputs = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=torch.ones_like(inputs["input_ids"]),
                        max_new_tokens=MAX_NEW_TOKENS,
                        temperature=TEMPERATURE,
                        top_k=TOP_K,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                
                # Decode
                text = tokenizer.decode(outputs[0], skip_special_tokens=False)
                
                # Extract prayer
                if "<|assistant|>" in text:
                    prayer = text.split("<|assistant|>", 1)[1]
                    if "<|end|>" in prayer:
                        prayer = prayer.split("<|end|>")[0]
                    prayer = prayer.strip()
                else:
                    prayer = text[len(prompt):].strip()
                
                # Create prayer object
                prayer_obj = Prayer(
                    component=component,
                    operation=operation,
                    prompt=prompt,
                    prayer=prayer,
                    generated_at=datetime.now().isoformat(),
                    worker_id=worker_id,
                )
                
                # Send result
                results_queue.put(prayer_obj)
                progress_queue.put(1)
                
            except Exception as e:
                print(f"[Worker {worker_id}] Error generating {component}/{operation}: {e}")
                progress_queue.put(1)  # Still count as processed
        
        print(f"[Worker {worker_id}] Finished!")
        
    except Exception as e:
        print(f"[Worker {worker_id}] Fatal error: {e}")


# ============================================================================
# PROGRESS TRACKER
# ============================================================================

def progress_tracker(total: int, progress_queue: mp.Queue):
    """Track and display progress"""
    completed = 0
    start_time = time.time()
    
    print("\n" + "=" * 70)
    print(f"GENERATING {total} PRAYERS")
    print("=" * 70)
    
    while completed < total:
        try:
            progress_queue.get(timeout=1)
            completed += 1
            
            # Calculate stats
            elapsed = time.time() - start_time
            rate = completed / elapsed if elapsed > 0 else 0
            eta = (total - completed) / rate if rate > 0 else 0
            
            # Progress bar
            pct = (completed / total) * 100
            bar_len = 50
            filled = int(bar_len * completed / total)
            bar = "█" * filled + "░" * (bar_len - filled)
            
            print(f"\r[{bar}] {completed}/{total} ({pct:.1f}%) | "
                  f"{rate:.1f} prayers/s | ETA: {eta/60:.1f}m", end="", flush=True)
            
        except:
            continue
    
    elapsed = time.time() - start_time
    print(f"\n\n✓ Complete! Generated {total} prayers in {elapsed/60:.1f} minutes")


# ============================================================================
# OUTPUT FORMATTERS
# ============================================================================

def save_json_database(prayers: List[Prayer], output_dir: Path):
    """Save as JSON database"""
    output_file = output_dir / "prayer_database.json"
    
    data = {
        "metadata": {
            "total_prayers": len(prayers),
            "generated_at": datetime.now().isoformat(),
            "model": "merileijona/mechanicus-prayer-gpt2",
            "components": len(set(p.component for p in prayers)),
            "operations": len(set(p.operation for p in prayers)),
        },
        "prayers": [p.to_dict() for p in prayers]
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ JSON: {output_file}")


def save_markdown_book(prayers: List[Prayer], output_dir: Path):
    """Save as markdown book with table of contents"""
    output_file = output_dir / "prayer_book.md"
    
    # Group by component
    by_component = {}
    for p in prayers:
        if p.component not in by_component:
            by_component[p.component] = []
        by_component[p.component].append(p)
    
    with open(output_file, "w", encoding="utf-8") as f:
        # Header
        f.write("# The Omnissiah's Codex\n")
        f.write("## Complete Prayer Library of the Adeptus Mechanicus\n\n")
        f.write(f"*Generated: {datetime.now().strftime('%Y-%m-%d')}*\n\n")
        f.write(f"**Total Prayers:** {len(prayers)}\n\n")
        
        # Table of Contents
        f.write("## Table of Contents\n\n")
        for component in sorted(by_component.keys()):
            anchor = component.lower().replace(" ", "-")
            f.write(f"- [{component.title()}](#{anchor})\n")
        
        f.write("\n---\n\n")
        
        # Prayers by component
        for component in sorted(by_component.keys()):
            f.write(f"## {component.title()}\n\n")
            
            for prayer in sorted(by_component[component], key=lambda x: x.operation):
                f.write(f"### {prayer.operation.title()}\n\n")
                f.write(f"**Request:** *Prayer for {prayer.operation} of the {prayer.component}.*\n\n")
                f.write("**Prayer:**\n\n")
                for line in prayer.prayer.split('\n'):
                    f.write(f"> {line}\n")
                f.write("\n---\n\n")
    
    print(f"  ✓ Markdown: {output_file}")


def save_html_library(prayers: List[Prayer], output_dir: Path):
    """Save as interactive HTML with search"""
    output_file = output_dir / "prayer_library.html"
    
    # Group by component
    by_component = {}
    for p in prayers:
        if p.component not in by_component:
            by_component[p.component] = []
        by_component[p.component].append(p)
    
    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>The Omnissiah's Codex - Prayer Library</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Georgia', serif;
            background: #1a1a1a;
            color: #d4af37;
            padding: 20px;
            line-height: 1.6;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        header {
            text-align: center;
            padding: 40px 0;
            border-bottom: 3px solid #d4af37;
            margin-bottom: 40px;
        }
        h1 { font-size: 3em; color: #ff6b35; text-shadow: 2px 2px 4px #000; }
        .subtitle { font-style: italic; color: #888; margin-top: 10px; }
        .search-box {
            margin: 30px 0;
            padding: 20px;
            background: #2a2a2a;
            border-radius: 8px;
        }
        input[type="text"] {
            width: 100%;
            padding: 15px;
            font-size: 1.1em;
            background: #333;
            border: 2px solid #d4af37;
            color: #d4af37;
            border-radius: 4px;
        }
        .stats {
            display: flex;
            justify-content: space-around;
            margin: 20px 0;
            padding: 20px;
            background: #2a2a2a;
            border-radius: 8px;
        }
        .stat { text-align: center; }
        .stat-value { font-size: 2em; color: #ff6b35; }
        .component-section {
            margin: 40px 0;
            padding: 20px;
            background: #2a2a2a;
            border-radius: 8px;
            border-left: 4px solid #d4af37;
        }
        .component-title {
            font-size: 1.8em;
            color: #ff6b35;
            margin-bottom: 20px;
            cursor: pointer;
        }
        .prayer-card {
            margin: 20px 0;
            padding: 20px;
            background: #333;
            border-radius: 4px;
            border-left: 3px solid #666;
        }
        .prayer-operation {
            font-size: 1.2em;
            color: #d4af37;
            margin-bottom: 10px;
        }
        .prayer-text {
            color: #ccc;
            font-style: italic;
            padding: 15px;
            background: #222;
            border-radius: 4px;
            white-space: pre-line;
        }
        .hidden { display: none; }
        footer {
            margin-top: 60px;
            padding: 20px;
            text-align: center;
            border-top: 2px solid #d4af37;
            color: #888;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>⚙️ The Omnissiah's Codex ⚙️</h1>
            <div class="subtitle">Complete Prayer Library of the Adeptus Mechanicus</div>
            <div class="subtitle">Generated by merileijona/mechanicus-prayer-gpt2</div>
        </header>
        
        <div class="stats">
            <div class="stat">
                <div class="stat-value">""" + str(len(prayers)) + """</div>
                <div>Total Prayers</div>
            </div>
            <div class="stat">
                <div class="stat-value">""" + str(len(by_component)) + """</div>
                <div>Components</div>
            </div>
            <div class="stat">
                <div class="stat-value">""" + str(len(OPERATIONS)) + """</div>
                <div>Operations</div>
            </div>
        </div>
        
        <div class="search-box">
            <input type="text" id="searchInput" placeholder="Search prayers by component, operation, or text..." onkeyup="filterPrayers()">
        </div>
        
        <div id="prayerLibrary">
"""
    
    # Add prayers grouped by component
    for component in sorted(by_component.keys()):
        html += f"""
        <div class="component-section" data-component="{component}">
            <div class="component-title">{component.title()}</div>
            <div class="prayers">
"""
        for prayer in sorted(by_component[component], key=lambda x: x.operation):
            prayer_text = prayer.prayer.replace('\n', '\n')
            html += f"""
            <div class="prayer-card" data-operation="{prayer.operation}" data-text="{prayer.prayer.lower()}">
                <div class="prayer-operation">{prayer.operation.title()}</div>
                <div class="prayer-text">{prayer_text}</div>
            </div>
"""
        html += """
            </div>
        </div>
"""
    
    html += """
        </div>
        
        <footer>
            <p>From the weakness of the mind, Omnissiah save us.</p>
            <p>From the lies of the Antipath, circuit preserve us.</p>
            <p>From the rage of the Beast, iron protect us.</p>
        </footer>
    </div>
    
    <script>
        function filterPrayers() {
            const input = document.getElementById('searchInput');
            const filter = input.value.toLowerCase();
            const sections = document.querySelectorAll('.component-section');
            
            sections.forEach(section => {
                const component = section.dataset.component.toLowerCase();
                const prayers = section.querySelectorAll('.prayer-card');
                let sectionHasMatch = false;
                
                prayers.forEach(prayer => {
                    const operation = prayer.dataset.operation.toLowerCase();
                    const text = prayer.dataset.text;
                    
                    if (component.includes(filter) || operation.includes(filter) || text.includes(filter)) {
                        prayer.classList.remove('hidden');
                        sectionHasMatch = true;
                    } else {
                        prayer.classList.add('hidden');
                    }
                });
                
                section.classList.toggle('hidden', !sectionHasMatch && filter.length > 0);
            });
        }
    </script>
</body>
</html>
"""
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"  ✓ HTML: {output_file}")


def save_csv_export(prayers: List[Prayer], output_dir: Path):
    """Save as CSV for analysis"""
    import csv
    
    output_file = output_dir / "prayer_database.csv"
    
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["component", "operation", "prayer", "generated_at"])
        writer.writeheader()
        
        for p in prayers:
            writer.writerow({
                "component": p.component,
                "operation": p.operation,
                "prayer": p.prayer.replace('\n', ' | '),
                "generated_at": p.generated_at,
            })
    
    print(f"  ✓ CSV: {output_file}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Generate all combinations
    combinations = [(c, o) for c in COMPONENTS for o in OPERATIONS]
    total = len(combinations)
    
    print("=" * 70)
    print("MECHANICUS PRAYER LIBRARY GENERATOR")
    print("=" * 70)
    print(f"Components: {len(COMPONENTS)}")
    print(f"Operations: {len(OPERATIONS)}")
    print(f"Total combinations: {total}")
    print(f"Parallel workers: {NUM_WORKERS}")
    print(f"Model: {MODEL_DIR}")
    print(f"Output: {OUTPUT_DIR}/")
    print("=" * 70)
    
    # Split combinations among workers
    chunk_size = (total + NUM_WORKERS - 1) // NUM_WORKERS
    chunks = [combinations[i:i + chunk_size] for i in range(0, total, chunk_size)]
    
    # Create queues
    results_queue = mp.Queue()
    progress_queue = mp.Queue()
    
    # Start progress tracker
    progress_thread = Thread(target=progress_tracker, args=(total, progress_queue))
    progress_thread.start()
    
    # Start workers
    processes = []
    for worker_id in range(NUM_WORKERS):
        if worker_id < len(chunks):
            p = mp.Process(
                target=generate_prayers_worker,
                args=(worker_id, chunks[worker_id], results_queue, progress_queue)
            )
            p.start()
            processes.append(p)
    
    # Collect results
    prayers = []
    while len(prayers) < total:
        try:
            prayer = results_queue.get(timeout=1)
            prayers.append(prayer)
        except:
            # Check if all processes are done
            if all(not p.is_alive() for p in processes):
                break
    
    # Wait for completion
    for p in processes:
        p.join()
    
    progress_thread.join()
    
    # Save in multiple formats
    print("\n" + "=" * 70)
    print("SAVING LIBRARY")
    print("=" * 70)
    
    save_json_database(prayers, OUTPUT_DIR)
    save_markdown_book(prayers, OUTPUT_DIR)
    save_html_library(prayers, OUTPUT_DIR)
    save_csv_export(prayers, OUTPUT_DIR)
    
    print("\n" + "=" * 70)
    print("✓ LIBRARY COMPLETE!")
    print("=" * 70)
    print(f"\nGenerated {len(prayers)}/{total} prayers")
    print(f"Output directory: {OUTPUT_DIR.absolute()}/")
    print(f"\nFiles:")
    print(f"  - prayer_database.json  (programmatic access)")
    print(f"  - prayer_book.md        (readable book)")
    print(f"  - prayer_library.html   (interactive search)")
    print(f"  - prayer_database.csv   (data analysis)")
    print("\n🎯 Praise the Omnissiah! The sacred library is complete!")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)  # Required for CUDA
    main()