# Prayer Library Generator Configuration

## Hardware Settings
NUM_WORKERS = 4  # How many models to run in parallel
# Adjust based on your hardware:
#   - 1 GPU: 1-2 workers
#   - 2 GPUs: 2-4 workers  
#   - CPU only: 2-3 workers (will be slow)

## Generation Parameters
TEMPERATURE = 0.65  # Lower = more consistent, Higher = more creative
TOP_K = 30          # Limits vocabulary diversity
MAX_NEW_TOKENS = 256  # Maximum prayer length

## Output Settings
OUTPUT_DIR = "prayer_library"  # Where to save results

## Components to Include (comment out to exclude)
COMPONENTS = [
    # Cogitation & Data
    "cogitator",
    "data-slate",
    "logic engine",
    "memory core",
    "hololithic display",
    "vox-caster",
    "auspex scanner",
    "noospheric relay",
    "archive terminal",
    
    # Power & Energy
    "plasma reactor",
    "power cell",
    "capacitor bank",
    "energy conduit",
    "fusion core",
    "generator",
    "battery array",
    "thermal regulator",
    
    # Weapons
    "bolter",
    "lasgun",
    "plasma weapon",
    "melta charge",
    "power weapon",
    "chainsword",
    "flamer",
    "autocannon",
    "lascannon",
    "missile launcher",
    
    # Machinery
    "hydraulic press",
    "conveyor system",
    "pump",
    "valve assembly",
    "bearing",
    "cooling system",
    "air compressor",
    "servitor",
    "mechanical lock",
    
    # Vehicles
    "Rhino transport",
    "Land Raider",
    "Chimera APC",
    "Sentinel walker",
    "Taurox",
    "bike squadron",
    "drop pod",
    "Thunderhawk",
    
    # Medical/Augmentation
    "medicae scanner",
    "surgical servitor",
    "augmetic limb",
    "bionics interface",
    "pain suppressor",
    "cybernetic eye",
    "neural implant",
    
    # Environment
    "atmosphere processor",
    "air filtration",
    "gravity generator",
    "hydroponics bay",
    "water reclamator",
    "emergency bulkhead",
    
    # Sensors/Navigation
    "proximity sensor",
    "radar array",
    "star chart",
    "gyroscope",
    "motion detector",
    "thermal imager",
    
    # Communications
    "vox transmitter",
    "emergency beacon",
    "signal relay",
    "astropathic choir",
    
    # Manufacturing
    "forge anvil",
    "welding torch",
    "cutting laser",
    "assembly servitor",
    "metal caster",
    "quality scanner",
]

OPERATIONS = [
    "activation",
    "startup",
    "shutdown",
    "calibration",
    "initialization",
    "blessing",
    "consecration",
    "purification",
    "operation",
    "maintenance",
    "repair",
    "preparation",
    "cooling",
    "charging",
    "cycling",
    "engagement",
    "targeting",
    "loading",
    "synchronization",
    "sterilization",
    "recalibration",
    "diagnostics",
    "reset",
    "emergency procedure",
]

## Performance Estimates
# Total combinations: len(COMPONENTS) × len(OPERATIONS) = 73 × 24 = 1,752
#
# With 4 workers:
#   - ~438 prayers per worker
#   - ~10 seconds per prayer on GPU
#   - Total time: ~1 hour
#
# With 1 worker (CPU):
#   - ~20-30 seconds per prayer
#   - Total time: ~10-15 hours