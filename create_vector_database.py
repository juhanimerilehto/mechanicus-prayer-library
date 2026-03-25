#!/usr/bin/env python3
"""
Mechanicus Prayer Vector Database - Qdrant Integration (FIXED)
Simplified version with correct Qdrant API calls
"""

import json
from pathlib import Path
from typing import List, Dict

# ============================================================================
# DEPENDENCIES CHECK
# ============================================================================
print("📦 Checking dependencies...")

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
    print("  ✓ qdrant-client")
except ImportError:
    print("  ✗ qdrant-client not found")
    print("  Install: pip install qdrant-client")
    exit(1)

try:
    from sentence_transformers import SentenceTransformer
    print("  ✓ sentence-transformers")
except ImportError:
    print("  ✗ sentence-transformers not found")
    print("  Install: pip install sentence-transformers")
    exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

PRAYER_LIBRARY = Path("prayer_library/prayer_database.json")
QDRANT_PATH = Path("prayer_vector_db")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions
COLLECTION_NAME = "mechanicus_prayers"

# ============================================================================
# LOAD PRAYERS
# ============================================================================

def load_prayers() -> List[Dict]:
    """Load prayers from JSON"""
    print("\n" + "=" * 70)
    print("LOADING PRAYER LIBRARY")
    print("=" * 70)
    
    if not PRAYER_LIBRARY.exists():
        print(f"❌ Not found: {PRAYER_LIBRARY}")
        print("   Run: python generate_prayer_library.py")
        exit(1)
    
    with open(PRAYER_LIBRARY, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    prayers = data.get("prayers", [])
    print(f"✓ Loaded {len(prayers)} prayers")
    return prayers

# ============================================================================
# LOAD EMBEDDING MODEL
# ============================================================================

def load_model():
    """Load embedding model"""
    print("\n" + "=" * 70)
    print("LOADING EMBEDDING MODEL")
    print("=" * 70)
    print(f"Model: {EMBEDDING_MODEL}")
    print("Converting text to 384-dimensional vectors")
    
    model = SentenceTransformer(EMBEDDING_MODEL)
    test = model.encode("test")
    print(f"✓ Model loaded! Dimension: {len(test)}")
    return model

# ============================================================================
# INITIALIZE DATABASE
# ============================================================================

def setup_database():
    """Create Qdrant database"""
    print("\n" + "=" * 70)
    print("SETTING UP QDRANT DATABASE")
    print("=" * 70)
    print(f"Location: {QDRANT_PATH.absolute()}")
    
    # Create client
    client = QdrantClient(path=str(QDRANT_PATH))
    
    # Check existing collections
    try:
        collections = client.get_collections().collections
        exists = any(c.name == COLLECTION_NAME for c in collections)
        
        if exists:
            print(f"✓ Collection '{COLLECTION_NAME}' exists")
            info = client.get_collection(COLLECTION_NAME)
            print(f"  Current prayers: {info.points_count}")
            
            response = input("\nRecreate? (y/N): ").strip().lower()
            if response == 'y':
                client.delete_collection(COLLECTION_NAME)
                return client, True
            return client, False
    except:
        pass
    
    return client, True

def create_collection(client: QdrantClient):
    """Create new collection"""
    print("\nCreating collection...")
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )
    
    print("✓ Collection created!")

# ============================================================================
# INDEX PRAYERS
# ============================================================================

def index_prayers(client: QdrantClient, model: SentenceTransformer, prayers: List[Dict]):
    """Convert prayers to vectors and store"""
    print("\n" + "=" * 70)
    print("INDEXING PRAYERS")
    print("=" * 70)
    
    points = []
    for idx, prayer in enumerate(prayers):
        # Create searchable text
        text = f"{prayer['component']} {prayer['operation']}: {prayer['prayer']}"
        
        # Convert to vector
        vector = model.encode(text).tolist()
        
        # Create point
        point = PointStruct(
            id=idx,
            vector=vector,
            payload={
                "component": prayer["component"],
                "operation": prayer["operation"],
                "prayer": prayer["prayer"],
            }
        )
        points.append(point)
        
        if (idx + 1) % 200 == 0:
            print(f"  Processed {idx + 1}/{len(prayers)}...")
    
    # Upload in batches
    print(f"\nUploading {len(points)} vectors...")
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        print(f"  Batch {i//batch_size + 1}/{(len(points)-1)//batch_size + 1}")
    
    print("✓ All prayers indexed!")

# ============================================================================
# SEARCH FUNCTIONS (FIXED)
# ============================================================================

def search_prayers(
    client: QdrantClient,
    model: SentenceTransformer,
    query: str,
    component: str = None,
    operation: str = None,
    limit: int = 5
):
    """
    Search for prayers
    Works with any qdrant-client version
    """
    # Convert query to vector
    query_vector = model.encode(query).tolist()
    
    # Build filter if needed
    filter_obj = None
    if component or operation:
        conditions = []
        if component:
            conditions.append(FieldCondition(key="component", match=MatchValue(value=component)))
        if operation:
            conditions.append(FieldCondition(key="operation", match=MatchValue(value=operation)))
        filter_obj = Filter(must=conditions)
    
    # Try different API methods (compatibility with different versions)
    try:
        # Try modern API first
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=filter_obj,
            limit=limit
        ).points
    except AttributeError:
        try:
            # Try older API
            results = client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vector,
                query_filter=filter_obj,
                limit=limit
            )
        except:
            # Last resort: basic search
            from qdrant_client.http import models as rest
            results = client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vector,
                limit=limit
            )
    
    return results

# ============================================================================
# EXAMPLE SEARCHES
# ============================================================================

def run_examples(client: QdrantClient, model: SentenceTransformer):
    """Run example searches"""
    print("\n" + "=" * 70)
    print("EXAMPLE SEARCHES")
    print("=" * 70)
    
    examples = [
        ("prayers about purification", None, None),
        ("emergency power", "plasma reactor", None),
        ("bless machine spirit", None, "blessing"),
    ]
    
    for i, (query, comp, op) in enumerate(examples, 1):
        print(f"\n[Example {i}] '{query}'")
        if comp:
            print(f"  Filter: component='{comp}'")
        if op:
            print(f"  Filter: operation='{op}'")
        
        results = search_prayers(client, model, query, comp, op, limit=3)
        
        print(f"\n  Top results:")
        for j, result in enumerate(results, 1):
            payload = result.payload
            score = result.score
            print(f"    {j}. {payload['component']} - {payload['operation']} (score: {score:.3f})")
        print("-" * 70)

# ============================================================================
# INTERACTIVE SEARCH
# ============================================================================

def interactive_search(client: QdrantClient, model: SentenceTransformer):
    """Interactive search demo"""
    print("\n" + "=" * 70)
    print("INTERACTIVE SEARCH")
    print("=" * 70)
    print("\nTry searches like:")
    print("  - 'prayers about making things holy'")
    print("  - 'emergency power problems'")
    print("  - 'weapon maintenance'")
    print("\nType 'quit' to exit\n")
    
    while True:
        query = input("🔍 Search: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            break
        
        if not query:
            continue
        
        component = input("  Filter component (or Enter): ").strip() or None
        operation = input("  Filter operation (or Enter): ").strip() or None
        
        print("\nSearching...")
        results = search_prayers(client, model, query, component, operation, limit=3)
        
        print(f"\n📚 Found {len(results)} results:\n")
        for i, result in enumerate(results, 1):
            payload = result.payload
            print(f"[{i}] {payload['component'].upper()} - {payload['operation'].upper()}")
            print(f"    Similarity: {result.score:.3f}")
            print(f"    Prayer:")
            for line in payload['prayer'].split('\n'):
                print(f"      {line}")
            print()
        print("-" * 70)

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("⚙️  MECHANICUS PRAYER VECTOR DATABASE ⚙️")
    print("=" * 70)
    
    # Load
    prayers = load_prayers()
    model = load_model()
    
    # Setup database
    client, should_create = setup_database()
    
    if should_create:
        create_collection(client)
        index_prayers(client, model, prayers)
    
    # Examples
    run_examples(client, model)
    
    # Interactive
    response = input("\n\nStart interactive search? (Y/n): ").strip().lower()
    if response != 'n':
        interactive_search(client, model)
    
    print("\n" + "=" * 70)
    print("✓ COMPLETE!")
    print("=" * 70)
    print(f"\nDatabase: {QDRANT_PATH.absolute()}")
    print(f"Prayers: {len(prayers)}")
    print("\n⚙️ Praise the Omnissiah! ⚙️")

if __name__ == "__main__":
    main()