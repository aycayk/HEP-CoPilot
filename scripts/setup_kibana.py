#!/usr/bin/env python3
"""
Kibana/Elasticsearch Setup Script
=================================

Automates the creation of:
1. Index Templates with strict mappings (avoid field explosion)
2. Initialization of indices
3. (Optional) Kibana Index Patterns if API available

Usage:
    python scripts/setup_kibana.py
"""

import os
from elasticsearch import Elasticsearch

# Configuration
ES_HOST = os.getenv("ES_HOST", "localhost")
ES_PORT = int(os.getenv("ES_PORT", "9200"))
INDEX_NAME = "hep-reasoning-traces"

def get_es():
    return Elasticsearch(f"http://{ES_HOST}:{ES_PORT}")

def setup_mappings(es):
    """
    Apply mappings with 'flattened' type for details to prevent explosion.
    Promote key fields to keywords for aggregation.
    """
    mapping = {
        "properties": {
            "timestamp": {"type": "date"},
            "trace_id": {"type": "keyword"},
            "session_id": {"type": "keyword"},
            "question": {"type": "text"},
            "step": {"type": "keyword"},
            "agent": {"type": "keyword"},
            
            # Key Observability Metrics (Root Level) - Explicit Keywords
            "consistency_assessment": {"type": "keyword"},
            "hard_stop": {"type": "boolean"},
            "plot_success": {"type": "boolean"},
            "trace_id": {"type": "keyword"},
            "session_id": {"type": "keyword"},
            "step": {"type": "keyword"},
            "agent": {"type": "keyword"},
            
            # The Danger Zone: Flat it down
            "details": {"type": "flattened"} 
        }
    }
    
    # 1. Create/Update Index Template (ES8+ way using composable templates)
    template_name = "hep-traces-template"
    try:
        # Check if we should use legacy or composable. Let's use put_index_template (composable)
        # Structure is slightly different: {"index_patterns": ..., "template": {"mappings": ...}}
        es.indices.put_index_template(
            name=template_name,
            body={
                "index_patterns": ["hep-reasoning-traces*"],
                "template": {
                    "mappings": mapping,
                    "settings": {
                        "number_of_shards": 1,
                        "number_of_replicas": 0
                    }
                },
                "priority": 100
            }
        )
        print(f"✅ Index Template '{template_name}' created/updated (ES8+ API).")
    except Exception as e:
        print(f"❌ Failed to create template: {e}")

    # 2. Create Index if not exists
    if not es.indices.exists(index=INDEX_NAME):
        try:
            es.indices.create(index=INDEX_NAME)
            print(f"✅ Index '{INDEX_NAME}' created.")
        except Exception as e:
            print(f"❌ Failed to create index: {e}")
    else:
        print(f"ℹ️ Index '{INDEX_NAME}' already exists (mappings might not update unless reindexed).")

    print("\n--- Kibana Setup Info ---")
    print(f"1. Open Kibana (http://localhost:5601)")
    print(f"2. Go to Stack Management > Index Patterns")
    print(f"3. Create Index Pattern: '{INDEX_NAME}*'")
    print(f"4. Select 'timestamp' as time field.")

if __name__ == "__main__":
    print(f"Connecting to ES at {ES_HOST}:{ES_PORT}...")
    es = get_es()
    if es.ping():
        print("✅ Connected to Elasticsearch")
        setup_mappings(es)
    else:
        print("❌ Could not connect to Elasticsearch. Is it running?")
