"""
Configuration loader for HEP-CoPilot
Loads settings from YAML and environment variables
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Singleton configuration class"""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._load_config()
        return cls._instance
    
    @classmethod
    def _load_config(cls):
        """Load configuration from YAML and merge with env vars"""
        config_path = Path(__file__).parent / "settings.yaml"
        
        with open(config_path, 'r') as f:
            cls._config = yaml.safe_load(f)
        
        # Override with environment variables
        cls._override_from_env()
    
    @classmethod
    def _override_from_env(cls):
        """Override config values with environment variables"""
        # Database
        if os.getenv('DB_HOST'):
            cls._config['database']['host'] = os.getenv('DB_HOST')
        if os.getenv('DB_PORT'):
            cls._config['database']['port'] = int(os.getenv('DB_PORT'))
        if os.getenv('DB_NAME'):
            cls._config['database']['database'] = os.getenv('DB_NAME')
        if os.getenv('DB_USER'):
            cls._config['database']['user'] = os.getenv('DB_USER')
        if os.getenv('DB_PASSWORD'):
            cls._config['database']['password'] = os.getenv('DB_PASSWORD')
        
        # Embeddings
        if os.getenv('EMBEDDING_MODEL'):
            cls._config['embeddings']['model_name'] = os.getenv('EMBEDDING_MODEL')
        
        # Elasticsearch
        if os.getenv('ES_ENABLED'):
            cls._config['logging']['elasticsearch']['enabled'] = os.getenv('ES_ENABLED').lower() == 'true'
        if os.getenv('ES_HOST'):
            cls._config['logging']['elasticsearch']['host'] = os.getenv('ES_HOST')
    
    @classmethod
    def get(cls, *keys: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        Example: Config.get('database', 'host')
        """
        if cls._config is None:
            cls._load_config()
        
        value = cls._config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value
    
    @classmethod
    def get_all(cls) -> Dict[str, Any]:
        """Get entire configuration dictionary"""
        if cls._config is None:
            cls._load_config()
        return cls._config.copy()
    
    # Convenience properties
    @property
    def db_params(self) -> Dict[str, Any]:
        return self.get('database')
    
    @property
    def embedding_model_name(self) -> str:
        return self.get('embeddings', 'model_name')
    
    @property
    def embedding_dimension(self) -> int:
        return self.get('embeddings', 'dimension')


# Singleton instance
config = Config()


# Helper function for backward compatibility
def get_config(*keys: str, default: Any = None) -> Any:
    """Get configuration value"""
    return config.get(*keys, default=default)
