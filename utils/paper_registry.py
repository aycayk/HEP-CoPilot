"""
Paper Registry - Canonical Paper Identity Resolver

This module provides the single source of truth for paper identity mapping.
It ensures that UI selections are correctly resolved to paper_key/arxiv_id
and prevents article confusion.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


class PaperResolutionError(Exception):
    """Raised when a paper reference cannot be resolved."""
    pass


@dataclass
class PaperInfo:
    """Canonical paper information."""
    paper_key: str
    paper_id: int
    arxiv_id: str
    hepdata_record: str
    title: str
    experiment: str
    signature_type: str
    hepdata_dir: str
    particle_types: List[str]
    observable_types: List[str]
    mass_unit: str
    xsec_unit: str
    has_ctau_scan: bool
    description: str
    ctau_range: Optional[List[float]] = None
    
    def __post_init__(self):
        """Validate required fields."""
        if not self.paper_key:
            raise ValueError("paper_key is required")
        if not self.arxiv_id:
            raise ValueError("arxiv_id is required")
        if self.paper_id < 1:
            raise ValueError("paper_id must be positive")
    
    @property
    def display_name(self) -> str:
        """Human-readable display name."""
        return f"Paper {self.paper_id}: {self.title[:50]}... (arXiv:{self.arxiv_id})"
    
    @property
    def short_name(self) -> str:
        """Short name for UI."""
        return f"Paper {self.paper_id} (arXiv:{self.arxiv_id.split('v')[0]})"
    
    def supports_particle(self, particle: str) -> bool:
        """Check if this paper studies the given particle type."""
        particle_lower = particle.lower()
        return any(p.lower() in particle_lower or particle_lower in p.lower() 
                   for p in self.particle_types)
    
    def supports_observable(self, observable: str) -> bool:
        """Check if this paper has the given observable type."""
        obs_lower = observable.lower()
        return any(o.lower() in obs_lower or obs_lower in o.lower() 
                   for o in self.observable_types)


class PaperRegistry:
    """
    Singleton registry for paper identity resolution.
    
    This class loads the papers_manifest.yaml and provides methods to:
    - Resolve any paper reference (article1, paper1, arXiv:...) to canonical PaperInfo
    - Validate that a paper_key matches a database paper_id
    - Enforce correct mapping throughout the application
    """
    
    _instance = None
    _manifest_path = Path(__file__).parent.parent / "data" / "papers_manifest.yaml"
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._papers: Dict[str, PaperInfo] = {}
        self._aliases: Dict[str, str] = {}
        self._units: Dict[str, Any] = {}
        self._validation: Dict[str, Any] = {}
        self._load_manifest()
        self._initialized = True
    
    def _load_manifest(self):
        """Load the papers manifest YAML file."""
        if not self._manifest_path.exists():
            raise FileNotFoundError(
                f"Papers manifest not found: {self._manifest_path}\n"
                "This file is required for paper identity resolution."
            )
        
        with open(self._manifest_path, 'r') as f:
            manifest = yaml.safe_load(f)
        
        # Load papers
        for paper_key, paper_data in manifest.get('papers', {}).items():
            try:
                self._papers[paper_key] = PaperInfo(
                    paper_key=paper_key,
                    paper_id=paper_data['paper_id'],
                    arxiv_id=paper_data['arxiv_id'],
                    hepdata_record=paper_data.get('hepdata_record', ''),
                    title=paper_data['title'],
                    experiment=paper_data.get('experiment', 'CMS'),
                    signature_type=paper_data.get('signature_type', 'unknown'),
                    hepdata_dir=paper_data['hepdata_dir'],
                    particle_types=paper_data.get('particle_types', []),
                    observable_types=paper_data.get('observable_types', []),
                    mass_unit=paper_data.get('mass_unit', 'GeV'),
                    xsec_unit=paper_data.get('xsec_unit', 'pb'),
                    has_ctau_scan=paper_data.get('has_ctau_scan', False),
                    ctau_range=paper_data.get('ctau_range'),
                    description=paper_data.get('description', ''),
                )
                logger.info(f"Loaded paper: {paper_key} -> arXiv:{paper_data['arxiv_id']}")
            except Exception as e:
                logger.error(f"Failed to load paper {paper_key}: {e}")
        
        # Load aliases
        self._aliases = manifest.get('aliases', {})
        
        # Load units and validation
        self._units = manifest.get('units', {})
        self._validation = manifest.get('validation', {})
    
    def resolve(self, reference: str) -> Optional[PaperInfo]:
        """
        Resolve any paper reference to canonical PaperInfo.
        
        Args:
            reference: Can be paper_key (paper1), alias (article1), 
                      arxiv_id (2409.10806), or paper_id (1)
        
        Returns:
            PaperInfo if found, None otherwise
        """
        if not reference:
            return None
        
        ref = str(reference).strip()
        
        # Direct paper_key match
        if ref in self._papers:
            return self._papers[ref]
        
        # Alias match
        if ref in self._aliases:
            resolved_key = self._aliases[ref]
            return self._papers.get(resolved_key)
        
        # Try paper_id as integer
        try:
            paper_id = int(ref)
            for paper in self._papers.values():
                if paper.paper_id == paper_id:
                    return paper
        except ValueError:
            pass
        
        # Try arxiv_id match (partial)
        ref_lower = ref.lower().replace('arxiv:', '').replace('arxiv', '')
        for paper in self._papers.values():
            if ref_lower in paper.arxiv_id.lower():
                return paper
        
        # Try title match (partial)
        for paper in self._papers.values():
            if ref_lower in paper.title.lower():
                return paper
        
        logger.warning(f"Could not resolve paper reference: {reference}")
        return None
    
    def resolve_strict(self, reference: str) -> PaperInfo:
        """
        Resolve paper reference, raising exception if not found.
        
        Use this when paper identity is critical and must not be ambiguous.
        """
        paper = self.resolve(reference)
        if paper is None:
            raise PaperResolutionError(
                f"Cannot resolve paper reference: '{reference}'\n"
                f"Valid paper keys: {list(self._papers.keys())}\n"
                f"Valid aliases: {list(self._aliases.keys())}"
            )
        return paper
    
    def get_by_paper_id(self, paper_id: int) -> Optional[PaperInfo]:
        """Get paper by database paper_id."""
        for paper in self._papers.values():
            if paper.paper_id == paper_id:
                return paper
        return None
    
    def get_all_papers(self) -> List[PaperInfo]:
        """Get all registered papers."""
        return list(self._papers.values())
    
    def get_paper_keys(self) -> List[str]:
        """Get all valid paper keys."""
        return list(self._papers.keys())
    
    def validate_paper_id_match(self, paper_key: str, paper_id: int) -> Tuple[bool, str]:
        """
        Validate that a paper_key corresponds to the expected paper_id.
        
        This is a critical check to prevent article confusion.
        
        Returns:
            Tuple of (is_match, message)
        """
        paper = self.resolve(paper_key)
        if paper is None:
            return (False, f"Could not resolve paper_key: {paper_key}")
        if paper.paper_id != paper_id:
            return (False, f"Paper ID mismatch: {paper_key} has paper_id={paper.paper_id}, not {paper_id}")
        return (True, "OK")
    
    def get_unit_conversion(self, from_unit: str, to_unit: str) -> Optional[float]:
        """Get unit conversion factor."""
        key = f"{from_unit}_to_{to_unit}"
        
        # Check mass conversions
        if key in self._units.get('mass', {}):
            return self._units['mass'][key]
        
        # Check cross-section conversions
        if key in self._units.get('cross_section', {}):
            return self._units['cross_section'][key]
        
        return None
    
    def get_validation_threshold(self, key: str) -> Optional[float]:
        """Get validation threshold value."""
        return self._validation.get(key)
    
    def find_papers_for_particle(self, particle: str) -> List[PaperInfo]:
        """Find all papers that study a given particle type."""
        return [p for p in self._papers.values() if p.supports_particle(particle)]
    
    def find_papers_with_ctau(self) -> List[PaperInfo]:
        """Find papers that have cτ scans."""
        return [p for p in self._papers.values() if p.has_ctau_scan]


# Singleton accessor
def get_paper_registry() -> PaperRegistry:
    """Get the global paper registry instance."""
    return PaperRegistry()


# Convenience functions
def resolve_paper(reference: str) -> Optional[PaperInfo]:
    """Resolve a paper reference to PaperInfo."""
    return get_paper_registry().resolve(reference)


def resolve_paper_strict(reference: str) -> PaperInfo:
    """Resolve a paper reference to PaperInfo, raising if not found."""
    return get_paper_registry().resolve_strict(reference)


def get_paper_by_id(paper_id: int) -> Optional[PaperInfo]:
    """Get paper by database paper_id."""
    return get_paper_registry().get_by_paper_id(paper_id)
