#!/usr/bin/env python
"""
HEPData CSV Reader Utility

Parses the multi-section HEPData CSV format which has:
- Metadata headers starting with #:
- Multiple data sections separated by column header rows
- Units embedded in column names (e.g., [TeV], [GeV], [pb])
"""

import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class HEPDataSection:
    """Represents one data section within a HEPData CSV."""
    header: str
    columns: List[str]
    data: List[List[Any]]
    x_unit: str = ""
    y_unit: str = ""
    
    def to_records(self) -> List[Dict[str, Any]]:
        """Convert to list of dicts."""
        records = []
        for row in self.data:
            record = {}
            for i, col in enumerate(self.columns):
                if i < len(row):
                    record[col] = row[i]
            records.append(record)
        return records
    
    @property
    def x_values(self) -> List[float]:
        """Get first column values as floats, filtering out non-numeric values."""
        result = []
        for row in self.data:
            if row and row[0] is not None:
                try:
                    val = float(row[0])
                    result.append(val)
                except (TypeError, ValueError):
                    pass  # Skip non-numeric values
        return result
    
    @property
    def y_values(self) -> List[float]:
        """Get second column values as floats, filtering out non-numeric values."""
        result = []
        for row in self.data:
            if len(row) > 1 and row[1] is not None:
                try:
                    val = float(row[1])
                    result.append(val)
                except (TypeError, ValueError):
                    pass  # Skip non-numeric values
        return result


@dataclass
class HEPDataCSV:
    """Parsed HEPData CSV file."""
    filepath: Path
    name: str = ""
    description: str = ""
    doi: str = ""
    sections: List[HEPDataSection] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)
    
    def get_section_by_keyword(self, keyword: str) -> Optional[HEPDataSection]:
        """Find section whose header contains keyword (case-insensitive)."""
        keyword = keyword.lower()
        for sec in self.sections:
            if keyword in sec.header.lower():
                return sec
        return None
    
    def get_observed_limits(self) -> Optional[HEPDataSection]:
        """Get section containing observed limits."""
        for kw in ['observed', 'obs']:
            sec = self.get_section_by_keyword(kw)
            if sec:
                return sec
        return None
    
    def get_expected_limits(self) -> Optional[HEPDataSection]:
        """Get section containing expected limits."""
        for kw in ['expected', 'exp']:
            sec = self.get_section_by_keyword(kw)
            if sec:
                return sec
        return None


def parse_value(val: str) -> Optional[float]:
    """Parse a value, handling n/a and scientific notation."""
    if not val or val.strip().lower() in ['n/a', 'nan', '-', '']:
        return None
    try:
        return float(val.strip())
    except ValueError:
        return None


def extract_unit(col_name: str) -> str:
    """Extract unit from column name like 'mass [TeV]' -> 'TeV'."""
    match = re.search(r'\[([^\]]+)\]', col_name)
    if match:
        return match.group(1).strip()
    # Check for parentheses too
    match = re.search(r'\(([^\)]+)\)', col_name)
    if match:
        unit = match.group(1).strip()
        if unit in ['GeV', 'TeV', 'pb', 'fb', 'mm', 'cm', 'm']:
            return unit
    return ""


def parse_hepdata_csv(filepath: Path) -> HEPDataCSV:
    """Parse a HEPData CSV file with multi-section format.
    
    HEPData format:
    - Lines starting with #: are metadata
    - Metadata like "#: Limit,Observed" marks section context
    - Blank lines or column header lines separate sections
    - Each section starts with a column header row (contains text in first col)
    - Data rows have numeric first column
    """
    result = HEPDataCSV(filepath=filepath)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Parse metadata headers
    current_section_header = ""
    current_section_context = {}  # Additional metadata for current section
    current_columns = []
    current_data = []
    in_data_section = False
    
    for line in lines:
        line = line.strip()
        
        # Metadata line
        if line.startswith('#:'):
            meta = line[2:].strip()
            if ',' in meta:
                # Could be section context like "#: Process,$t \bar{t}$" or "#: Limit,Observed"
                parts = [p.strip() for p in meta.split(',', 1)]  # Split only on first comma
                if len(parts) >= 2:
                    key = parts[0].lower().replace(' ', '_')
                    val = parts[1]
                    # Check if this looks like a key:value (key has no spaces usually)
                    if ' ' not in parts[0]:
                        current_section_context[key] = val
                    else:
                        # It's a complex metadata line, store it
                        result.metadata[key] = val
            elif ':' in meta:
                key, val = meta.split(':', 1)
                key = key.strip().lower()
                val = val.strip()
                result.metadata[key] = val
                if key == 'name':
                    result.name = val
                elif key == 'description':
                    result.description = val
                elif key == 'table_doi':
                    result.doi = val
            continue
        
        # Skip empty lines
        if not line:
            # If we have data, save section
            if current_columns and current_data:
                x_unit = extract_unit(current_columns[0]) if current_columns else ""
                y_unit = extract_unit(current_columns[1]) if len(current_columns) > 1 else ""
                # Incorporate context into header
                header = current_section_header
                context_parts = []
                if current_section_context.get('limit'):
                    context_parts.append(current_section_context['limit'])
                if current_section_context.get('process'):
                    context_parts.append(current_section_context['process'])
                if context_parts:
                    header = " - ".join(context_parts) + " - " + header
                result.sections.append(HEPDataSection(
                    header=header,
                    columns=current_columns,
                    data=current_data,
                    x_unit=x_unit,
                    y_unit=y_unit
                ))
                current_columns = []
                current_data = []
                in_data_section = False
                current_section_context = {}
            continue
        
        # Try to parse as data row
        parts = [p.strip() for p in line.split(',')]
        first_val = parse_value(parts[0])
        
        # Data row if: starts with number, OR we're in data section and line has similar structure
        is_data_row = False
        if first_val is not None and in_data_section:
            is_data_row = True
        elif in_data_section and len(parts) == len(current_columns) and len(parts) > 1:
            # Same number of columns and we have numeric data in other columns
            # This handles cases where first column is a text label
            other_vals = [parse_value(p) for p in parts[1:]]
            if any(v is not None for v in other_vals):
                is_data_row = True
        
        if is_data_row:
            # This is a data row - try numeric first, fall back to text
            row = []
            for i, p in enumerate(parts):
                val = parse_value(p)
                if val is not None:
                    row.append(val)
                elif i == 0:
                    # First column might be a text label
                    row.append(p.strip() if p.strip() else None)
                else:
                    row.append(None)  # Non-first columns should be numeric
            current_data.append(row)
        else:
            # This is a header row
            if current_columns and current_data:
                # Save previous section
                x_unit = extract_unit(current_columns[0]) if current_columns else ""
                y_unit = extract_unit(current_columns[1]) if len(current_columns) > 1 else ""
                header = current_section_header
                context_parts = []
                if current_section_context.get('limit'):
                    context_parts.append(current_section_context['limit'])
                if current_section_context.get('process'):
                    context_parts.append(current_section_context['process'])
                if context_parts:
                    header = " - ".join(context_parts) + " - " + header
                result.sections.append(HEPDataSection(
                    header=header,
                    columns=current_columns,
                    data=current_data,
                    x_unit=x_unit,
                    y_unit=y_unit
                ))
                current_data = []
                current_section_context = {}
            
            current_section_header = parts[0] if parts else line
            current_columns = parts
            in_data_section = True
    
    # Don't forget last section
    if current_columns and current_data:
        x_unit = extract_unit(current_columns[0]) if current_columns else ""
        y_unit = extract_unit(current_columns[1]) if len(current_columns) > 1 else ""
        header = current_section_header
        context_parts = []
        if current_section_context.get('limit'):
            context_parts.append(current_section_context['limit'])
        if current_section_context.get('process'):
            context_parts.append(current_section_context['process'])
        if context_parts:
            header = " - ".join(context_parts) + " - " + header
        result.sections.append(HEPDataSection(
            header=header,
            columns=current_columns,
            data=current_data,
            x_unit=x_unit,
            y_unit=y_unit
        ))
    
    return result


def find_csv_files(hepdata_dir: Path, pattern: str = "*.csv") -> List[Path]:
    """Find all CSV files matching pattern in directory."""
    return list(hepdata_dir.glob(pattern))


def find_limit_csvs(hepdata_dir: Path) -> List[Path]:
    """Find CSVs that likely contain exclusion limits."""
    candidates = []
    for csv_path in hepdata_dir.glob("*.csv"):
        name_lower = csv_path.stem.lower()
        if any(kw in name_lower for kw in ['figure6', 'figure7', 'figure8', 'limit', 'exclusion', 'cross']):
            candidates.append(csv_path)
    return candidates


def convert_mass(value: float, from_unit: str, to_unit: str = "GeV") -> float:
    """Convert mass between units."""
    conversions = {
        ('TeV', 'GeV'): 1000,
        ('GeV', 'TeV'): 0.001,
        ('GeV', 'GeV'): 1,
        ('TeV', 'TeV'): 1,
    }
    factor = conversions.get((from_unit, to_unit), 1)
    return value * factor


def convert_xsec(value: float, from_unit: str, to_unit: str = "fb") -> float:
    """Convert cross-section between units."""
    conversions = {
        ('pb', 'fb'): 1000,
        ('fb', 'pb'): 0.001,
        ('pb', 'pb'): 1,
        ('fb', 'fb'): 1,
    }
    factor = conversions.get((from_unit, to_unit), 1)
    return value * factor


# Example usage
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        csv_path = Path(sys.argv[1])
        if csv_path.exists():
            result = parse_hepdata_csv(csv_path)
            print(f"Name: {result.name}")
            print(f"Description: {result.description}")
            print(f"Sections: {len(result.sections)}")
            for i, sec in enumerate(result.sections):
                print(f"\n  Section {i}: {sec.header[:60]}...")
                print(f"    Columns: {sec.columns}")
                print(f"    X unit: {sec.x_unit}, Y unit: {sec.y_unit}")
                print(f"    Data points: {len(sec.data)}")
                if sec.data:
                    print(f"    First row: {sec.data[0]}")
