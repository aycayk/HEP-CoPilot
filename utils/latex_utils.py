"""
LaTeX to plain text conversion utilities
Enhanced version from phase_3 project
"""

import re
from typing import Dict, List, Tuple
from pylatexenc.latex2text import LatexNodes2Text


class LaTeXCleaner:
    """Clean and convert LaTeX to plain text"""
    
    def __init__(self):
        self.latex_converter = LatexNodes2Text()
        
        # Common LaTeX commands to remove/replace
        self.command_replacements = {
            r'\\textbf\{([^}]*)\}': r'\1',
            r'\\textit\{([^}]*)\}': r'\1',
            r'\\emph\{([^}]*)\}': r'\1',
            r'\\underline\{([^}]*)\}': r'\1',
            r'\\cite\{[^}]*\}': '',
            r'\\ref\{[^}]*\}': '',
            r'\\label\{[^}]*\}': '',
            r'\\footnote\{[^}]*\}': '',
        }
    
    def clean(self, text: str) -> str:
        """
        Convert LaTeX to clean plain text
        
        Args:
            text: LaTeX text
        
        Returns:
            Clean plain text
        """
        if not text:
            return ""
        
        # Apply command replacements
        for pattern, replacement in self.command_replacements.items():
            text = re.sub(pattern, replacement, text)
        
        # Use pylatexenc for comprehensive conversion
        try:
            text = self.latex_converter.latex_to_text(text)
        except Exception:
            # Fallback: just remove backslashes
            text = text.replace('\\', '')
        
        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def extract_math_inline(self, text: str) -> List[Dict[str, str]]:
        """
        Extract inline math expressions ($...$)
        
        Returns:
            List of {'latex': '...', 'position': (start, end)}
        """
        pattern = r'\$([^\$]+)\$'
        matches = []
        
        for match in re.finditer(pattern, text):
            matches.append({
                'latex': match.group(1).strip(),
                'position': (match.start(), match.end()),
                'type': 'inline'
            })
        
        return matches
    
    def extract_math_display(self, text: str) -> List[Dict[str, str]]:
        """
        Extract display math expressions ($$...$$, \\[...\\], equation, align, etc.)
        
        Returns:
            List of {'latex': '...', 'position': (start, end), 'type': '...'}
        """
        patterns = [
            (r'\$\$(.*?)\$\$', 'display'),
            (r'\\\[(.*?)\\\]', 'display'),
            (r'\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}', 'equation'),
            (r'\\begin\{align\*?\}(.*?)\\end\{align\*?\}', 'align'),
            (r'\\begin\{gather\*?\}(.*?)\\end\{gather\*?\}', 'gather'),
        ]
        
        matches = []
        
        for pattern, math_type in patterns:
            for match in re.finditer(pattern, text, re.DOTALL):
                matches.append({
                    'latex': match.group(1).strip(),
                    'position': (match.start(), match.end()),
                    'type': math_type
                })
        
        return matches
    
    def extract_all_math(self, text: str) -> List[Dict[str, str]]:
        """Extract all math expressions (inline + display)"""
        return self.extract_math_inline(text) + self.extract_math_display(text)
    
    def remove_comments(self, text: str) -> str:
        """Remove LaTeX comments (% ...)"""
        return re.sub(r'%.*?$', '', text, flags=re.MULTILINE)
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace (collapse multiple spaces, newlines)"""
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Max 2 newlines
        text = re.sub(r' +', ' ', text)  # Multiple spaces → single
        return text.strip()


# Singleton instance
latex_cleaner = LaTeXCleaner()


# Convenience functions
def clean_latex(text: str) -> str:
    """Clean LaTeX text to plain text"""
    return latex_cleaner.clean(text)


def extract_math(text: str) -> List[Dict[str, str]]:
    """Extract all math expressions"""
    return latex_cleaner.extract_all_math(text)
